"""
Muon for hidden matrices, AdamW for everything else, in one torch Optimizer.

Muon (https://kellerjordan.github.io/posts/muon/) replaces each hidden-matrix
update by the orthogonalized momentum, computed with a quintic Newton-Schulz
iteration. Groups carry a `use_muon` flag:

  use_muon=True   decay -> EMA momentum (optionally Nesterov) -> orthogonalize -> scale by
                  `shape_scale` -> p -= lr * O
                  `splits` > 1 orthogonalizes `splits` equal row blocks separately
                  (c_attn: q, k, v). 3-D expert tensors [n_exp, in, out] are
                  orthogonalized as one contiguous [out, in] matrix per expert.
  use_muon=False  AdamW with per-group eps, the same ops as torch.optim.AdamW (foreach=False)

The Muon step is op for op that of NVIDIA Emerging-Optimizers' Muon (main, 2026-10) with
scale_mode="unit_rms_norm" and extra_scale_factor=1, so the results are bit-identical. It
applies the weight decay p.add_(p, alpha=-lr * weight_decay) before the momentum update,
normalizes by the Frobenius norm in fp32, runs Newton-Schulz in bf16 with fused addmm steps
(fp32_matmul_prec="medium"), scales the update by sqrt(fan_out / fan_in) (`shape_scale`) and
applies it with p.add_(O, alpha=-lr). It uses the NVIDIA defaults of Polar Express
coefficients, 8 steps, momentum 0.9 and no Nesterov. q, k, v are orthogonalized as in its
split_qkv example, and each expert as the separate 2-D [out, in] parameter it would be there
(NVIDIA Muon takes 2-D params only, and a batched baddbmm or a transposed layout picks other
kernels that are not bit-identical).

The group's lr carries the schedule and the Muon LR but not the shape factor, which the
caller sets through `shape_scale`. Weight decay is decoupled with per-step decay lr * weight_decay.
"""

import torch

NS_COEFFICIENTS = {
    # Muon reference implementation (Keller Jordan), cycled
    "simple": [(3.4445, -4.7750, 2.0315)],
    # Polar Express (https://arxiv.org/abs/2505.16932) as in Emerging-Optimizers, with the
    # 1.01^degree safety factor folded in. The second to last tuple is a guarded copy of the
    # last one, repeated for steps beyond the schedule; the unguarded last tuple always runs last.
    "polar_express": [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
        (1.8726, -1.2307, 0.3585),
        (1.8564, -1.2132, 0.3568),
        (1.8564, -1.2132, 0.3568),
        (1.8750, -1.2500, 0.3750),
    ],
}


def ns_coefficient_schedule(kind: str, steps: int) -> list[tuple[float, float, float]]:
    """The (a, b, c) per Newton-Schulz step (Emerging-Optimizers' get_coefficient_iterator)."""
    sets = NS_COEFFICIENTS[kind]
    if kind == "polar_express":  # "repeat_penultimate"
        seq = sets[:-2] + [sets[-2]] * max(0, steps - len(sets) + 1) + sets[-1:]
    else:  # "cycle"
        seq = [sets[i % len(sets)] for i in range(steps)]
    return seq[:steps]


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 8, coefficients: str = "polar_express",
                                eps: float = 1e-15) -> torch.Tensor:
    """Approximately orthogonalize the matrix G.

    Quintic Newton-Schulz: normalize by the Frobenius norm in fp32, iterate in
    bfloat16. Returns a matrix of G's shape with singular values close to 1.
    """
    assert G.dim() == 2
    X = G.float()
    transpose = G.size(-2) > G.size(-1)
    if transpose:
        X = X.mT
    X = torch.nn.functional.normalize(X, p=2, dim=(-2, -1), eps=eps).bfloat16()
    # Emerging-Optimizers' newton_schulz_step: one fused addmm per product, so each rounds to bf16
    # once. Rounding b*A, A@A, c*(A@A), B@X and a*X separately pushes singular values out of the
    # narrow range each Polar Express polynomial is built for, and the later steps then diverge to inf.
    for a, b, c in ns_coefficient_schedule(coefficients, steps):
        A = X @ X.mT
        if c != 0.0:
            B = torch.addmm(A, A, A, alpha=c, beta=b)
            X = torch.addmm(X, B, X, alpha=1.0, beta=a)
        else:
            X = torch.addmm(X, A, X, alpha=b, beta=a)
    if transpose:
        X = X.mT
    return X.to(G.dtype)


class MuonWithAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups, lr=1e-3, momentum=0.9, nesterov=False, ns_steps=8,
                 ns_coefficients="polar_express", betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        ns_coefficients=ns_coefficients, betas=betas, eps=eps, weight_decay=weight_decay,
                        use_muon=False, splits=1, shape_scale=1.0)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group['use_muon']:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group):
        lr, wd, momentum = group['lr'], group['weight_decay'], group['momentum']
        splits, shape_scale = group['splits'], group['shape_scale']
        ns = (group['ns_steps'], group['ns_coefficients'])
        for p in group['params']:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(g)
            buf = state['momentum_buffer']
            if wd != 0.0:
                p.add_(p, alpha=-wd * lr)
            buf.lerp_(g, 1 - momentum)
            u = g.lerp(buf, momentum) if group['nesterov'] else buf
            if u.dim() == 3:
                # experts [n_exp, in, out]: one contiguous [out, in] matrix each
                o = torch.stack([(zeropower_via_newtonschulz5(ue.mT.contiguous(), *ns) * shape_scale).mT
                                 for ue in u])
            elif splits > 1:
                # orthogonalize equal row blocks separately, e.g. q, k, v of c_attn [3N, N]
                o = torch.cat([zeropower_via_newtonschulz5(b, *ns) * shape_scale
                               for b in torch.split(u, u.size(0) // splits, dim=0)])
            else:
                o = zeropower_via_newtonschulz5(u, *ns) * shape_scale
            p.add_(o, alpha=-lr)

    def _adamw_step(self, group):
        lr, wd, eps = group['lr'], group['weight_decay'], group['eps']
        beta1, beta2 = group['betas']
        for p in group['params']:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if 'step' not in state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
            if wd != 0:
                p.mul_(1 - lr * wd)
            exp_avg.lerp_(g, 1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            bias_c1 = 1 - beta1 ** state['step']
            bias_c2 = 1 - beta2 ** state['step']
            denom = (exp_avg_sq.sqrt() / bias_c2 ** 0.5).add_(eps)
            p.addcdiv_(exp_avg, denom, value=-lr / bias_c1)
