"""4-way decomposition of the aggregated output of every NanoMoE layer.

`compute_hagg_decomposition` decomposes h^agg(t) = Σᵢ φᵢ(t) · W3ᵢ(t) · h2ᵢ(t), with
h2ᵢ the expert hidden activation and W3ᵢ the expert down-projection, by writing
h2ᵢ(t) = h2ᵢ(0) + Δh2ᵢ and W3ᵢ(t) = W3ᵢ(0) + ΔW3ᵢ:

    base         Σᵢ φᵢ h2ᵢ(0)  W3ᵢ(0)     (initialization)
    propagating  Σᵢ φᵢ Δh2ᵢ    W3ᵢ(0)     (init-propagating)
    effective    Σᵢ φᵢ h2ᵢ(0)  ΔW3ᵢ       (effective-init)
    cross        Σᵢ φᵢ Δh2ᵢ    ΔW3ᵢ       (effective-propagating)

Notes
-----
* Only supports `moe_implementation="nanomoe"` (uses `NanoMoELayer` / `MLPExperts`).
* Requires expert biases to be off (`config.bias == False`); raises otherwise.
* φᵢ is the *current* router output.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from nano_moe import NanoMoELayer


@contextmanager
def _capture_nanomoe_inputs(model, buffer):
    """Monkey-patch every NanoMoELayer.forward in `model` to append
    {'x_flat': ..., 'exp_weight': ...} to `buffer` in module order, in addition
    to running the original forward. Restores originals on exit.
    """
    patched = []
    original = NanoMoELayer.forward

    def make_wrapper(layer):
        def wrapper(self, x):
            B, T, n_embd = x.size()
            num_tokens = B * T
            used_capacity, cb_weight, sec_mask, aux_loss, z_loss, diag = self.router(x)
            exp_weight = cb_weight.sum(dim=-1).permute(1, 0)  # [n_exp, num_tokens]
            exp_mask = sec_mask.any(dim=-1).float().permute(1, 0)
            x_flat = x.view(num_tokens, n_embd)
            exp_batches = exp_mask.unsqueeze(-1) * x_flat.unsqueeze(0)
            exp_out = self.experts(exp_batches)
            output = (exp_weight.unsqueeze(-1) * exp_out).sum(dim=0)
            buffer.append({
                'x_flat': x_flat.detach(),
                'exp_weight': exp_weight.detach(),
            })
            return output.view(B, T, n_embd), aux_loss, z_loss, diag
        return wrapper

    for module in model.modules():
        if isinstance(module, NanoMoELayer):
            bound = make_wrapper(module).__get__(module, NanoMoELayer)
            patched.append((module, module.forward))
            module.forward = bound
    try:
        yield
    finally:
        for module, fwd in patched:
            module.forward = fwd


@torch.no_grad()
def compute_hagg_decomposition(model_curr, model_ref, batches):
    """Decompose h^agg per NanoMoE layer into {base, propagating, effective, cross}.

    The decomposition is evaluated over the full token budget given by `batches`,
    processed one chunk at a time. RMS is taken over the *concatenated* per-token
    decomposition tensors, so the result is invariant to how the budget is split
    into micro-batch chunks.

    Args
    ----
    model_curr : the current (trained) model.
    model_ref  : a frozen copy of the model at t=0 (same architecture).
    batches    : list of (X, Y) tuples — the fixed coord-check batch loaded in
        micro-batch chunks. Both models receive the same chunks. A single
        (X, Y) tuple is also accepted as a one-chunk shortcut.

    Returns
    -------
    list[dict] : one dict per NanoMoELayer (in module order), each with keys
        'base', 'propagating', 'effective', 'cross' (Python floats, RMS).
        Empty list if the model has no NanoMoELayers.
    """
    if isinstance(batches, tuple) and len(batches) == 2 and torch.is_tensor(batches[0]):
        batches = [batches]

    curr_layers = [m for m in model_curr.modules() if isinstance(m, NanoMoELayer)]
    ref_layers = [m for m in model_ref.modules() if isinstance(m, NanoMoELayer)]
    if not curr_layers:
        return []
    assert len(curr_layers) == len(ref_layers), \
        f"NanoMoE layer count mismatch: {len(curr_layers)} vs {len(ref_layers)}"
    for layer in curr_layers + ref_layers:
        assert not layer.experts.bias, \
            "compute_hagg_decomposition does not handle expert biases yet"

    n_layers = len(curr_layers)
    keys = ('base', 'propagating', 'effective', 'cross')
    sum_sq = [{k: 0.0 for k in keys} for _ in range(n_layers)]
    total_elems = [0 for _ in range(n_layers)]

    was_training_curr = model_curr.training
    was_training_ref = model_ref.training
    model_curr.eval()
    model_ref.eval()

    try:
        for X, Y in batches:
            curr_buf, ref_buf = [], []
            with _capture_nanomoe_inputs(model_curr, curr_buf):
                model_curr(X, Y)
            with _capture_nanomoe_inputs(model_ref, ref_buf):
                model_ref(X, Y)

            for li, (cap_curr, cap_ref, layer_curr, layer_ref) in enumerate(zip(
                curr_buf, ref_buf, curr_layers, ref_layers
            )):
                x_curr = cap_curr['x_flat']    # [num_tokens, n_embd]
                x_ref = cap_ref['x_flat']      # [num_tokens, n_embd]
                phi = cap_curr['exp_weight']   # [n_exp, num_tokens]
                mult = layer_curr.experts.expert_hidden_forward_mult

                base_t = torch.zeros_like(x_curr)
                prop_t = torch.zeros_like(x_curr)
                eff_t = torch.zeros_like(x_curr)
                cross_t = torch.zeros_like(x_curr)

                n_exp = phi.shape[0]
                for i in range(n_exp):
                    cfc_curr = layer_curr.experts.c_fc[i]    # [n_embd, hidden]
                    cfc_ref = layer_ref.experts.c_fc[i]
                    cpr_curr = layer_curr.experts.c_proj[i]  # [hidden, n_embd]
                    cpr_ref = layer_ref.experts.c_proj[i]

                    # Mirror MLPExperts.forward exactly: mult applied before gelu and
                    # again after the down projection. We fold the post-down mult into
                    # the c_proj weight by multiplying the result; mathematically:
                    #   exp_out_i = mult * gelu(mult * x @ c_fc_i) @ c_proj_i
                    # so h2 = mult * gelu(mult * x @ c_fc_i)   (shape [num_tokens, hidden])
                    # and W3 = c_proj_i (shape [hidden, n_embd]); the trailing mult is
                    # applied to the whole linear combination once at the end.
                    h2_curr = mult * F.gelu(mult * (x_curr @ cfc_curr))
                    h2_ref = mult * F.gelu(mult * (x_ref @ cfc_ref))
                    dh2 = h2_curr - h2_ref
                    dW3 = cpr_curr - cpr_ref

                    phi_i = phi[i].unsqueeze(-1)  # [num_tokens, 1]
                    base_t += phi_i * (h2_ref @ cpr_ref)
                    prop_t += phi_i * (dh2 @ cpr_ref)
                    eff_t += phi_i * (h2_ref @ dW3)
                    cross_t += phi_i * (dh2 @ dW3)

                sum_sq[li]['base'] += float(base_t.pow(2).sum().cpu())
                sum_sq[li]['propagating'] += float(prop_t.pow(2).sum().cpu())
                sum_sq[li]['effective'] += float(eff_t.pow(2).sum().cpu())
                sum_sq[li]['cross'] += float(cross_t.pow(2).sum().cpu())
                total_elems[li] += base_t.numel()
    finally:
        if was_training_curr:
            model_curr.train()
        if was_training_ref:
            model_ref.train()

    out = []
    for li in range(n_layers):
        n = max(total_elems[li], 1)
        out.append({k: (sum_sq[li][k] / n) ** 0.5 for k in keys})
    return out
