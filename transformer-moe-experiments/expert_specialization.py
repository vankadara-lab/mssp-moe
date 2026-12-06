"""Expert diversity diagnostic, e.g. for tied expert initialization (MSSP) against
independent experts (muP). Needs neither the module monitor nor a reference model.
Under `tied_expert_init` every expert in a layer starts from identical weights; this
measures how far they diverge into different functions over training. Every metric
is scale-free (cosine / energy ratio) and starts at 0 under tied init, so mssp-vs-mup
and cross-width trajectories are directly comparable.

Two families, per MoE layer:

* Weights (from parameters only, cheap):
    - weight_cos_up / weight_cos_down: mean pairwise cosine distance of the c_fc /
      c_proj expert matrices.
    - weight_cos_min: the smallest per-pair (up+down)/2 distance -- the most similar
      pair, a redundancy / collapse detector.

* Outputs (a forward pass on a fixed held-out batch captures each MoE layer's input,
  then *all* experts are run on *all* tokens, unrouted, so we compare the functions
  the experts compute on identical inputs):
    - output_cos_div: mean pairwise cosine distance of the raw expert outputs. Robust
      at tied init (identical nonzero outputs -> distance 0).
    - output_energy_frac: the centered "variance" statistic. Centering the outputs
      across experts (R_e = Y_e - mean_e Y_e), this is the fraction of total expert-
      output energy that is differential rather than common-mode,
          sum_t mean_e ||R_e,t||^2 / sum_t mean_e ||Y_e,t||^2  in [0, 1 - 1/n_exp],
      via the decomposition mean_e ||Y_e||^2 = ||mean_e Y_e||^2 + mean_e ||R_e||^2.

Touches no global state: the model does not call MANAGER during forward, the QB bias
updates only at the optimizer step, and the caller wraps this in `monitor.no_monitor()`
so the module monitor's activation hooks stay quiet. Runs in float32 for a clean metric.

Supports MLPExperts-based layers (NanoMoELayer, SoftMoELayer). MonitorMoELayer
(per-expert ModuleDict) is not handled.
"""

import torch

from nano_moe import MLPExperts


def _pairwise_cos_dist(W, eps):
    """Upper-triangle (i<j) pairwise cosine distances of the rows of W [n, D]."""
    n = W.shape[0]
    Wn = W / (W.norm(dim=1, keepdim=True) + eps)
    sims = Wn @ Wn.t()                                          # [n, n]
    iu = torch.triu_indices(n, n, offset=1, device=W.device)
    return 1.0 - sims[iu[0], iu[1]]                             # [n_pairs]


def _weight_cosine_stats(experts, eps):
    up = experts.c_fc                                          # [n_exp, n_embd, hidden]
    down = experts.c_proj                                      # [n_exp, hidden, n_embd]
    if up.shape[0] < 2:
        return {'weight_cos_up': 0.0, 'weight_cos_down': 0.0, 'weight_cos_min': 0.0}
    up_d = _pairwise_cos_dist(up.reshape(up.shape[0], -1).float(), eps)
    down_d = _pairwise_cos_dist(down.reshape(down.shape[0], -1).float(), eps)
    return {
        'weight_cos_up': up_d.mean().item(),
        'weight_cos_down': down_d.mean().item(),
        'weight_cos_min': (0.5 * (up_d + down_d)).min().item(),
    }


def _accumulate_output_stats(Y, eps):
    """Per-chunk raw-cosine and centered-energy sums from Y [n_exp, num_tokens, d]."""
    n_exp = Y.shape[0]
    # centered energy (variance) decomposition, summed over tokens
    R = Y - Y.mean(dim=0, keepdim=True)                        # [n_exp, N, d]
    sum_T = Y.pow(2).sum(dim=2).mean(dim=0).sum()              # sum_t mean_e ||Y||^2
    sum_D = R.pow(2).sum(dim=2).mean(dim=0).sum()              # sum_t mean_e ||R||^2
    # raw-output pairwise cosine distance, per token
    Yn = Y / (Y.norm(dim=2, keepdim=True) + eps)              # [n_exp, N, d]
    sims = torch.einsum('end,fnd->nef', Yn, Yn)               # [N, n_exp, n_exp]
    iu = torch.triu_indices(n_exp, n_exp, offset=1, device=Y.device)
    pair_dist = 1.0 - sims[:, iu[0], iu[1]]                    # [N, n_pairs]
    return {
        'sum_cos': pair_dist.sum().item(),
        'cnt_cos': pair_dist.numel(),
        'sum_D': sum_D.item(),
        'sum_T': sum_T.item(),
    }


@torch.no_grad()
def compute_expert_specialization(model, batches, max_chunks=None, eps=1e-12):
    """Per-MoE-layer expert-specialization metrics.

    Args
    ----
    model      : the (raw, uncompiled) model.
    batches    : list of (X, Y) tuples -- the fixed held-out batch in micro-batch
        chunks. A single (X, Y) tuple is also accepted. Only X is used (the layer
        inputs); Y is passed through so the forward matches the training code path.
    max_chunks : cap the number of chunks used for the output metric (weights are
        chunk-independent). None uses all chunks.

    Returns
    -------
    list[dict] : one dict per MoE layer (in module order), with keys
        weight_cos_up, weight_cos_down, weight_cos_min, output_cos_div,
        output_energy_frac (Python floats). Empty list if the model has no
        MLPExperts-based MoE layers.
    """
    if isinstance(batches, tuple) and len(batches) == 2 and torch.is_tensor(batches[0]):
        batches = [batches]
    if max_chunks is not None:
        batches = batches[:max_chunks]

    moe_layers = [m for m in model.modules()
                  if isinstance(getattr(m, 'experts', None), MLPExperts)]
    if not moe_layers:
        return []
    n_layers = len(moe_layers)

    # --- weights (parameters only, batch-independent) ---
    weight_stats = [_weight_cosine_stats(m.experts, eps) for m in moe_layers]

    # --- outputs: capture layer inputs via pre-hooks, run all experts on all tokens ---
    sum_cos = [0.0] * n_layers
    cnt_cos = [0] * n_layers
    sum_D = [0.0] * n_layers
    sum_T = [0.0] * n_layers

    layer_index = {m: i for i, m in enumerate(moe_layers)}
    captured = {}

    def make_hook(idx):
        def hook(module, args):
            captured[idx] = args[0].detach()                  # layer input x [B, T, n_embd]
        return hook

    handles = [m.register_forward_pre_hook(make_hook(layer_index[m])) for m in moe_layers]
    was_training = model.training
    model.eval()
    try:
        for X, Y in batches:
            captured.clear()
            model(X, Y)                                        # fp32 forward; pre-hooks fill `captured`
            for i, layer in enumerate(moe_layers):
                x_flat = captured[i].reshape(-1, captured[i].shape[-1]).float()   # [N, n_embd]
                n_exp = layer.experts.c_fc.shape[0]
                x_all = x_flat.unsqueeze(0).expand(n_exp, -1, -1).contiguous()    # [n_exp, N, n_embd]
                Y_e = layer.experts(x_all).float()             # [n_exp, N, n_embd]
                d = _accumulate_output_stats(Y_e, eps)
                sum_cos[i] += d['sum_cos']
                cnt_cos[i] += d['cnt_cos']
                sum_D[i] += d['sum_D']
                sum_T[i] += d['sum_T']
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    out = []
    for i in range(n_layers):
        out.append({
            **weight_stats[i],
            'output_cos_div': sum_cos[i] / max(cnt_cos[i], 1),
            'output_energy_frac': (sum_D[i] / sum_T[i]) if sum_T[i] > 0 else float('nan'),
        })
    return out
