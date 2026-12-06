"""Forward-pass MoE/router diagnostics.

Every function here is a pure, ``@torch.no_grad()`` producer: it takes tensors from
a forward pass and returns a plain dict of tensors, with no state and no side
effects, so the MoE forward stays torch.compile / CUDA-graph friendly and reads as
the routing algorithm rather than the routing algorithm interleaved with metrics.
The MoE layers and the Router assemble their ``diag`` dict by merging these
fragments; ``MoEAggregator`` (router.py) then pools them across micro-batches.

Grouped by the three points in a forward pass where diagnostics are extractable:
  1. the raw router logits            -> compute_router_preference, compute_logit_stats
  2. the per-slot routing weights     -> compute_routing_weight_stats
  3. the weighted expert outputs      -> compute_expert_output_stats

Nothing here promotes a large tensor to a wider dtype: reductions that need fp32
accumulation request it via the reduction's ``dtype=`` argument instead, so no
full-size float copy is materialized inside the compiled region.
"""

import torch
from torch.nn import functional as F

_EPS = 1e-12

# Toggleable diagnostic groups, named after their wandb namespaces. `beta` is NOT
# here: it is the QB control signal, part of training rather than monitoring, and is
# always computed when use_expert_bias is set.
MONITOR_GROUPS = ('logits', 'active_weights', 'aggregation',
                  'per_expert', 'per_rank', 'expert_bias', 'load')


def parse_monitor_groups(spec):
    """Parse the router_monitor config into a frozenset of enabled group names.

    Accepts "all", "none", or a comma-separated subset of MONITOR_GROUPS. Unknown
    names raise rather than being silently ignored, so a typo in a sweep script
    fails at startup instead of quietly dropping a metric for the whole run."""
    spec = (spec or "").strip()
    if spec == "all":
        return frozenset(MONITOR_GROUPS)
    if spec in ("none", ""):
        return frozenset()
    names = [n.strip() for n in spec.split(",") if n.strip()]
    unknown = [n for n in names if n not in MONITOR_GROUPS]
    if unknown:
        raise ValueError(f"router_monitor: unknown group(s) {unknown}; "
                         f"valid names are {list(MONITOR_GROUPS)}, or 'all' / 'none'")
    return frozenset(names)


def router_output_scale(config):
    """The constant factor C that the routing weights carry.

    ``moe_scaling_alpha`` and ``router_forward_mult`` are folded into the routing
    weights inside the MoE layers, but they are logically a single global constant
    applied *after* the routing sum: sum_e (C*w_e)*E_e == C * sum_e w_e*E_e. Passing
    C to the weight statistics lets them report the router's actual gating decision
    rather than the gate times an architectural scale, so the numbers stay comparable
    across configs with different alpha / multiplier settings.

    Mirrors the order in which the layers apply the two factors."""
    scale = 1.0
    if config.moe_scaling_alpha != 0.0 and config.top_k != config.base_top_k:
        scale *= (config.base_top_k / config.top_k) ** config.moe_scaling_alpha
    if config.router_forward_mult != 1.0:
        scale *= config.router_forward_mult
    return scale


# --------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------

@torch.no_grad()
def _effective_count(vals):
    """Mean over tokens of the inverse Simpson index (participation ratio).

    ``vals`` is [R, num_tokens], non-negative, one row per rank/expert. For each
    token the values are normalized to shares p_r and the effective count is
    1 / sum_r p_r^2 -- i.e. 1 when a single entry carries everything and R when all
    R entries are equal. Tokens with zero total mass (e.g. every slot dropped by the
    capacity limit) have an undefined share and are excluded from the mean rather
    than counted as 0."""
    total = vals.sum(dim=0)                                   # [num_tokens]
    shares = vals / total.clamp(min=_EPS)                     # [R, num_tokens]
    inv_simpson = 1.0 / shares.pow(2).sum(dim=0).clamp(min=_EPS)
    valid = total > 0
    return inv_simpson.masked_fill(~valid, 0.0).sum() / valid.sum().clamp(min=1)


@torch.no_grad()
def contribution_norms(expert_weight, expert_out):
    """Per-(expert, token) contribution magnitude ||w * E(x)||_2, shape [n_exp, num_tokens].

    Uses ||w * E|| = |w| * ||E|| so the [n_exp, num_tokens, n_embd] weighted-output
    tensor is never materialized; the norm accumulates in fp32 via ``dtype=`` so a
    bf16/fp16 expert output does not lose precision and no fp32 copy is allocated.
    For the loop-based MoE implementation, build this tensor directly instead."""
    expert_norm = torch.linalg.vector_norm(expert_out, dim=-1, dtype=torch.float32)
    return expert_weight.abs().to(torch.float32) * expert_norm


# --------------------------------------------------------------------------------
# 1. raw router logits
# --------------------------------------------------------------------------------

@torch.no_grad()
def compute_router_preference(logits, routing_fn):
    """The router's distribution over ALL experts, before top-k selection.

    Uses the *actual* routing function so the diagnostic matches the mechanism:
    softmax over all experts for softmax routing, normalized sigmoid otherwise.
    Sums to 1 over experts. Returns {'router_pref': [n_exp]}."""
    if routing_fn == "softmax":
        pref = F.softmax(logits, dim=-1)                      # [B, T, n_exp]
    else:  # "sigmoid"
        sig = torch.sigmoid(logits)                           # [B, T, n_exp]
        pref = sig / sig.sum(dim=-1, keepdim=True)
    return {'router_pref': pref.mean(dim=(0, 1))}             # [n_exp]


@torch.no_grad()
def compute_distribution_stats(prefix, values, mask=None, count=None):
    """Distribution summary of a tensor: extremes plus raw power sums S1..S4.

    Shared by the raw router logits (every token x expert entry) and the *active*
    routing weights (selected entries only), so both families are computed and
    pooled by the same code path.

    mean/std/kurtosis cannot be averaged across micro-batches, so this emits the raw
    power sums and the entry count and lets the aggregator pool them and form the
    moments once per step. The sums stay in the forward's native precision (this runs
    inside the compiled path); the eager aggregator promotes to float64.

    ``mask``  optional bool tensor selecting the participating entries. Masked-out
              entries are zeroed for the power sums (contributing nothing) and filled
              with -/+inf for the extremes.
    ``count`` number of participating entries: a python int where statically known,
              or a 0-d tensor where it is data-dependent (capacity dropping).
    """
    if mask is None:
        vals = values
        v_max, v_min = values.max(), values.min()
        n = values.numel() if count is None else count
    else:
        active = mask.bool()
        vals = values.masked_fill(~active, 0.0)
        # masked_fill rather than boolean indexing so the shape stays static and the
        # op is capturable by torch.compile / CUDA graphs
        v_max = values.masked_fill(~active, float('-inf')).max()
        v_min = values.masked_fill(~active, float('inf')).min()
        n = active.sum() if count is None else count
    return {
        f'{prefix}_max': v_max,
        f'{prefix}_min': v_min,
        f'{prefix}_moments': torch.stack([vals.sum(), (vals ** 2).sum(),
                                          (vals ** 3).sum(), (vals ** 4).sum()]),  # [4]
        f'{prefix}_count': n,
    }


# --------------------------------------------------------------------------------
# 2. per-slot routing weights
# --------------------------------------------------------------------------------

@torch.no_grad()
def compute_routing_weight_stats(exp_weights, exp_mask, weight_scale=1.0,
                                 want_dist=True, want_sum=True, want_rank=True):
    """Statistics of the routing weights actually applied to the selected experts.

    ``exp_weights`` / ``exp_mask`` are [k, num_tokens, n_exp]; each [r, t, :] row has
    a single non-zero at the expert chosen in slot r for token t (all-zero if that
    assignment was dropped by the capacity limit).

    ``weight_scale`` is the constant C the weights carry (see router_output_scale);
    it is divided out so every magnitude here is the router's raw gating weight. The
    rank ratios and n_eff are unaffected by C either way.

    The want_* flags select which diagnostic groups to produce, so a disabled group
    costs nothing: want_sum -> weight_sum (per-expert), want_dist -> the aweight_*
    distribution, want_rank -> the per-token rank profile and n_eff.
    """
    if not (want_dist or want_sum or want_rank):
        return {}
    w = exp_weights / weight_scale                            # raw gate
    stats = {}
    if want_sum:
        stats['weight_sum'] = w.sum(dim=(0, 1))               # [n_exp]
    if want_dist:
        # distribution over ACTIVE entries only. The count is data-dependent under
        # capacity dropping, so it is emitted as a tensor and pooled by the aggregator.
        stats |= compute_distribution_stats('aweight', w, mask=exp_mask)
    if want_rank:
        stats |= compute_weight_rank_stats(w.sum(dim=-1))
    return stats


@torch.no_grad()
def compute_weight_rank_stats(slot_w, weight_scale=1.0):
    """Per-token rank profile of the routing weights.

    ``slot_w`` is [R, num_tokens]: the effective routing weight of each selected
    slot (sparse MoE, R = top_k) or of each expert (soft MoE, R = n_exp), 0 where an
    assignment was dropped. The explicit sort is required rather than trusting the
    top-k slot order: with expert biases the selection ranks by the *biased* logits
    while the gate uses the unbiased ones, so slot order is not weight order.

    Returns weight_by_rank [R] (the typical 1st/2nd/.../R-th contributor, unlike
    w_min which is a single global outlier) and n_eff_weight, the effective number
    of contributing experts per token, in [1, R]."""
    rank_w = slot_w.sort(dim=0, descending=True).values        # [R, num_tokens]
    return {
        # divided by C so this is the raw gating weight, not gate x architectural scale
        'weight_by_rank': rank_w.mean(dim=1) / weight_scale,   # [R]
        'n_eff_weight': _effective_count(rank_w),              # scalar (a ratio: C cancels)
    }


# --------------------------------------------------------------------------------
# 3. weighted expert outputs
# --------------------------------------------------------------------------------

@torch.no_grad()
def compute_expert_output_stats(output, contrib_norm, top_k,
                                want_rank=True, want_aggregation=True):
    """Statistics of what the experts actually contribute to the layer output.

    ``output`` is [num_tokens, n_embd] (the combined MoE output) and ``contrib_norm``
    is [n_exp, num_tokens] with ||w_e * E_e(x_t)|| (see ``contribution_norms``).

    The routing weight alone is a confounded measure of contribution: a small weight
    on an expert with a large output norm can matter as much as the reverse. These
    rank by contribution magnitude instead, so comparing n_eff_contribution against
    n_eff_weight shows whether output magnitudes are compensating for weight
    imbalance.

    Returns:
      out_rms              scalar   per-element RMS of the layer output
                                    (batch/width invariant, unlike a raw L2 norm)
      contribution_by_rank [top_k]  per-token ||w*E|| sorted descending, averaged
      n_eff_contribution   scalar   effective number of contributing experts
      alignment_ratio      scalar   ||sum_e c_e|| / sum_e ||c_e||, in (0, 1]. 1 means
                                    the experts point the same way and add up; small
                                    means they largely cancel, so the layer does less
                                    than the individual magnitudes suggest. This is the
                                    directional information that norms alone discard.
    """
    stats = {}
    rank_c = contrib_norm.sort(dim=0, descending=True).values  # [n_exp, num_tokens]
    if want_rank:
        stats['contribution_by_rank'] = rank_c[:top_k].mean(dim=1)   # [top_k]
    if want_aggregation:
        stats['out_rms'] = output.float().pow(2).mean().sqrt()
        stats['n_eff_contribution'] = _effective_count(rank_c)       # in [1, top_k]
        # ||y|| / sum_e ||c_e||; tokens with no contribution at all are excluded
        denom = contrib_norm.sum(dim=0)                              # [num_tokens]
        out_norm = torch.linalg.vector_norm(output, dim=-1, dtype=torch.float32)
        ratio = out_norm / denom.clamp(min=_EPS)
        valid = denom > 0
        stats['alignment_ratio'] = ratio.masked_fill(~valid, 0.0).sum() / valid.sum().clamp(min=1)
    return stats
