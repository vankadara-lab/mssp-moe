"""
Efficient soft MoE layer for the case where every token is routed to every
expert (top_k == n_exp) with sigmoid weighting.

Eliminates the capacity/ranking/masking overhead of the general-purpose Router,
reducing routing to a single linear projection + sigmoid.
"""

import torch
import torch.nn as nn

from monitoring import (compute_distribution_stats, compute_expert_output_stats,
                        compute_weight_rank_stats, contribution_norms,
                        parse_monitor_groups, router_output_scale)
from nano_moe import MLPExperts


class SoftMoELayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.top_k == config.n_exp, (
            f"SoftMoELayer requires top_k == n_exp, got top_k={config.top_k}, n_exp={config.n_exp}"
        )
        self.n_exp = config.n_exp
        self.top_k = config.top_k
        self.moe_scaling_alpha = config.moe_scaling_alpha
        self.base_top_k = config.base_top_k
        self.router_forward_mult = config.router_forward_mult
        self.use_router_z_loss = config.use_router_z_loss
        # constant C folded into `weights`; divided back out of the weight stats
        self.router_output_scale = router_output_scale(config)
        mon = parse_monitor_groups(config.router_monitor)
        self.mon_logits = 'logits' in mon
        self.mon_active_weights = 'active_weights' in mon
        self.mon_per_expert = 'per_expert' in mon
        self.mon_contrib_rank = 'per_rank' in mon
        self.mon_aggregation = 'aggregation' in mon
        self.mon_weight_rank = self.mon_contrib_rank or self.mon_aggregation
        self.mon_expert_output = self.mon_contrib_rank or self.mon_aggregation
        # routing: single linear projection (no bias, same as Router.w_g)
        self.w_g = nn.Linear(config.n_embd, config.n_exp, bias=False)

        # experts: batched BMM
        self.experts = MLPExperts(config)

    def forward(self, x):
        B, T, n_embd = x.size()
        num_tokens = B * T

        # run routing in full precision to avoid instability
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'

        with torch.amp.autocast(device_type=device_type, enabled=False):
            logits = self.w_g(x)  # [B, T, n_exp]
            weights = torch.sigmoid(logits)  # [B, T, n_exp]

            # scale routing weights by (base_top_k / top_k)^alpha (no-op when alpha = 0 or top_k == base_top_k)
            if self.moe_scaling_alpha != 0.0 and self.top_k != self.base_top_k:
                weights = weights * (self.base_top_k / self.top_k) ** self.moe_scaling_alpha

            if self.router_forward_mult != 1.0:
                weights = weights * self.router_forward_mult

            # router preference diagnostic: pre-selection distribution over experts
            # (sums to 1). Soft MoE's routing function is sigmoid, so this is the
            # normalized sigmoid; the constant moe_scaling/forward multipliers cancel
            # in the ratio, so using the already-scaled `weights` is equivalent.
            with torch.no_grad():
                if self.mon_per_expert:
                    router_pref = (weights / weights.sum(dim=-1, keepdim=True)).mean(dim=(0, 1))

                # logit / weight distributions are built below via the shared
                # monitoring functions; only the entry count is needed here
                logit_count = num_tokens * self.n_exp  # python int (static)

            # router z-loss
            z_loss = None
            if self.use_router_z_loss:
                z_loss = torch.mean(torch.logsumexp(logits, dim=-1) ** 2.0)


        # all tokens → all experts via BMM (expand is a zero-copy view)
        x_flat = x.view(num_tokens, n_embd)
        exp_input = x_flat.unsqueeze(0).expand(self.n_exp, -1, -1)  # [n_exp, num_tokens, n_embd]
        exp_out = self.experts(exp_input)  # [n_exp, num_tokens, n_embd]

        # weighted sum across experts
        w = weights.view(num_tokens, self.n_exp).t().unsqueeze(-1)  # [n_exp, num_tokens, 1]
        output = (w * exp_out).sum(dim=0)  # [num_tokens, n_embd]

        # diagnostics (returned as plain tensors; cloned out by the eager training loop)
        with torch.no_grad():
            # expert stats: every expert gets every token, so the activation count is
            # num_tokens per expert and weight_sum is the raw sum over tokens (the
            # aggregator divides by the pooled activation count).
            # every weight is "active" in soft MoE, so the distribution covers all of them
            w_raw = weights.view(num_tokens, self.n_exp) / self.router_output_scale
            weight_sum = w_raw.sum(dim=0) if self.mon_per_expert else None
            used = torch.full((self.n_exp,), float(num_tokens), device=x.device)

        diag = {'num_tokens': num_tokens}
        if self.mon_per_expert:
            diag |= {'used_capacity': used, 'weight_sum': weight_sum,
                     'router_pref': router_pref}
        if self.mon_logits:
            diag |= compute_distribution_stats('logit', logits, count=logit_count)
        if self.mon_active_weights:
            diag |= compute_distribution_stats('aweight', w_raw)
        # every token goes to every expert, so both rank profiles span all n_exp
        if self.mon_weight_rank:
            diag |= compute_weight_rank_stats(w_raw.t())
        if self.mon_expert_output:
            diag |= compute_expert_output_stats(
                output, contribution_norms(w.squeeze(-1), exp_out), self.top_k,
                want_rank=self.mon_contrib_rank, want_aggregation=self.mon_aggregation)
        # soft MoE has no load-balancing aux loss (every token routes to every expert)
        return output.view(B, T, n_embd), None, z_loss, diag
