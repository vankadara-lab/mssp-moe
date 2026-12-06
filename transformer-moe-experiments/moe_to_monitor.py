"""
Per-expert nn.Module MoE layer implementation, useful for monitoring/debugging.

Each expert is an individual module in a ModuleDict, making it easy to attach
hooks and inspect individual expert behavior with torch_module_monitor.
"""

import torch
import torch.nn as nn

from monitoring import compute_expert_output_stats, parse_monitor_groups
from router import Router


class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = int(config.moe_ratio * config.n_embd)
        self.c_fc   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.expert_hidden_forward_mult = config.expert_hidden_forward_mult

    def forward(self, x):  # x: [num_tokens, n_embd]
        x = self.c_fc(x)
        if self.expert_hidden_forward_mult != 1.0:
            x = x * self.expert_hidden_forward_mult
        x = self.gelu(x)
        x = self.c_proj(x)
        if self.expert_hidden_forward_mult != 1.0:
            x = x * self.expert_hidden_forward_mult
        return x


class MonitorMoELayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_exp = config.n_exp
        self.router = Router(config)
        self.experts = nn.ModuleDict({
            f"expert{i}": Expert(config) for i in range(config.n_exp)
        })
        self.top_k = config.top_k
        mon = parse_monitor_groups(config.router_monitor)
        # the contribution-norm pass is the most expensive diagnostic here, so skip it
        # outright unless a group needs it
        self.mon_contrib_rank = 'per_rank' in mon
        self.mon_aggregation = 'aggregation' in mon
        self.mon_expert_output = self.mon_contrib_rank or self.mon_aggregation

    def forward(self, x):
        B, T, n_embd = x.size()
        num_tokens = B * T
        used_capacity, cb_weight, sec_mask, aux_loss, z_loss, diag = self.router(x)
        x_flat = x.view(num_tokens, n_embd)
        output = torch.zeros(num_tokens, n_embd, device=x.device, dtype=x.dtype)
        # per-(expert, token) contribution magnitude ||w * E(x)||, filled in below.
        # This layer never materializes a dense [n_exp, num_tokens, n_embd] expert
        # output, so it builds the norms directly instead of using contribution_norms().
        contrib_norm = torch.zeros(self.n_exp, num_tokens, device=x.device, dtype=torch.float32)

        for i, expert in enumerate(self.experts.values()):
            # Which tokens go to this expert (any capacity slot set)
            token_mask = sec_mask[:, i, :].any(dim=-1)  # [B*T]
            if not token_mask.any():
                continue
            expert_input = x_flat[token_mask]              # [N_sel, n_embd]
            expert_output = expert(expert_input)            # [N_sel, n_embd]
            # Sum routing weight across capacity slots (only one is nonzero per token)
            weights = cb_weight[token_mask, i, :].sum(-1)  # [N_sel]
            output[token_mask] += weights.unsqueeze(-1) * expert_output
            if self.mon_expert_output:
                with torch.no_grad():
                    contrib_norm[i, token_mask] = weights.abs().to(torch.float32) * \
                        torch.linalg.vector_norm(expert_output, dim=-1, dtype=torch.float32)

        if self.mon_expert_output:
            diag |= compute_expert_output_stats(
                output, contrib_norm, self.top_k,
                want_rank=self.mon_contrib_rank, want_aggregation=self.mon_aggregation)

        return output.view(B, T, n_embd), aux_loss, z_loss, diag
