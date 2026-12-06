"""MoE routing: the ``Router`` module and the ``MoEAggregator`` that collects its
per-layer diagnostics (and the QB expert-bias update signal) across micro-batches.

This module is a leaf (it imports only torch + math), so both the MoE layers
(``nano_moe``, ``moe_to_monitor``) and ``model`` can import ``Router`` from here
without the circular import that previously forced lazy ``from model import Router``.
"""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from monitoring import (compute_distribution_stats, compute_router_preference,
                        compute_routing_weight_stats, parse_monitor_groups,
                        router_output_scale)

# Per-layer diagnostics that are already per-token means over equal-sized
# micro-batches, so they pool as a plain mean. Adding a new one of these needs no
# aggregator code at all -- just emit it from a monitoring function and log it.
# Distribution families emitted as extremes + power sums, pooled into
# mean/std/kurtosis by aggregate_distribution_stats. 'logit' covers every
# token x expert router logit; 'aweight' covers the ACTIVE routing weights only.
DISTRIBUTION_STATS = ('logit', 'aweight')

MEAN_POOLED_STATS = (
    'router_pref',            # [n_exp] pre-top-k distribution over experts
    'weight_by_rank',         # [k]     routing weight of the r-th contributor
    'contribution_by_rank',   # [k]     ||w*E|| of the r-th contributor
    'n_eff_weight',           # scalar  effective experts per token, by weight
    'n_eff_contribution',     # scalar  effective experts per token, by contribution
    'alignment_ratio',        # scalar  ||sum c|| / sum ||c||
)


class Router(nn.Module):

    def __init__(self, config):
        super().__init__()

        # router settings
        self.top_k = config.top_k
        self.n_exp = config.n_exp
        assert self.top_k >= 1 and self.top_k <= config.n_exp
        self.use_noisy_top_k = config.use_noisy_top_k
        self.drop_tokens = config.drop_tokens
        self.train_capacity = config.train_capacity
        self.eval_capacity = config.eval_capacity
        self.min_capacity = config.min_capacity
        self.routing_fn = config.routing_fn

        # moe scaling alpha: scale routing weights by (base_top_k / top_k)^alpha
        self.moe_scaling_alpha = config.moe_scaling_alpha
        self.base_top_k = config.base_top_k
        self.router_forward_mult = config.router_forward_mult

        # auxiliary / load balancing loss settings
        self.use_aux_loss = config.use_aux_loss
        self.use_router_z_loss = config.use_router_z_loss
        # aux loss expert-count normalization: n_exp ** power multiplies the loss.
        # power = 1 (default) is the standard Switch formula (x n_exp); -1 divides by
        # n_exp; 0 leaves the raw sum. Precomputed here as a host-side python float.
        self.aux_loss_n_exp_factor = float(config.n_exp) ** config.aux_loss_n_exp_power
        self.aux_loss_type = config.aux_loss_type
        assert self.aux_loss_type in ("switch", "deepseek"), self.aux_loss_type
        assert self.aux_loss_type != "deepseek" or self.routing_fn in ("sigmoid", "softmax"), self.routing_fn

        # linear projection for (noisy) softmax gating
        # no bias is used, see page 4 eq (4) in (https://arxiv.org/abs/1701.06538)
        self.w_g = nn.Linear(config.n_embd, config.n_exp, bias=False)
        self.w_noise = nn.Linear(config.n_embd, config.n_exp, bias=False) if self.use_noisy_top_k else None

        # expert biases (QB load balancing): a per-expert bias added to the routing
        # logits for *selection* only (not gating). Updated by a controller after each
        # optimizer step (see GPT.moe_routers / MANAGER.aggregate_beta / train.py), not
        # by the optimizer, so it is a buffer (no grad, excluded from configure_optimizers).
        # constant C folded into the routing weights below; divided back out of the
        # weight statistics so they report the raw gate (see monitoring.router_output_scale)
        self.router_output_scale = router_output_scale(config)

        # which diagnostic groups to compute (see monitoring.MONITOR_GROUPS). Plain
        # bools so torch.compile treats them as guarded constants and drops the
        # disabled branches entirely rather than merely skipping the log.
        mon = parse_monitor_groups(config.router_monitor)
        self.mon_logits = 'logits' in mon
        self.mon_active_weights = 'active_weights' in mon
        self.mon_per_expert = 'per_expert' in mon
        # the per-token weight sort feeds both the rank profile and n_eff_by_weight,
        # so it runs if either group wants it
        self.mon_weight_rank = ('per_rank' in mon) or ('aggregation' in mon)

        self.use_expert_bias = config.use_expert_bias
        if self.use_expert_bias:
            self.register_buffer("expert_bias", torch.zeros((1, 1, config.n_exp)))  # [1, 1, n_exp]

    def forward(self, x):
        # run the router in full precision to avoid instability during training
        # see discussion on pg. 9 here: https://arxiv.org/abs/2101.03961
        # setting enabled to False in autocast automatically puts everything in float32
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'

        with torch.amp.autocast(device_type=device_type, enabled=False):
            B, T, _ = x.size()
            num_tokens = B * T

            # eq (4) in (https://arxiv.org/abs/1701.06538)
            logits = self.w_g(x)  # [B, T, n_exp]
            if self.use_noisy_top_k:
                # optionally add noise into the router
                noise = F.softplus(self.w_noise(x))
                noise *= torch.randn_like(noise)
                logits += noise

            # monitoring (see monitoring.py); pure functions, no side effects.
            # Each group is guarded by a constant bool, so a disabled group's work is
            # not merely unlogged -- it is not compiled into the graph at all.
            diag = {}
            if self.mon_per_expert:
                diag |= compute_router_preference(logits, self.routing_fn)
            if self.mon_logits:
                diag |= compute_distribution_stats('logit', logits,
                                                   count=num_tokens * self.n_exp)

            # router z loss
            z_loss = None
            if self.use_router_z_loss:
                z_loss = self.compute_router_z_loss(logits)

            # find top k experts for each token
            beta = None  # QB update signal, populated during training when use_expert_bias
            if self.use_expert_bias:
                # bias affects *selection* only; gate with the UNBIASED logits
                sel_logits = logits + self.expert_bias
                _, top_k_indices = sel_logits.topk(self.top_k, dim=-1)
                top_k_logits = logits.gather(-1, top_k_indices)

                # QB load balancing: per micro-batch beta, later summed/averaged over
                # micro-batches (and DDP ranks) before the per-step bias update
                # (https://github.com/marin-community/marin/issues/3972). Only needed
                # in training; skip in eval so the diag omits 'beta' there.
                if self.training:
                    with torch.no_grad():
                        alpha_t = sel_logits.topk(self.top_k + 1, dim=-1).values[..., -1:]   # [B, T, 1]
                        margin = (sel_logits - alpha_t).reshape(num_tokens, self.n_exp)      # [B*T, n_exp]
                        qb_count = max(1, math.floor(num_tokens * self.top_k / self.n_exp))
                        beta = margin.topk(qb_count, dim=0).values[-1]                        # [n_exp]

            else:
                top_k_logits, top_k_indices = logits.topk(self.top_k, dim=-1) # [B, T, k]

            # expert probabilities for the top-k selection, 0 for non-selected experts, size [B, T, n_exp]
            if self.routing_fn == "softmax":
                # softmax over top-k: fill non-selected with -inf so softmax zeros them out
                # Shazeer et al (https://arxiv.org/abs/1701.06538) does only topk
                # see page 4 eq (3)-(5)
                router_probs = torch.full_like(logits, float('-inf'))  # [B, T, n_exp]
                router_probs.scatter_(-1, top_k_indices, top_k_logits)
                router_probs = F.softmax(router_probs, dim=-1)
            elif self.routing_fn == "sigmoid":
                # sigmoid applied independently per selected expert (no normalization)
                router_probs = torch.zeros_like(logits)  # [B, T, n_exp]
                router_probs.scatter_(-1, top_k_indices, torch.sigmoid(top_k_logits))
            else:
                raise ValueError(f"Unknown routing_fn: {self.routing_fn}")

            # auxiliary load balancing loss
            aux_loss = None
            if self.use_aux_loss and self.aux_loss_type == "deepseek":
                aux_loss = self.compute_aux_loss_deepseek(logits, top_k_indices)
            elif self.use_aux_loss:
                aux_loss = self.compute_aux_loss(router_probs, top_k_indices)

            # scale routing weights by (base_top_k / top_k)^alpha (no-op when alpha = 0 or top_k == base_top_k)
            if self.moe_scaling_alpha != 0.0 and self.top_k != self.base_top_k:
                router_probs = router_probs * (self.base_top_k / self.top_k) ** self.moe_scaling_alpha

            # router output forward multiplier
            if self.router_forward_mult != 1.0:
                router_probs = router_probs * self.router_forward_mult

            # make a multi-hot mask of chosen experts, size [B, T, n_exp]
            # entries are 0 if expert not chosen and 1 if expert chosen
            exp_mask = F.one_hot(top_k_indices, num_classes=self.n_exp)  # [B, T, k, n_exp]
            exp_mask = exp_mask.view(num_tokens, self.top_k, self.n_exp)  # [B * T, k, n_exp]
            exp_mask = exp_mask.permute(1, 0, 2) # [k, B * T, n_exp]

            if self.drop_tokens:
                # --- capacity-based path: drop tokens exceeding expert capacity ---
                exp_capacity = self.get_capacity(num_tokens)

                # compute cumulative sum of each token over experts, this stores
                # the index of each token within the batch of each expert
                # NOTE: cumsum should count all top-1 first, top-2 second, etc.
                # so that we prioritize top experts when dropping tokens (this is
                # done by putting k dimension first for the reshape operation)
                exp_rank = exp_mask.reshape(self.top_k * num_tokens, self.n_exp)  # [k * B * T, n_exp]
                exp_rank = torch.cumsum(exp_rank, dim=0) - 1  # cumulative sum of expert selections [k * B * T, n_exp]
                exp_rank = exp_rank.reshape(self.top_k, num_tokens, self.n_exp)  # [k, B * T, n_exp]

                # mask out (set to zero) entries that go beyond expert capacity
                # compute amount of used capacity by taking a sum over mask
                exp_mask *= torch.lt(exp_rank, exp_capacity) # [k, B * T, n_exp]
                used_capacity = torch.sum(exp_mask, dim=(0, 1)) # [n_exp]

                # mask rank to only include tokens that are selected
                # perform a sum so each row only contains index of token
                # for the expert that is selected in that row
                # result is a matrix that contains the position of each token
                # in the batch of its corresponding expert
                exp_rank = torch.sum(exp_mask * exp_rank, dim=-1)  # [k, B * T]

                # mask probabilities to only include selected experts
                router_probs = router_probs.view(num_tokens, self.n_exp)[None, :] # [1, B * T, n_exp]
                exp_weights = exp_mask * router_probs # [k, B * T, n_exp]

                diag |= compute_routing_weight_stats(
                    exp_weights, exp_mask, self.router_output_scale,
                    want_dist=self.mon_active_weights, want_sum=self.mon_per_expert,
                    want_rank=self.mon_weight_rank)

                # convert rank into one-hot vectors over the available capacity
                # stores the position of each token within the capacity of the selected expert
                exp_rank_sc = F.one_hot(exp_rank, num_classes=exp_capacity) # [k, B * T, exp_capacity]

                # create a vector that stores, for each token, the weight of selected
                # experts at token's position in the capacity of that expert
                # size of tensor is [B * T, n_exp, exp_capacity]
                cb_weight = torch.sum(exp_weights.unsqueeze(3) * exp_rank_sc.unsqueeze(2), dim=0)
                sec_mask = cb_weight.bool() # binary mask of selected experts for each token
                diag |= self._diag_tail(used_capacity, num_tokens, beta, self.mon_per_expert)
                return used_capacity, cb_weight, sec_mask, aux_loss, z_loss, diag

            else:
                # --- no capacity limit: skip rank encoding entirely ---
                used_capacity = torch.sum(exp_mask, dim=(0, 1))  # [n_exp]

                router_probs = router_probs.view(num_tokens, self.n_exp)[None, :]  # [1, B*T, n_exp]
                exp_weights = exp_mask * router_probs  # [k, B*T, n_exp]

                diag |= compute_routing_weight_stats(
                    exp_weights, exp_mask, self.router_output_scale,
                    want_dist=self.mon_active_weights, want_sum=self.mon_per_expert,
                    want_rank=self.mon_weight_rank)

                # collapse k dimension, add trivial capacity dim of 1
                cb_weight = exp_weights.sum(dim=0).unsqueeze(-1)  # [B*T, n_exp, 1]
                sec_mask = cb_weight.bool()
                diag |= self._diag_tail(used_capacity, num_tokens, beta, self.mon_per_expert)
                return used_capacity, cb_weight, sec_mask, aux_loss, z_loss, diag

    @staticmethod
    def _diag_tail(used_capacity, num_tokens, beta=None, want_used_capacity=True):
        """The few diagnostics that come from the routing algorithm itself rather
        than from a monitoring function. 'beta' is present only in training with
        use_expert_bias; its presence/absence is constant within a compiled graph
        (guarded on self.training), so train and eval compile to separate graphs
        each with a static diag structure."""
        tail = {'num_tokens': num_tokens}    # python int (static); always needed
        if want_used_capacity:
            tail['used_capacity'] = used_capacity   # [n_exp] counts (post capacity drop)
        if beta is not None:
            tail['beta'] = beta              # [n_exp]
        return tail

    @torch.no_grad()
    def update_expert_bias(self, beta_mean):
        """Full QB step: b[e] <- b[e] - (beta[e] - mean_e beta), applied in place.

        `beta_mean` is [n_exp], already averaged over micro-batches (and DDP ranks).
        Centering removes the global-shift gauge (adding a constant to all biases
        shifts every logit and the threshold together, leaving top-k unchanged), and
        the in-place sub_ keeps the buffer's storage stable for CUDA-graph replay."""
        self.expert_bias.sub_((beta_mean - beta_mean.mean()).view(1, 1, -1))

    def compute_aux_loss(self, expert_probs: torch.Tensor, indices: torch.Tensor):
        """
        Computes Switch Transformer auxiliary loss (https://arxiv.org/abs/2101.03961)
        See equations (4)-(6) on page 7
        """

        # equation (5): compute ratio of tokens allocated to each expert
        # total number of tokens is defined as total tokens in batch * k
        # (k = 1) for the Switch Transformer
        with torch.no_grad():
            one_hot_indices = F.one_hot(indices, num_classes=self.n_exp)  # [B, T, k, n_exp]
            one_hot_indices = torch.sum(one_hot_indices.float(), dim=2)  # [B, T, n_exp] (sum over k dimension)
            tokens_per_expert = torch.mean(one_hot_indices.float(), dim=(0, 1))

        # equation (6): compute ratio of router probability allocated to each expert
        prob_per_expert = torch.mean(expert_probs.float(), dim=(0, 1))

        # equation (4): take a scaled dot product between prob/token allocation vectors
        # and normalize by the expert count. The standard formula multiplies by n_exp
        # (aux_loss_n_exp_power = 1); the power makes that scaling configurable, which
        # only matters across a sweep where n_exp varies (at fixed n_exp it is
        # equivalent to rescaling aux_loss_weight).
        return self.aux_loss_n_exp_factor * torch.sum(prob_per_expert * tokens_per_expert)

    def compute_aux_loss_deepseek(self, logits: torch.Tensor, indices: torch.Tensor):
        """
        DeepSeek-V3 sequence-wise balance loss (https://arxiv.org/abs/2412.19437, eqs. 17-20),
        averaged over the sequences of the micro-batch:
            L = sum_i f_i P_i,  f_i = M / (K T) * #tokens of the sequence routed to expert i,
                                P_i = 1/T * sum_t s_{i,t} / sum_j s_{j,t},  s = sigmoid(logits)
        f_i = 1 and P_i = 1/M under perfect balance, so L = 1 at every width (no n_exp power).
        The scores are normalized over ALL experts, so P is a distribution over experts and
        shrinking every score together does not lower the loss, unlike compute_aux_loss on
        unnormalized sigmoid gates. Only the aux loss changes, the forward gates stay as they are.
        With softmax routing s/sum_j s_j is the softmax over ALL experts (DeepSeek-V2 eqs. 12-14,
        = the Switch/GShard loss with full-softmax P), not the top-k renormalized forward gates.
        """
        with torch.no_grad():
            one_hot = F.one_hot(indices, num_classes=self.n_exp).sum(dim=2).float()  # [B, T, n_exp]
            f = one_hot.mean(dim=1) * (self.n_exp / self.top_k)                      # [B, n_exp]
        if self.routing_fn == "softmax":
            p = F.softmax(logits.float(), dim=-1).mean(dim=1)                        # [B, n_exp]
        else:
            s = torch.sigmoid(logits.float())                                        # [B, T, n_exp]
            p = (s / s.sum(dim=-1, keepdim=True)).mean(dim=1)                        # [B, n_exp]
        return torch.sum(f * p, dim=-1).mean()

    def compute_router_z_loss(self, logits: torch.Tensor):
        """
        Computes ST-MoE router z loss (https://arxiv.org/abs/2202.08906)
        See equation (5) on page 7
        """
        z_loss = torch.logsumexp(logits, dim=-1) ** 2.0  # [B, T, n_exp]

        # sum over all tokens and divide by total number of tokens
        return torch.mean(z_loss)

    def get_capacity(self, tokens_per_batch):
        # expert capacity is given by (tokens_per_batch / num_experts) * capacity_factor
        # see eq (3) in Switch Transformer (https://arxiv.org/abs/2101.03961)
        capacity_factor = self.train_capacity if self.training else self.eval_capacity
        capacity = math.floor(self.top_k * capacity_factor * tokens_per_batch / self.n_exp)
        capacity += capacity % 2 # make sure capacity is an even number
        capacity = max(capacity, self.min_capacity) # use min capacity
        assert capacity > 0
        return int(capacity)


class MoEAggregator:
    """
    Eager-side accumulator for MoE diagnostics across MoE layers and micro-batches,
    and the per-step aggregator for the QB expert-bias update signal.

    Since the refactor to make the model torch.compile / CUDA-graph friendly, the
    model no longer calls into MANAGER during the forward pass. Instead each MoE
    layer returns its diagnostics as plain tensors, GPT.forward gathers them into a
    per-layer list of dicts (``moe_diags``), and the eager training loop calls
    ``append_micro_batch(moe_diags)`` after each micro-batch. That method clones the
    tensors out of the (potentially CUDA-graph-managed) forward output pool so they
    remain valid to read (``.item()`` / ``.cpu()``) at logging time.

    Beyond diagnostics, this class is now training-critical: it accumulates the QB
    ``beta`` signal across micro-batches and (via ``aggregate_beta``) all-reduces it
    across DDP ranks so every rank applies the identical expert-bias update.

    Auxiliary and router-z losses are not routed through here: they stay inside the
    autograd graph and are summed inside GPT.forward.

    Stats are appended in layer order per micro-batch (layer 0, 1, ..., n-1, then
    layer 0, 1, ... for the next micro-batch). ``aggregate_*`` groups by layer
    position via ``[layer_i::n_moe_layers]`` and averages across micro-batches.
    """

    def __init__(self):
        self.expert_stats = []
        self.output_rms_stats = []
        self.dist_stats = {p: [] for p in DISTRIBUTION_STATS}
        self.mean_stats = {k: [] for k in MEAN_POOLED_STATS}
        # QB expert-bias controller: on-device running SUM of per-layer beta across
        # micro-batches [n_moe_layers, n_exp], plus the micro-batch count. Kept on
        # device (no per-step CPU sync) and finalized once per optimizer step.
        self.beta_accum = None
        self.beta_count = 0

    def append_micro_batch(self, moe_diags):
        """Append one micro-batch worth of per-layer diagnostics.

        ``moe_diags`` is a list (in MoE-layer order) of dicts as produced by the
        MoE layers / Router (keys: used_capacity, num_tokens, weight_sum, w_max,
        w_min, router_pref, logit_max, logit_min, logit_moments, logit_count,
        out_rms, and beta in training).
        Every tensor is detached and cloned so it is decoupled from the forward
        pass's (possibly CUDA-graph static) memory."""
        # Keys are absent when their monitoring group is disabled (router_monitor),
        # so every read is guarded rather than assumed present.
        for diag in moe_diags:
            if 'weight_sum' in diag:
                self.expert_stats.append({
                    'used_capacity': diag['used_capacity'].detach().clone(),
                    'num_tokens': diag['num_tokens'],
                    'weight_sum': diag['weight_sum'].detach().clone(),
                })
            if 'out_rms' in diag:
                self.output_rms_stats.append(diag['out_rms'].detach().clone())
            for prefix in DISTRIBUTION_STATS:
                if f'{prefix}_max' not in diag:
                    continue
                count = diag[f'{prefix}_count']
                self.dist_stats[prefix].append((
                    diag[f'{prefix}_max'].detach().clone(),
                    diag[f'{prefix}_min'].detach().clone(),
                    diag[f'{prefix}_moments'].detach().clone(),
                    count.detach().clone() if torch.is_tensor(count) else count,
                ))
            for key in MEAN_POOLED_STATS:
                if key in diag:
                    self.mean_stats[key].append(diag[key].detach().clone())

        # QB expert bias: accumulate this micro-batch's per-layer beta. 'beta' is present
        # only in training with use_expert_bias. Read here (the safe point, before the next
        # forward overwrites the CUDA-graph pool) and summed into our own buffer; beta is
        # already detached (computed under no_grad), so no clone is needed.
        if moe_diags and 'beta' in moe_diags[0]:
            betas = torch.stack([diag['beta'] for diag in moe_diags])  # [n_moe_layers, n_exp]
            if self.beta_accum is None:
                self.beta_accum = torch.zeros_like(betas)
            self.beta_accum += betas
            self.beta_count += 1

    # --- expert stats (token fractions + load-conditioned average routing weights) ---
    def aggregate_expert_stats(self, n_moe_layers):
        """Pool expert stats across micro-batches for each MoE layer.

        Returns (tokens, weights), each a list of n_moe_layers CPU tensors [n_exp]:
        - tokens:  fraction of tokens that activate each expert
                   = (sum_mb sum_t EXPERT_ACTIVATION) / (sum_mb NUM_TOKENS)
        - weights: *load-conditioned* average routing weight, i.e. the mean routing
                   weight over only the tokens that actually activate the expert
                   = (sum_mb sum_t ROUTING_PROBABILITY) / (sum_mb sum_t EXPERT_ACTIVATION)

        Both are pooled (sum of numerators / sum of denominators) rather than
        averaging per-micro-batch ratios: the denominators differ across
        micro-batches, so a mean-of-ratios would be biased. An expert that receives
        no tokens in the entire step has an undefined conditional weight and is
        reported as NaN (rather than a misleading 0).
        """
        if not self.expert_stats:
            return [], []
        token_results = []
        weight_results = []
        for layer_i in range(n_moe_layers):
            layer_entries = self.expert_stats[layer_i::n_moe_layers]
            act_sum = None   # [n_exp] total EXPERT_ACTIVATION count over the step
            w_sum = None     # [n_exp] total routing-weight mass over the step
            tok_total = 0    # total tokens over the step
            for entry in layer_entries:
                uc = entry['used_capacity'].float()
                ws = entry['weight_sum'].float()
                act_sum = uc if act_sum is None else act_sum + uc
                w_sum = ws if w_sum is None else w_sum + ws
                tok_total += entry['num_tokens']
            token_results.append((act_sum / tok_total).cpu())
            # clamp only guards the division; the where() picks NaN for dead experts
            cond_weight = torch.where(act_sum > 0,
                                      w_sum / act_sum.clamp(min=1.0),
                                      torch.full_like(w_sum, float('nan')))
            weight_results.append(cond_weight.cpu())
        return token_results, weight_results

    def reset_expert_stats(self):
        self.expert_stats = []

    # --- output RMS (per-element, batch/width invariant) ---
    def aggregate_output_rms(self, n_moe_layers):
        """Pool per-micro-batch RMS values for each MoE layer.

        RMS values combine in quadrature, not linearly: the RMS over the whole step
        is sqrt(mean(rms_mb^2)) (exact when micro-batches have equal element counts,
        which they do), not mean(rms_mb).
        Returns a list of n_moe_layers CPU scalars."""
        if not self.output_rms_stats:
            return []
        results = []
        for layer_i in range(n_moe_layers):
            layer_entries = self.output_rms_stats[layer_i::n_moe_layers]
            results.append(torch.stack(layer_entries).pow(2).mean().sqrt().cpu())
        return results

    def reset_output_rms(self):
        self.output_rms_stats = []

    # --- distribution families (logits, active routing weights) ---
    def aggregate_distribution_stats(self, prefix, n_moe_layers):
        """Distribution statistics of a value family, per MoE layer.

        Returns a list of n_moe_layers dicts with keys mean/min/max/std/kurtosis
        (python floats). Extremes reduce as max-of-maxes / min-of-mins; mean, std and
        kurtosis are formed from power sums pooled over the whole step (sum S1..S4,
        sum N, then the moments once) -- per-micro-batch stds or kurtoses cannot be
        averaged, as that discards the between-micro-batch variation of the mean.

        The entry count may be a python int (logits: statically known) or a tensor
        (active weights: data-dependent under capacity dropping); both pool the same
        way. kurtosis is the *excess* (Fisher) kurtosis: 0 for a Gaussian.
        """
        entries_all = self.dist_stats.get(prefix, [])
        if not entries_all:
            return []
        maxes, mins = self._aggregate_extremes(
            [(e[0], e[1]) for e in entries_all], n_moe_layers)
        results = []
        for layer_i in range(n_moe_layers):
            entries = entries_all[layer_i::n_moe_layers]
            acc = torch.zeros(4, dtype=torch.float64)
            n = 0.0
            for _, _, moments, count in entries:
                acc += moments.double().cpu()
                n += float(count)
            if n == 0:
                results.append({k: float('nan') for k in
                                ('mean', 'min', 'max', 'std', 'kurtosis')})
                continue
            s1, s2, s3, s4 = (acc / n).tolist()      # E[x], E[x^2], E[x^3], E[x^4]
            mean = s1
            var = max(s2 - mean ** 2, 0.0)           # clamp: guards rounding to <0
            std = math.sqrt(var)
            m4 = s4 - 4 * mean * s3 + 6 * mean ** 2 * s2 - 3 * mean ** 4
            kurt = (m4 / (var ** 2) - 3.0) if var > 0 else float('nan')
            results.append({
                'mean': mean,
                'min': mins[layer_i].item(),
                'max': maxes[layer_i].item(),
                'std': std,
                'kurtosis': kurt,
            })
        return results

    def reset_distribution_stats(self):
        self.dist_stats = {p: [] for p in DISTRIBUTION_STATS}

    @staticmethod
    def _aggregate_extremes(extremes, n_moe_layers):
        """Shared reducer for (max, min) tuple lists: max-of-maxes / min-of-mins
        per MoE layer across micro-batches."""
        if not extremes:
            return [], []
        maxes, mins = [], []
        for layer_i in range(n_moe_layers):
            layer_entries = extremes[layer_i::n_moe_layers]
            maxes.append(torch.stack([e[0] for e in layer_entries]).max().cpu())
            mins.append(torch.stack([e[1] for e in layer_entries]).min().cpu())
        return maxes, mins

    # --- mean-pooled per-token statistics (see MEAN_POOLED_STATS) ---
    def aggregate_mean_stat(self, name, n_moe_layers):
        """Average a mean-pooled statistic across micro-batches, per MoE layer.

        Each entry is already a per-token mean over an equal-sized micro-batch, so a
        plain mean is correct here (unlike the expert stats and logit moments, which
        must be pooled from raw sums). Returns a list of n_moe_layers CPU tensors."""
        entries = self.mean_stats.get(name, [])
        if not entries:
            return []
        return [torch.stack(entries[i::n_moe_layers]).mean(dim=0).cpu()
                for i in range(n_moe_layers)]

    def reset_mean_stats(self):
        self.mean_stats = {k: [] for k in MEAN_POOLED_STATS}

    # --- QB expert-bias controller ---
    def reset_beta(self):
        self.beta_accum = None
        self.beta_count = 0

    def aggregate_beta(self, world_size=1):
        """Mean beta over (micro-batches x DDP ranks) for the QB bias update.

        Returns a [n_moe_layers, n_exp] tensor (on device) or None if no beta was
        accumulated this step. Runs an all_reduce(SUM) when world_size > 1, so ALL
        ranks must call it (it is a collective) and every rank gets the identical
        result -> identical in-place bias update -> buffers stay in sync across ranks.
        The whole path stays on device (no .item()/.cpu()) to avoid a per-step sync."""
        if self.beta_accum is None or self.beta_count == 0:
            return None
        total = self.beta_accum
        if world_size > 1:
            import torch.distributed as dist
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return total / (self.beta_count * world_size)


MANAGER = MoEAggregator()
