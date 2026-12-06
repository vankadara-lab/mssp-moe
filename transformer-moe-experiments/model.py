"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import RMSNorm
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from router import Router
from nano_moe import NanoMoELayer
from moe_to_monitor import MonitorMoELayer
from soft_moe import SoftMoELayer
from scaling import get_scaling_config, classify_parameter, compute_fans
from muon import MuonWithAdamW

# roles updated by Muon when optimizer_type == "muon"; embedding, output, norms and biases stay on AdamW
MUON_ROLES = {'attn_qkv', 'attn_proj', 'mlp_up', 'mlp_down', 'expert_up', 'expert_down', 'router'}


def build_rope_cache(seq_len, n_elem, device=None, base=10000, condense_ratio=1):
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2, device=device).float() / n_elem))
    seq_idx = torch.arange(seq_len, device=device) / condense_ratio
    idx_theta = torch.outer(seq_idx, theta).repeat(1, 2)
    return torch.cos(idx_theta), torch.sin(idx_theta)


def apply_rope(x, cos, sin):
    head_size = x.size(-1)
    x1 = x[..., :head_size // 2]
    x2 = x[..., head_size // 2:]
    rotated = torch.cat((-x2, x1), dim=-1)
    roped = (x * cos) + (rotated * sin)
    return roped.to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):

    def __init__(self, config, scaling_config=None):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.config = config
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.attn_bias)
        # qk norm
        self.q_norm = RMSNorm(config.n_embd // config.n_head, eps=config.rms_norm_epsilon, elementwise_affine=False) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(config.n_embd // config.n_head, eps=config.rms_norm_epsilon, elementwise_affine=False) if config.qk_norm else nn.Identity()
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.attn_bias)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # attention logit scale from scaling config
        head_dim = config.n_embd // config.n_head
        if scaling_config is not None:
            self.attn_scale = scaling_config.attn_scale(head_dim, config)
        else:
            self.attn_scale = None
        # forward-pass multiplier applied to SDPA output
        self.attn_forward_mult = config.attn_forward_mult

    def forward(self, x, cos, sin):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # apply qk norm on the head dimension (as in https://arxiv.org/pdf/2309.14322)
        if self.config.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # apply rotary position embeddings (RoPE)
        rope_n_elem = int((self.config.n_embd // self.config.n_head) * self.config.rope_rotary_percentage)
        q_roped = apply_rope(q[..., :rope_n_elem], cos, sin)
        k_roped = apply_rope(k[..., :rope_n_elem], cos, sin)
        q = torch.cat((q_roped, q[..., rope_n_elem:]), dim=-1)
        k = torch.cat((k_roped, k[..., rope_n_elem:]), dim=-1)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        sdpa_kwargs = dict(attn_mask=None, is_causal=True)
        if self.attn_scale is not None:
            sdpa_kwargs['scale'] = self.attn_scale
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        if self.attn_forward_mult != 1.0:
            y = y * self.attn_forward_mult

        # re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = config.mlp_ratio * config.n_embd
        self.c_fc    = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dense_hidden_forward_mult = config.dense_hidden_forward_mult

    def forward(self, x):
        x = self.c_fc(x)
        if self.dense_hidden_forward_mult != 1.0:
            x = x * self.dense_hidden_forward_mult
        x = self.gelu(x)
        x = self.c_proj(x)
        if self.dense_hidden_forward_mult != 1.0:
            x = x * self.dense_hidden_forward_mult
        return x

class Block(nn.Module):

    def __init__(self, config, use_moe=False, scaling_config=None):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd, eps=config.rms_norm_epsilon, elementwise_affine=config.rms_norm_elementwise_affine)
        self.attn = CausalSelfAttention(config, scaling_config=scaling_config)
        self.ln_2 = RMSNorm(config.n_embd, eps=config.rms_norm_epsilon, elementwise_affine=config.rms_norm_elementwise_affine)
        self.use_moe = use_moe
        # depth scaling: scale each residual branch output by base_depth/n_layer so that
        # the total residual update stays O(1) regardless of depth (CompleteP)
        self.depth_scale = config.base_depth / config.n_layer if config.depth_scaling else 1.0
        if use_moe:
            if config.moe_implementation == "nanomoe":
                self.expert_module = NanoMoELayer(config)
            elif config.moe_implementation == "monitor":
                self.expert_module = MonitorMoELayer(config)
            elif config.moe_implementation == "softmoe":
                self.expert_module = SoftMoELayer(config)
            else:
                raise ValueError(f"Unknown moe_implementation: {config.moe_implementation}")
        else:
            self.mlp = MLP(config)

    def forward(self, x, cos, sin):
        x = x + self.depth_scale * self.attn(self.ln_1(x), cos, sin)
        if self.use_moe:
            moe_out, aux_loss, z_loss, diag = self.expert_module(self.ln_2(x))
            x = x + self.depth_scale * moe_out
            return x, (aux_loss, z_loss, diag)
        else:
            x = x + self.depth_scale * self.mlp(self.ln_2(x))
            return x, None

@dataclass
class GPTConfig:
    sequence_length: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    mlp_ratio: int = 4  # dense MLP hidden dim = mlp_ratio * n_embd
    bias: bool = False # bias in Linears (MLP layers)
    attn_bias: bool = False # separate bias toggle for attention c_attn and c_proj
    weight_tying: bool = False # tie wte and lm_head weights
    rms_norm_epsilon: float | None = None # if None, defaults to torch.finfo(x.dtype).eps
    rms_norm_elementwise_affine: bool = True
    qk_norm: bool = True # apply RMSNorm to q and k in attention
    use_final_ln: bool = True # apply RMSNorm to residual stream before the LM head

    # RoPE configs
    rope_base: int = 10000          # base frequency for RoPE inverse frequencies
    rope_rotary_percentage: float = 1.0  # fraction of head_size to apply RoPE to (1.0 = full)
    rope_condense_ratio: int = 1    # position index condensation ratio

    # MoE-related configs
    moe_implementation: str = "nanomoe"  # "nanomoe" (batched BMM) or "monitor" (per-expert modules)
    n_exp: int = 1 # if n_exp = 1 we just use regular MLP layers
    top_k: int = 2
    use_aux_loss: bool = False # apply auxiliary loss (from Switch Transformer) in router
    use_router_z_loss: bool = False # apply router z loss (from ST-MoE)
    use_noisy_top_k: bool = False
    aux_loss_weight: float = 0.01 # default setting from Switch Transformer (see top of page 8)
    aux_loss_n_exp_power: float = 1.0 # aux loss scaled by n_exp**power (1 = standard x n_exp, -1 = divide, 0 = raw sum)
    aux_loss_type: str = "switch" # "switch" (sum f_i P_i on the selected gates, x n_exp**power) or "deepseek" (DeepSeek-V3 sequence-wise loss, see Router)
    router_z_loss_weight: float = 0.001 # default setting from ST-MoE (see page 8 eq. 6)
    drop_tokens: bool = True  # enforce expert capacity limit; False = no token dropping
    train_capacity: float = 1.25  # default setting from ST-MoE (see top of page 6)
    eval_capacity: float = 2.0
    min_capacity: int = 4  # minimum batch size to send to any single expert
    stride: int = 2 # one in every stride layers are converted to an MoE
    n_dense_layers_before_moe: int = 0  # first n layers are always dense, regardless of stride
    routing_fn: str = "sigmoid"  # "softmax" or "sigmoid" for expert weight computation
    fixed_router: bool = False
    use_expert_bias: bool = False  # QB per-expert routing bias, updated by a controller after each step
    router_monitor: str = "all"  # which router diagnostics to compute: "all", "none", or a
                                 # comma-separated subset of monitoring.MONITOR_GROUPS
    moe_ratio: int | float = 4  # expert MLP hidden dim = moe_ratio * n_embd

    # gradient checkpointing
    gradient_checkpointing: bool = False

    # scaling configs
    scaling: str = "standard"  # scaling config name (see scaling.py registry)
    moe_scaling_alpha: float = 0.0  # scale routing weights by (base_top_k / top_k)^alpha (0 = no-op)
    base_top_k: int = 1  # reference top_k for moe_scaling_alpha (scaling is 1 when top_k == base_top_k)

    # forward-pass multipliers (for HP tuning, reported under scaling)
    input_forward_mult: float = 1.0
    attn_forward_mult: float = 1.0
    dense_hidden_forward_mult: float = 1.0
    expert_hidden_forward_mult: float = 1.0
    output_forward_mult: float = 1.0
    router_forward_mult: float = 1.0

    # per-role LR multipliers (additional factor on top of scaling config)
    attn_qkv_lr_mult: float = 1.0
    attn_proj_lr_mult: float = 1.0
    mlp_up_lr_mult: float = 1.0
    mlp_down_lr_mult: float = 1.0
    expert_up_lr_mult: float = 1.0
    expert_down_lr_mult: float = 1.0
    router_lr_mult: float = 1.0
    input_lr_mult: float = 1.0
    output_lr_mult: float = 1.0

    # per-role init multipliers (additional factor on init std, on top of scaling config)
    attn_qkv_init_mult: float = 1.0
    attn_proj_init_mult: float = 1.0
    mlp_up_init_mult: float = 1.0
    mlp_down_init_mult: float = 1.0
    expert_up_init_mult: float = 1.0
    expert_down_init_mult: float = 1.0
    router_init_mult: float = 1.0
    input_init_mult: float = 1.0
    output_init_mult: float = 1.0

    # depth scaling: multiply each residual branch output by base_depth/n_layer
    depth_scaling: bool = False
    base_depth: int = 8  # reference depth; LR tuned at this depth transfers to all depths

    # tied expert initialization: copy expert 0 weights to all other experts
    tied_expert_init: bool = False


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.sequence_length is not None
        self.config = config

        # load scaling config
        self.scaling = get_scaling_config(config.scaling)

        if config.n_exp == 1:
            # create normal transformer blocks
            blocks = nn.ModuleList([Block(config, scaling_config=self.scaling) for _ in range(config.n_layer)])
        else:
            # create transformer blocks, placing an MoE block every <stride> layers
            blocks = []
            for i in range(config.n_layer):
                # we start with a dense layer, then every <stride> layers use MoE
                use_moe = (i >= config.n_dense_layers_before_moe) and ((i % config.stride) == (config.stride - 1))
                blocks.append(Block(config, use_moe=use_moe, scaling_config=self.scaling))
            blocks = nn.ModuleList(blocks)

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = blocks,
            ln_f = (RMSNorm(config.n_embd, eps=config.rms_norm_epsilon, elementwise_affine=config.rms_norm_elementwise_affine)
                    if config.use_final_ln else nn.Identity()),
        ))
        rope_n_elem = int((config.n_embd // config.n_head) * config.rope_rotary_percentage)
        cos, sin = build_rope_cache(config.sequence_length, rope_n_elem)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.weight_tying:
            self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # forward-pass scales (compose config multipliers with scaling config methods)
        self.effective_input_forward_mult = config.input_forward_mult * self.scaling.input_embed_scale(config)
        self.effective_output_forward_mult = config.output_forward_mult * self.scaling.output_logit_scale(config)
        # depth scaling: aux / z losses are averaged over layers, normalized to their sum at base_depth
        self.depth_loss_scale = config.base_depth / config.n_layer if config.depth_scaling else 1.0

        # initialize all weights via the scaling config
        self._apply_init()

        # freeze router weights for uniform routing
        if config.fixed_router:
            for m in self.modules():
                if isinstance(m, (SoftMoELayer, Router)):
                    nn.init.zeros_(m.w_g.weight)
                    m.w_g.weight.requires_grad = False

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self):
        """
        Return the number of parameters in the model.
        When weight_tying is enabled, wte and lm_head share the same tensor
        so they are only counted once.  When disabled, both are separate and
        both are counted.  RoPE buffers are not parameters, so nothing to subtract.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    @torch.no_grad()
    def _apply_init(self):
        """Initialize all parameters using the scaling config."""
        for name, p in self.named_parameters():
            role = classify_parameter(name)
            if role == 'bias':
                self.scaling.init_bias(p)
            else:
                fan_in, fan_out = compute_fans(p, role)
                self.scaling.init_weight(role, p, fan_in, fan_out, self.config)
                mult = self._role_init_mult(role)
                if mult != 1.0:
                    p.mul_(mult)

        if self.config.tied_expert_init and self.config.n_exp > 1:
            self._tie_expert_init()

    def _tie_expert_init(self):
        """Copy expert 0 weights/biases to all other experts in each MoE layer."""
        for block in self.transformer.h:
            moe = getattr(block, 'expert_module', None)
            if moe is None:
                continue

            if isinstance(moe, (NanoMoELayer, SoftMoELayer)):
                experts = moe.experts
                for i in range(1, experts.c_fc.shape[0]):
                    experts.c_fc[i].copy_(experts.c_fc[0])
                    experts.c_proj[i].copy_(experts.c_proj[0])
                    if experts.fc_bias is not None:
                        experts.fc_bias[i].copy_(experts.fc_bias[0])
                    if experts.proj_bias is not None:
                        experts.proj_bias[i].copy_(experts.proj_bias[0])

            elif isinstance(moe, MonitorMoELayer):
                expert_list = list(moe.experts.values())
                expert0 = expert_list[0]
                for expert in expert_list[1:]:
                    expert.c_fc.weight.copy_(expert0.c_fc.weight)
                    expert.c_proj.weight.copy_(expert0.c_proj.weight)
                    if expert.c_fc.bias is not None:
                        expert.c_fc.bias.copy_(expert0.c_fc.bias)
                    if expert.c_proj.bias is not None:
                        expert.c_proj.bias.copy_(expert0.c_proj.bias)

            else:
                raise ValueError(f"tied_expert_init: unknown MoE layer type {type(moe).__name__}")

    def moe_routers(self):
        """Routers of the MoE blocks, in the same order that forward() emits moe_diags
        (and hence the order MANAGER indexes per-layer stats / beta). softmoe blocks
        have no router and are skipped (QB is a no-op when top_k == n_exp)."""
        return [b.expert_module.router for b in self.transformer.h
                if getattr(b, 'use_moe', False) and hasattr(b.expert_module, 'router')]

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.sequence_length, f"Cannot forward sequence of length {t}, block size is only {self.config.sequence_length}"

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        x = tok_emb
        if self.effective_input_forward_mult != 1.0:
            x = x * self.effective_input_forward_mult
        cos = self.cos[:t]
        sin = self.sin[:t]
        # gather per-MoE-layer auxiliary/z-loss terms and diagnostic dicts as we go.
        # blocks return (x, None) when dense or (x, (aux, z, diag)) when MoE.
        aux_terms, z_terms, moe_diags = [], [], []
        for block in self.transformer.h:
            if self.config.gradient_checkpointing and self.training:
                x, moe_out = torch_checkpoint(
                    block, x, cos, sin,
                    use_reentrant=False,
                )
            else:
                x, moe_out = block(x, cos, sin)
            if moe_out is not None:
                aux, z, diag = moe_out
                aux_terms.append(aux)
                z_terms.append(z)
                moe_diags.append(diag)
        x = self.transformer.ln_f(x)

        if self.effective_output_forward_mult != 1.0:
            x = x * self.effective_output_forward_mult

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

            # compute total_loss = ce_loss + weighted aux/z-loss (used for backprop).
            # aux/z are summed across MoE layers here, inside forward, so they stay in
            # the autograd graph (differentiable) under torch.compile.
            # A layer contributes None when it has no such loss to give: soft MoE has
            # no auxiliary load-balancing loss, since every token goes to every expert
            # and there is no load to balance. Skip those rather than summing them, and
            # leave the loss as None if no layer contributed at all, so that callers can
            # tell "this loss does not apply here" from "this loss is zero".
            total_loss = ce_loss
            aux_loss = None
            z_loss = None
            if self.config.n_exp > 1 and self.config.use_aux_loss:
                terms = [t for t in aux_terms if t is not None]
                if terms:
                    aux_loss = sum(terms)
                    if self.depth_loss_scale != 1.0:
                        aux_loss = aux_loss * self.depth_loss_scale
                    total_loss = total_loss + self.config.aux_loss_weight * aux_loss
            if self.config.n_exp > 1 and self.config.use_router_z_loss:
                terms = [t for t in z_terms if t is not None]
                if terms:
                    z_loss = sum(terms)
                    if self.depth_loss_scale != 1.0:
                        z_loss = z_loss * self.depth_loss_scale
                    total_loss = total_loss + self.config.router_z_loss_weight * z_loss
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            ce_loss = total_loss = aux_loss = z_loss = None

        return logits, ce_loss, total_loss, aux_loss, z_loss, moe_diags

    def _role_lr_mult(self, role):
        mapping = {
            'attn_qkv': self.config.attn_qkv_lr_mult,
            'attn_proj': self.config.attn_proj_lr_mult,
            'mlp_up': self.config.mlp_up_lr_mult,
            'mlp_down': self.config.mlp_down_lr_mult,
            'expert_up': self.config.expert_up_lr_mult,
            'expert_down': self.config.expert_down_lr_mult,
            'router': self.config.router_lr_mult,
            'embedding': self.config.input_lr_mult,
            'output': self.config.output_lr_mult,
        }
        return mapping.get(role, 1.0)

    def _role_init_mult(self, role):
        mapping = {
            'attn_qkv': self.config.attn_qkv_init_mult,
            'attn_proj': self.config.attn_proj_init_mult,
            'mlp_up': self.config.mlp_up_init_mult,
            'mlp_down': self.config.mlp_down_init_mult,
            'expert_up': self.config.expert_up_init_mult,
            'expert_down': self.config.expert_down_init_mult,
            'router': self.config.router_init_mult,
            'embedding': self.config.input_init_mult,
            'output': self.config.output_init_mult,
        }
        return mapping.get(role, 1.0)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type, eps=1e-8, optimizer_type="adamw",
                             muon_lr=None, muon_momentum=0.9, muon_nesterov=False, muon_ns_steps=8,
                             muon_ns_coefficients="polar_express", weight_decay_mode="coupled"):
        # weight_decay_mode sets the per-step decay p *= 1 - d_t of every tensor:
        #   "coupled"      d_t = weight_decay * lr_t, lr_t without the per-tensor lr_scale (the Muon LR
        #                  for Muon matrices), so it scales with the absolute LR but not with width
        #   "independent"  d_t = weight_decay * lr_t / lr_max, only the schedule shape, so the decay is
        #                  independent of both the absolute LR and the width
        assert weight_decay_mode in ("coupled", "independent"), weight_decay_mode
        # role-aware parameter grouping using scaling config
        groups = {}
        muon_groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            role = classify_parameter(name)
            if optimizer_type == "muon" and role in MUON_ROLES and p.dim() >= 2:
                # Muon: lr = muon_lr * sqrt(fan_out / fan_in) per matrix, replacing the
                # Adam lr_scale and the (Adam-tuned) role lr mults. c_attn is three
                # stacked [N, N] blocks (q, k, v), each orthogonalized and scaled on its own.
                # Expressed relative to learning_rate so train.py's schedule applies unchanged.
                # The shape factor scales the orthogonalized update inside the optimizer (as
                # Emerging-Optimizers' scale_mode="unit_rms_norm"), so lr_s holds only the Muon LR.
                splits = 3 if role == 'attn_qkv' else 1
                fan_in, fan_out = compute_fans(p, role)
                shape_s = (fan_out / splits / fan_in) ** 0.5
                lr_s = (muon_lr if muon_lr is not None else learning_rate) / learning_rate
                # decoupled weight decay tied to the Muon LR, p -= muon_lr_t * weight_decay * p,
                # as in NVIDIA Emerging-Optimizers Muon (weight_decay_method="decoupled")
                wd = weight_decay
                if weight_decay_mode == "independent":
                    wd = weight_decay / (learning_rate * lr_s)
                muon_groups.setdefault((wd, lr_s, splits, shape_s), []).append(p)
                continue
            lr_s = self.scaling.lr_scale(role, self.config)
            lr_s *= self._role_lr_mult(role)
            eps_s = self.scaling.eps_scale(role, self.config)
            # depth scaling: Adam epsilon for in-block params (incl. the pre-LN gains, but not
            # the final norm) scales as base_depth/n_layer, matching the reduced residual
            # branch magnitude at deeper models
            if self.config.depth_scaling and (role in {
                'attn_qkv', 'attn_proj',
                'expert_up', 'expert_down',
                'mlp_up', 'mlp_down',
                'router',
            } or (role == 'norm' and name.startswith('transformer.h.'))):
                eps_s *= self.config.base_depth / self.config.n_layer
            group_eps = eps * eps_s
            # weight decay for all tensors, but we correct for the learning rate scaling so that
            # all tensors have the same effective weight decay NOTE this is important for principled scaling experiments
            # but it significantly changes the role of the weight decay hyperparameter compared to standard practice.
            # In this setup, one would likely want to decrease the weight decay value as we increase model size and training time
            # see e.g. https://arxiv.org/pdf/2505.13738? for the role of weight decay in the standard setup
            wd = weight_decay / lr_s
            if weight_decay_mode == "independent":
                wd = weight_decay / (learning_rate * lr_s)
            key = (wd, lr_s, group_eps)
            groups.setdefault(key, []).append(p)

        optim_groups = [
            {'params': params, 'weight_decay': wd, 'lr_scale': lr_s, 'eps': group_eps}
            for (wd, lr_s, group_eps), params in groups.items()
        ]
        optim_groups += [
            {'params': params, 'weight_decay': wd, 'lr_scale': lr_s, 'use_muon': True, 'splits': splits,
             'shape_scale': shape_s}
            for (wd, lr_s, splits, shape_s), params in muon_groups.items()
        ]
        num_param_groups = len(optim_groups)
        total_params = sum(p.numel() for g in optim_groups for p in g['params'])
        total_tensors = sum(len(g['params']) for g in optim_groups)
        print(f"num parameter groups: {num_param_groups}, {total_tensors} tensors, {total_params:,} parameters (all decayed)")

        if optimizer_type == "adamw":
            # Create AdamW optimizer and use the fused version if it is available
            fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
            use_fused = fused_available and device_type == 'cuda'
            extra_args = dict(fused=True) if use_fused else dict()
            optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
            print(f"using fused AdamW: {use_fused}")
        elif optimizer_type == "sgd":
            # Strip weight_decay from param groups; SGD only needs params and lr_scale
            sgd_groups = [
                {'params': g['params'], 'lr_scale': g['lr_scale']}
                for g in optim_groups
            ]
            optimizer = torch.optim.SGD(sgd_groups, lr=learning_rate)
            print("using SGD")
        elif optimizer_type == "muon":
            optimizer = MuonWithAdamW(optim_groups, lr=learning_rate, momentum=muon_momentum,
                                      nesterov=muon_nesterov, ns_steps=muon_ns_steps,
                                      ns_coefficients=muon_ns_coefficients, betas=betas)
            n_muon = sum(len(g['params']) for g in optim_groups if g.get('use_muon'))
            print(f"using Muon for {n_muon} matrices, AdamW for the rest")
        else:
            raise ValueError(f"Unknown optimizer_type: {optimizer_type}")

        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at sequence_length
            idx_cond = idx if idx.size(1) <= self.config.sequence_length else idx[:, -self.config.sequence_length:]
            # forward the model to get the logits for the index in the sequence
            logits, _, _, _, _, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx   
