
# model
n_layer = 8
n_head = 16
n_embd = 1024
stride = 1  # full moe

# moe (Regime I: n_exp fixed, expert hidden width = moe_ratio * n_embd co-scales with width)
moe_implementation = "nanomoe"
n_exp = 8
top_k = 4
use_aux_loss = False
use_expert_bias = True
moe_ratio = 0.5
routing_fn = "sigmoid"

# total batch size
sequence_length = 1024
micro_batch_size = 1
gradient_accumulation_steps = 512

max_steps = 4768
warmup_steps = 1400

# scaling (Regime-I MSSP = muP with a zero-initialised router; experts are NOT tied,
# tying is the Regime-III correction used by config/allscale/mssp)
scaling = "mssp_fixed_e"
moe_scaling_alpha = 1.0
tied_expert_init = False

# tuned multipliers and LR (the muP optimum, shared with config/fixede/mup)
learning_rate = 4.64159e-03
attn_forward_mult     = 0.25
input_lr_mult         = 16
attn_qkv_lr_mult      = 2
attn_proj_lr_mult     = 2
expert_up_lr_mult     = 2
expert_down_lr_mult   = 128
router_lr_mult        = 8
output_lr_mult        = 8

# init mults (global = 0.25)
input_init_mult       = 0.25
attn_qkv_init_mult    = 0.25
attn_proj_init_mult   = 0.25
expert_up_init_mult   = 0.25
expert_down_init_mult = 0.25
router_init_mult      = 0.25
output_init_mult      = 0.25
