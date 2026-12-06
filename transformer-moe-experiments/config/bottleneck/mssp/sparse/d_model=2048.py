
# model
n_layer = 8
n_head = 32
n_embd = 2048
stride = 1  # full moe

# moe
moe_implementation = "nanomoe"
n_exp = 512
top_k = 256
use_aux_loss = False
use_expert_bias = True
moe_ratio = 1/128
routing_fn = "sigmoid"

# total batch size
sequence_length = 1024
micro_batch_size = 1
gradient_accumulation_steps = 512

max_steps = 4768
warmup_steps = 1400

# scaling
scaling = "mssp_bottleneck"
moe_scaling_alpha = 1.0

# tuned multipliers
learning_rate = 7.74264e-3  # tuned with QB load balancing
attn_forward_mult     = 1.0
input_lr_mult         = 64
attn_qkv_lr_mult      = 2
attn_proj_lr_mult     = 2
expert_up_lr_mult     = 2
expert_down_lr_mult   = 8192
router_lr_mult        = 4
output_lr_mult        = 4

# init mults (global = 0.5)
input_init_mult       = 0.5
attn_qkv_init_mult    = 0.5
attn_proj_init_mult   = 0.5
expert_up_init_mult   = 0.5
expert_down_init_mult = 0.5
router_init_mult      = 0.5
output_init_mult      = 0.5
