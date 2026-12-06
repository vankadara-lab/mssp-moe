
# model
n_layer = 8
n_head = 64
n_embd = 4096

# dense
n_exp = 1

# total batch size ~0.5M
sequence_length = 1024
micro_batch_size = 1
gradient_accumulation_steps = 512

max_steps = 4768
warmup_steps = 1400

# scaling
scaling = "mup_dense"

# tuned multipliers
learning_rate = 7.74264e-3
attn_forward_mult     = 1.0
input_lr_mult         = 1
attn_qkv_lr_mult      = 1
attn_proj_lr_mult     = 1
mlp_up_lr_mult        = 4
mlp_down_lr_mult      = 1
output_lr_mult        = 1

# init mults (global = 1.0)
input_init_mult       = 1.0
attn_qkv_init_mult    = 1.0
attn_proj_init_mult   = 1.0
mlp_up_init_mult      = 1.0
mlp_down_init_mult    = 1.0
output_init_mult      = 1.0
