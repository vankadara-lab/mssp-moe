"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --micro_batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
"""

import os
import sys
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT
from monitoring import parse_monitor_groups
from router import MANAGER

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = -1 # steps between val evals; <= 0 (the default) disables periodic eval -> only the single end-of-run eval runs; set > 0 to eval every N steps
log_interval = 1
# Validation-set size is specified directly in TOKENS, so it is independent of
# gradient_accumulation_steps (see estimate_loss). The eval loop consumes whole
# batches of (micro_batch_size * sequence_length) tokens, so eval_tokens should be
# a multiple of that (otherwise n_iters floors and the actual coverage is slightly
# below eval_tokens; the startup log reports it).
# 200*1024*1024 = 209,715,200 (204,800 seqs ≈ 200M, ~89% of the dolma3 val set) is
# a clean multiple of (b * sequence_length) for every power-of-2 batch b up to 2048.
eval_tokens = 200 * 1024 * 1024
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume'
seed = 1337

# wandb logging
wandb_log = True
wandb_entity = None # your wandb entity (None = your default entity)
wandb_project = 'moe-scaling'
wandb_run_name = 'nanomoe'

# data
dataset = 'dolma3_mix-150B-1025'
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
micro_batch_size = 12 # micro-batch size: sequences per forward pass (renamed from batch_size)
sequence_length = 1024
data_seed = 42 # seed for data shuffling (separate from model init seed)

# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
attn_bias = False # separate bias toggle for attention c_attn and c_proj
weight_tying = False # tie wte and lm_head weights
use_final_ln = True # apply RMSNorm to residual stream before the LM head

# moe
# -- core
n_exp = 1 # if n_exp = 1 we just use regular MLP layers
top_k = 2
routing_fn = "sigmoid"  # "softmax" or "sigmoid" for expert weight computation
moe_implementation = "nanomoe"  # "nanomoe" (batched BMM) or "monitor" (per-expert modules)
mlp_ratio = 4  # dense MLP hidden dim = mlp_ratio * n_embd
moe_ratio = 4  # expert MLP hidden dim = moe_ratio * n_embd
# -- layer structure
stride = 2      # ratio of moe to dense layers (e.g. stride=2 means alternating dense and moe layers, stride=1 means full moe)
n_dense_layers_before_moe = 0
# -- auxiliary loss
use_aux_loss = False
aux_loss_weight = 0.01   # 0.01 as in https://arxiv.org/pdf/2101.03961
aux_loss_n_exp_power = 1.0  # aux loss is scaled by n_exp**power; 1 = standard (x n_exp), -1 = divide by n_exp, 0 = raw sum
aux_loss_type = "switch"  # "switch" or "deepseek" (DeepSeek-V3 normalized scores, ignores aux_loss_n_exp_power)
# -- router z-loss
use_router_z_loss = False
router_z_loss_weight = 0.001 # mentioned as default choice here: https://cameronrwolfe.substack.com/p/nano-moe
# -- noisy top-k
use_noisy_top_k = False
# -- token dropping
drop_tokens = False  # enforce expert capacity limit; False = no token dropping
train_capacity = 1.25
eval_capacity = 2.0
min_capacity = 4
# -- special init/routing
fixed_router = False  # freeze router weights (uniform routing)
use_expert_bias = False  # QB per-expert routing bias, updated by a controller after each step
router_monitor = "all"  # router diagnostics to compute/log: "all", "none", or a comma-separated
                        # subset of logits,active_weights,aggregation,per_expert,per_rank,expert_bias,load
tied_expert_init = False  # initialize all experts identically (copy expert 0)
# -- memory
gradient_checkpointing = False  # trade compute for memory by recomputing block activations

# scaling
# -- core
scaling = "standard"  # scaling config (see scaling.py)
moe_scaling_alpha = 0.0  # scale routing weights by (base_top_k / top_k)^alpha (0 = no-op)
base_top_k = 1  # reference top_k for moe_scaling_alpha
depth_scaling = False  # multiply each residual branch output by base_depth/n_layer
base_depth = 8         # reference depth for depth_scaling (LR transfers from this depth)
# -- forward-pass multipliers
input_forward_mult = 1.0
attn_forward_mult = 1.0
dense_hidden_forward_mult = 1.0
expert_hidden_forward_mult = 1.0
output_forward_mult = 1.0
# -- router scaling
router_forward_mult = 1.0         # forward-pass multiplier on router probs
# -- learning rate multipliers
attn_qkv_lr_mult = 1.0
attn_proj_lr_mult = 1.0
mlp_up_lr_mult = 1.0
mlp_down_lr_mult = 1.0
expert_up_lr_mult = 1.0
expert_down_lr_mult = 1.0
router_lr_mult = 1.0
input_lr_mult = 1.0
output_lr_mult = 1.0
# -- init multipliers (on init std)
attn_qkv_init_mult = 1.0
attn_proj_init_mult = 1.0
mlp_up_init_mult = 1.0
mlp_down_init_mult = 1.0
expert_up_init_mult = 1.0
expert_down_init_mult = 1.0
router_init_mult = 1.0
input_init_mult = 1.0
output_init_mult = 1.0

# optimizer
optimizer_type = "adamw"  # "adamw", "sgd", or "muon" (Muon for hidden/expert/router matrices, AdamW for the rest)
muon_lr = None  # base LR of the Muon matrices (each scaled by sqrt(fan_out/fan_in)); None = learning_rate
# Muon defaults follow NVIDIA Emerging-Optimizers' Muon
muon_momentum = 0.9  # EMA momentum
muon_nesterov = False
muon_ns_steps = 8  # Newton-Schulz iterations
muon_ns_coefficients = "polar_express"  # "polar_express" or "simple" (Keller Jordan's reference)
learning_rate = 6e-4 # max learning rate
max_steps = 600000 # total number of training steps (used for LR schedule)
weight_decay = 1e-1
weight_decay_mode = "coupled"  # "coupled": decay weight_decay * lr_t; "independent": weight_decay * lr_t / lr_max (see GPT.configure_optimizers)
beta1 = 0.9
beta2 = 0.95
eps = 1e-8
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0

# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_steps = 2000 # how many steps to warm up for
min_lr = None # minimum learning rate, defaults to learning_rate/10 per Chinchilla

# torch module monitor settings (for coordinate checking and activation/gradient monitoring)
monitor = False
monitor_modules_regex = '|'.join([
    r'transformer\.wte',
    r'transformer\.h\.[0-5]\.ln_1',
    r'transformer\.h\.[23]\.attn',
    r'transformer\.h\.[23]\.ln_2',
    r'transformer\.h\.[2]\.mlp',
    r'transformer\.h\.3\.expert_module\.router\.w_g',
    r'transformer\.h\.3\.expert_module\.w_g',
    r'.*transformer\.h\.[0-7]\.expert_module\.experts\.expert[01](?!\d)',
    r'.*transformer\.h\.3\.expert_module\.experts\.expert\d(?!\d)',
    r'transformer\.ln_f',
    r'lm_head',
])
reference_model = False
hagg_decomposition = False  # 4-way decomp of the aggregated MoE output h^agg at every eval; requires monitor=True and reference_model=True
expert_specialization = False  # expert diversity at every eval (weights and outputs); needs neither monitor nor reference_model
spec_max_chunks = 8  # micro-batch chunks of the fixed batch used for the expert diversity output metric

# system
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else ('float32' if not torch.cuda.is_available() else 'float16')
compile = False # use PyTorch 2.0 to compile the model to be faster
num_threads = 0 # number of CPU threads (0 = use PyTorch default)
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str, type(None)))]
exec(open('configurator.py').read()) # overrides from command line or config file

if min_lr is None:
    min_lr = 0.1 * learning_rate
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# derive wandb_run_name from config file if not explicitly set
if wandb_run_name == 'nanomoe':
    for arg in sys.argv[1:]:
        if not arg.startswith('--'):
            config_basename = os.path.splitext(os.path.basename(arg))[0]
            wandb_run_name = config_basename + ' ' + time.strftime('%Y-%m-%d %H:%M:%S')
            break
if num_threads > 0:
    torch.set_num_threads(num_threads)
print(config)
# -----------------------------------------------------------------------------

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    init_process_group(backend='nccl' )
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_step = gradient_accumulation_steps * ddp_world_size * micro_batch_size * sequence_length
print(f"tokens per step will be: {tokens_per_step:,}")
_eval_iters = max(1, eval_tokens // (micro_batch_size * sequence_length))
print(f"eval set: {_eval_iters * micro_batch_size * sequence_length:,} tokens/split per eval "
      f"({_eval_iters:,} forward passes at micro_batch_size={micro_batch_size})")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast

# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', dataset)

class DataLoader:
    """Epoch-based sequential sampler: non-overlapping chunks, reshuffled each epoch."""
    def __init__(self, data_path, batch_size, sequence_length, rank=0, world_size=1, seed=42):
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        # non-overlapping chunks: chunk i -> tokens [i*seq_len : (i+1)*seq_len]
        self.n_chunks = len(self.data) // sequence_length
        self.epoch = 0
        self.cursor = 0  # global position in permutation (shared across all ranks)
        self._shuffle()

    def _shuffle(self):
        rng = np.random.Generator(np.random.PCG64(seed=self.seed + self.epoch))
        self.perm = rng.permutation(self.n_chunks)

    def next_batch(self):
        B, W = self.batch_size, self.world_size
        start = self.cursor + self.rank * B
        if start + B > len(self.perm):
            self.epoch += 1
            self.cursor = 0
            self._shuffle()
            start = self.cursor + self.rank * B
        chunk_ids = self.perm[start : start + B]
        self.cursor += B * W  # advance by total consumed across all ranks
        ix = chunk_ids * self.sequence_length
        x = np.stack([self.data[i : i + self.sequence_length] for i in ix])
        y = np.stack([self.data[i + 1 : i + 1 + self.sequence_length] for i in ix])
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))

    def reset(self):
        """Reset to start of current epoch (used for eval)."""
        self.cursor = 0

    def advance_to_step(self, step, gradient_accumulation_steps):
        """Fast-forward to the right position after resuming from checkpoint."""
        chunks_per_step = gradient_accumulation_steps * self.batch_size * self.world_size
        total = step * chunks_per_step
        self.epoch = total // self.n_chunks
        self.cursor = total % self.n_chunks
        self._shuffle()

def to_device(x, y):
    if device_type == 'cuda':
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)

train_loader = DataLoader(os.path.join(data_dir, 'train.bin'), micro_batch_size, sequence_length,
                          rank=ddp_rank if ddp else 0, world_size=ddp_world_size, seed=data_seed)
# Note: eval loaders are created inside estimate_loss() (they use micro_batch_size
# and read a fixed token budget, independent of the training micro_batch_size).

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
step = 0
best_val_loss = 1e9

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, sequence_length=sequence_length,
                  bias=bias, attn_bias=attn_bias, weight_tying=weight_tying, use_final_ln=use_final_ln, vocab_size=None, n_exp=n_exp, top_k=top_k,
                  use_aux_loss=use_aux_loss, use_router_z_loss=use_router_z_loss,
                  use_noisy_top_k=use_noisy_top_k, aux_loss_weight=aux_loss_weight,
                  aux_loss_n_exp_power=aux_loss_n_exp_power, aux_loss_type=aux_loss_type,
                  router_z_loss_weight=router_z_loss_weight, drop_tokens=drop_tokens,
                  train_capacity=train_capacity,
                  eval_capacity=eval_capacity, min_capacity=min_capacity, stride=stride,
                  n_dense_layers_before_moe=n_dense_layers_before_moe,
                  scaling=scaling,
                  routing_fn=routing_fn,
                  moe_scaling_alpha=moe_scaling_alpha,
                  base_top_k=base_top_k,
                  moe_implementation=moe_implementation,
                  fixed_router=fixed_router,
                  use_expert_bias=use_expert_bias,
                  router_monitor=router_monitor,
                  mlp_ratio=mlp_ratio,
                  moe_ratio=moe_ratio,
                  gradient_checkpointing=gradient_checkpointing,
                  input_forward_mult=input_forward_mult,
                  attn_forward_mult=attn_forward_mult,
                  dense_hidden_forward_mult=dense_hidden_forward_mult,
                  expert_hidden_forward_mult=expert_hidden_forward_mult,
                  output_forward_mult=output_forward_mult,
                  router_forward_mult=router_forward_mult,
                  attn_qkv_lr_mult=attn_qkv_lr_mult,
                  attn_proj_lr_mult=attn_proj_lr_mult,
                  mlp_up_lr_mult=mlp_up_lr_mult,
                  mlp_down_lr_mult=mlp_down_lr_mult,
                  expert_up_lr_mult=expert_up_lr_mult,
                  expert_down_lr_mult=expert_down_lr_mult,
                  router_lr_mult=router_lr_mult,
                  input_lr_mult=input_lr_mult,
                  output_lr_mult=output_lr_mult,
                  attn_qkv_init_mult=attn_qkv_init_mult,
                  attn_proj_init_mult=attn_proj_init_mult,
                  mlp_up_init_mult=mlp_up_init_mult,
                  mlp_down_init_mult=mlp_down_init_mult,
                  expert_up_init_mult=expert_up_init_mult,
                  expert_down_init_mult=expert_down_init_mult,
                  router_init_mult=router_init_mult,
                  input_init_mult=input_init_mult,
                  output_init_mult=output_init_mult,
                  tied_expert_init=tied_expert_init,
                  depth_scaling=depth_scaling,
                  base_depth=base_depth) # start with model_args from command line
print('\n\n')
print(model_args)
print('\n\n')
if init_from == 'scratch':
    # init a new model from scratch
    print("Initializing a new model from scratch")
    # determine the vocab size we'll use for from-scratch training
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # resume training from a checkpoint.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'sequence_length', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    step = checkpoint['step']
    best_val_loss = checkpoint['best_val_loss']
    train_loader.advance_to_step(step, gradient_accumulation_steps)
model.to(device)
_monitor_groups = parse_monitor_groups(router_monitor)  # validated at startup
n_moe_layers = sum(1 for i in range(n_layer) if i >= n_dense_layers_before_moe and (i % stride) == (stride - 1)) if n_exp > 1 else 0

training_monitor = None
_reference_model = None
coordinate_check = None
if monitor:
    from torch_module_monitor import ModuleMonitor, RefinedCoordinateCheck
    import logging
    logging.basicConfig(level=logging.INFO)

    if reference_model:
        print("Initializing reference model")
        _reference_model = GPT(gptconf)
        _reference_model.to(device)
        _reference_model.load_state_dict(model.state_dict())

    training_monitor = ModuleMonitor(
        monitor_step_fn=lambda step: step <= 20 or step % 20 == 0, # monitor first 20 steps, then every 20 steps after that
        included_modules_regex=monitor_modules_regex,
    )
    training_monitor.add_activation_metric("L2norm", lambda activations: torch.linalg.vector_norm(activations, ord=2, dim=-1))
    training_monitor.add_parameter_metric("L2norm", lambda parameters: torch.linalg.vector_norm(parameters.flatten(), ord=2))
    training_monitor.add_gradient_metric("L2norm", lambda gradients: torch.linalg.vector_norm(gradients.flatten(), ord=2))
    training_monitor.set_module(model)

    if reference_model:
        training_monitor.add_activation_difference_metric("L2norm", lambda activations, reference_activations: torch.linalg.vector_norm((activations - reference_activations), ord=2, dim=-1))
        training_monitor.add_parameter_difference_metric("L2norm", lambda parameters, reference_parameters: torch.linalg.vector_norm((parameters - reference_parameters).flatten(), ord=2))
        training_monitor.set_reference_module(_reference_model)
        coordinate_check = RefinedCoordinateCheck(training_monitor)

_hagg_batches = None
if hagg_decomposition:
    assert monitor and reference_model, "hagg_decomposition requires monitor=True and reference_model=True"
    from expert_decomposition import compute_hagg_decomposition
if expert_specialization:
    from expert_specialization import compute_expert_specialization
# the fixed held-out batch is shared by the h^agg decomposition and the expert diversity metric
if hagg_decomposition or expert_specialization:
    _hagg_loader = DataLoader(os.path.join(data_dir, 'val.bin'), micro_batch_size, sequence_length,
                              rank=0, world_size=1, seed=data_seed + 2)
    # Fixed eval batch of (gradient_accumulation_steps * micro_batch_size) sequences,
    # loaded as gradient_accumulation_steps micro-batch chunks. Decomp value reflects
    # the same token budget regardless of micro_batch_size, so per-step noise no longer
    # scales with mbs (smaller mbs just means more chunks per eval, not fewer tokens).
    _hagg_batches = [to_device(*_hagg_loader.next_batch())
                     for _ in range(gradient_accumulation_steps)]
    _hagg_total_tokens = gradient_accumulation_steps * micro_batch_size * sequence_length
    print(f"pre-loaded fixed coord-check batch "
          f"({gradient_accumulation_steps} x {micro_batch_size} x {sequence_length} "
          f"= {_hagg_total_tokens:,} tokens, seed={data_seed + 2})")

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type, eps=eps, optimizer_type=optimizer_type,
                                       muon_lr=muon_lr, muon_momentum=muon_momentum,
                                       muon_nesterov=muon_nesterov, muon_ns_steps=muon_ns_steps,
                                       muon_ns_coefficients=muon_ns_coefficients,
                                       weight_decay_mode=weight_decay_mode)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model) # requires PyTorch 2.0

# wrap model into DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=True)

# Estimate val loss over a fixed TOKEN budget (eval_tokens), independent of the
# training micro_batch_size / gradient_accumulation_steps. The eval set is the
# first `eval_tokens // sequence_length` sequences of the (data_seed+1)-permuted
# val split, read contiguously (rank=0, world_size=1, since eval runs on the
# master process only). The train side is covered by the running per-step
# train/loss, so we don't pay a second full pass over train.bin here.
@torch.no_grad()
def estimate_loss():
    model.eval()
    n_iters = max(1, eval_tokens // (micro_batch_size * sequence_length))
    loader = DataLoader(os.path.join(data_dir, 'val.bin'), micro_batch_size, sequence_length,
                        rank=0, world_size=1, seed=data_seed + 1)
    losses = torch.zeros(n_iters)
    # eval runs on the master only, so bypass the DDP wrapper: its forward can
    # broadcast buffers, a collective the other ranks never join
    eval_model = model.module if ddp else model
    for k in range(n_iters):
        X, Y = to_device(*loader.next_batch())
        with ctx:
            _, ce_loss, _, _, _, _ = eval_model(X, Y)
        losses[k] = ce_loss.item()  # each micro-batch is micro_batch_size*seqlen tokens -> equal-weight mean
    model.train()
    return losses.mean()

# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_steps
    if it < warmup_steps:
        return learning_rate * (it + 1) / (warmup_steps + 1)
    # 2) if it > max_steps, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)

# logging
if wandb_log and master_process:
    import wandb
    wandb.init(entity=wandb_entity, project=wandb_project, name=wandb_run_name, config=config)

# training loop
X, Y = to_device(*train_loader.next_batch()) # fetch the very first batch
t0 = time.time()
raw_model = model.module if ddp else model # unwrap DDP container if needed

# log per-parameter initialization stats and learning rates to wandb
if master_process and wandb_log:
    init_log = {}
    # each tensor's lr_scale from its optimizer group (Muon tensors scale their update by shape_scale)
    lr_scale_of = {id(p): g.get('lr_scale', 1.0) * g.get('shape_scale', 1.0)
                   for g in optimizer.param_groups for p in g['params']}
    for name, p in raw_model.named_parameters():
        init_log[f"initialization/{name}_mean"] = p.mean().item()
        init_log[f"initialization/{name}_std"] = p.std().item()
        init_log[f"learning_rates/{name}"] = learning_rate * lr_scale_of.get(id(p), 1.0)
    wandb.log(init_log, step=0)

while True:

    # determine and set the learning rate for this step
    lr = get_lr(step) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_group.get('lr_scale', 1.0)

    # evaluate the loss on train/val sets and write checkpoints
    if eval_interval > 0 and step > 0 and step % eval_interval == 0 and master_process:
        val_loss = estimate_loss()
        print(f"step {step}: val loss {val_loss:.4f}")
        if wandb_log:
            wandb.log({
                "step": step,
                "val/loss": val_loss,
                "train/lr": lr,
            }, step=step)
        if hagg_decomposition and _hagg_batches is not None:
            # no_monitor: these diagnostic forwards run before begin_step() with the
            # module monitor's always-on activation hooks still registered; suppress
            # them so the extra passes are never recorded / misattributed to a step.
            with ctx, training_monitor.no_monitor():
                decomp = compute_hagg_decomposition(raw_model, _reference_model, _hagg_batches)
            decomp_log = {}
            for i, d in enumerate(decomp):
                for k, v in d.items():
                    decomp_log[f"decomp/layer_{i}/{k}"] = v
            if wandb_log and decomp_log:
                wandb.log(decomp_log, step=step)
        if expert_specialization and _hagg_batches is not None:
            # no_monitor guards against the module monitor's activation hooks; it is a
            # no-op when monitor is off (the metric needs neither monitor nor a reference).
            spec_cm = training_monitor.no_monitor() if monitor else nullcontext()
            with spec_cm:
                spec = compute_expert_specialization(
                    raw_model, _hagg_batches, max_chunks=spec_max_chunks)
            spec_log = {}
            for i, d in enumerate(spec):
                for k, v in d.items():
                    spec_log[f"specialization/layer_{i}/{k}"] = v
            if spec:  # mean over MoE layers, per metric
                for k in spec[0]:
                    spec_log[f"specialization/mean/{k}"] = sum(d[k] for d in spec) / len(spec)
            if wandb_log and spec_log:
                wandb.log(spec_log, step=step)
        if val_loss < best_val_loss or always_save_checkpoint:
            best_val_loss = val_loss
            if step > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'step': step,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if step == 0 and eval_only:
        break

    if monitor:
        training_monitor.begin_step(step)

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    if n_exp > 1:
        MANAGER.reset_expert_stats()
        MANAGER.reset_output_rms()
        MANAGER.reset_distribution_stats()
        MANAGER.reset_mean_stats()
        if use_expert_bias:
            MANAGER.reset_beta()
    # loss accumulators for logging (on device to avoid GPU sync per micro-batch)
    ce_loss_accum = torch.tensor(0.0, device=device)
    total_loss_accum = torch.tensor(0.0, device=device)
    aux_loss_accum = torch.tensor(0.0, device=device)
    z_loss_accum = torch.tensor(0.0, device=device)
    for micro_step in range(gradient_accumulation_steps):
        if monitor and reference_model:
            with torch.no_grad():
                with ctx:
                    _, _, _, _, _, _ = _reference_model(X, Y)
        if ddp:
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, ce_loss, total_loss, aux_loss, z_loss, diags = model(X, Y)
            total_loss = total_loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        if n_exp > 1:
            MANAGER.append_micro_batch(diags)
        # accumulate losses for logging (detach to avoid graph retention, stay on device)
        ce_loss_accum += ce_loss.detach()
        total_loss_accum += total_loss.detach()
        if aux_loss is not None:
            aux_loss_accum += aux_loss.detach()
        if z_loss is not None:
            z_loss_accum += z_loss.detach()
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = to_device(*train_loader.next_batch())
        # backward pass, with gradient scaling if training in fp16
        if monitor and gradient_checkpointing:
            with training_monitor.no_monitor():
                scaler.scale(total_loss).backward()
        else:
            scaler.scale(total_loss).backward()
        if device_type == 'cpu':
            print(f"  micro_step {micro_step+1}/{gradient_accumulation_steps}, loss {total_loss.item() * gradient_accumulation_steps:.4f}")
        if monitor and reference_model:
            with ctx:
                coordinate_check.refined_coordinate_check()
        if monitor:
            training_monitor.after_micro_batch()
    if monitor:
        training_monitor.monitor_gradients(before_clip=True)
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    if monitor:
        training_monitor.monitor_parameters()
        training_monitor.monitor_gradients()
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # QB expert-bias update: once per optimizer step, on ALL ranks (aggregate_beta runs
    # the DDP collective and returns the identical mean on every rank, so the in-place
    # bias update keeps buffers in sync).
    if n_exp > 1 and use_expert_bias:
        beta_mean = MANAGER.aggregate_beta(ddp_world_size)  # [n_moe_layers, n_exp] or None
        if beta_mean is not None:
            for router, bm in zip(raw_model.moe_routers(), beta_mean):
                router.update_expert_bias(bm)

    if monitor:
        training_monitor.end_step()

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if master_process:
        # get loss as float, averaged over all micro-batches. note: this is a CPU-GPU sync point
        lossf = (ce_loss_accum / gradient_accumulation_steps).item()
        total_lossf = total_loss_accum.item()  # already averaged (sum of loss_i/N)
        # memory statistics
        if device_type == 'cuda':
            mem_allocated = torch.cuda.memory_allocated(device)
            max_mem_allocated = torch.cuda.max_memory_allocated(device)
            mem_reserved = torch.cuda.memory_reserved(device)
            max_mem_reserved = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            mem_allocated = max_mem_allocated = mem_reserved = max_mem_reserved = 0
        loss_str = f"step {step}: loss {lossf:.4f}"
        if use_aux_loss or use_router_z_loss:
            loss_str += f", total_loss {total_lossf:.4f}"
        print(f"{loss_str}, time {dt*1000:.2f}ms, mem {mem_allocated/1e9:.2f}GB (peak {max_mem_allocated/1e9:.2f}GB)")
        if wandb_log:
            log_dict = {
                "step": step,
                "train/loss": lossf,
                "train/lr": lr,
                "train/tokens": (step + 1) * tokens_per_step,
                "train/tokens_per_sec": tokens_per_step / dt,
                "data/epoch": train_loader.epoch,
                "time_ms": dt*1000,
                "gpu_memory/allocated_GB": mem_allocated / 1e9,
                "gpu_memory/max_allocated_GB": max_mem_allocated / 1e9,
                "gpu_memory/reserved_GB": mem_reserved / 1e9,
                "gpu_memory/max_reserved_GB": max_mem_reserved / 1e9,
            }
            if grad_clip != 0.0:
                log_dict["train/grad_norm"] = grad_norm.item()
            if use_aux_loss or use_router_z_loss:
                log_dict["train/total_loss"] = total_lossf
            if use_aux_loss:
                log_dict["train/aux_loss"] = (aux_loss_accum / gradient_accumulation_steps).item()
            if use_router_z_loss:
                log_dict["train/z_loss"] = (z_loss_accum / gradient_accumulation_steps).item()
            if n_exp > 1:
                # each block is a no-op when its group is disabled: the aggregators
                # return [] for statistics that were never computed
                token_stats, weight_stats = MANAGER.aggregate_expert_stats(n_moe_layers)
                for layer_idx in range(len(token_stats)):
                    for exp_idx in range(len(token_stats[layer_idx])):
                        log_dict[f"router_per_expert/load/layer{layer_idx}/expert{exp_idx}"] = token_stats[layer_idx][exp_idx].item()
                        log_dict[f"router_per_expert/mean_active_weight/layer{layer_idx}/expert{exp_idx}"] = weight_stats[layer_idx][exp_idx].item()
                    if drop_tokens and 'load' in _monitor_groups:  # only when capacity-limiting is on
                        log_dict[f"router_load/dropped_fraction/layer{layer_idx}"] = 1.0 - token_stats[layer_idx].sum().item() / top_k
                # MoE output RMS (per-element; batch/width invariant)
                rms_stats = MANAGER.aggregate_output_rms(n_moe_layers)
                for layer_idx, rms in enumerate(rms_stats):
                    log_dict[f"router_aggregation/rms/layer{layer_idx}"] = rms.item()
                # router logits (all token x expert pairs) and active routing weights
                # (selected pairs only), same five-number distribution summary each
                for prefix, wandb_ns in (('logit', 'router_logits'),
                                         ('aweight', 'router_active_weights')):
                    for layer_idx, st in enumerate(MANAGER.aggregate_distribution_stats(prefix, n_moe_layers)):
                        for stat_key in ('mean', 'min', 'max', 'std', 'kurtosis'):
                            log_dict[f"{wandb_ns}/{stat_key}/layer{layer_idx}"] = st[stat_key]
                # per-expert series (layer x expert) all live under router_per_expert
                prefs = MANAGER.aggregate_mean_stat('router_pref', n_moe_layers)
                for layer_idx, ratio in enumerate(prefs):
                    for exp_idx in range(len(ratio)):
                        log_dict[f"router_per_expert/mean_logit_preference/layer{layer_idx}/expert{exp_idx}"] = ratio[exp_idx].item()
                # High-cardinality series (layer x rank) live under router_per_rank so
                # they do not swamp the scalar families in the wandb sidebar.
                # Both are means over tokens of the r-th ranked value, hence mean_*:
                # mean_weight is the raw gate (C divided out), mean_contribution is
                # ||w*E||, the real magnitude (includes C).
                for stat_name, wandb_key in (('weight_by_rank', 'router_per_rank/mean_weight'),
                                             ('contribution_by_rank', 'router_per_rank/mean_contribution')):
                    for layer_idx, rank_profile in enumerate(MANAGER.aggregate_mean_stat(stat_name, n_moe_layers)):
                        for rank_idx in range(len(rank_profile)):
                            log_dict[f"{wandb_key}/layer{layer_idx}/rank{rank_idx}"] = rank_profile[rank_idx].item()
                for stat_name, wandb_key in (('n_eff_weight', 'router_aggregation/n_eff_by_weight'),
                                             ('n_eff_contribution', 'router_aggregation/n_eff_by_contribution'),
                                             ('alignment_ratio', 'router_aggregation/alignment_ratio')):
                    for layer_idx, stat_val in enumerate(MANAGER.aggregate_mean_stat(stat_name, n_moe_layers)):
                        log_dict[f"{wandb_key}/layer{layer_idx}"] = stat_val.item()
                # expert-bias (QB) distribution per layer, all under the single
                # expert_bias namespace. Read straight off the router buffers: this is a
                # persistent buffer updated once per optimizer step, not a per-micro-batch
                # stat, so it needs no aggregation.
                if use_expert_bias and 'expert_bias' in _monitor_groups:
                    for layer_idx, router in enumerate(raw_model.moe_routers()):
                        b = router.expert_bias.detach().float().flatten()  # [n_exp]
                        log_dict[f"router_expert_bias/mean/layer{layer_idx}"] = b.mean().item()
                        log_dict[f"router_expert_bias/min/layer{layer_idx}"] = b.min().item()
                        log_dict[f"router_expert_bias/max/layer{layer_idx}"] = b.max().item()
                        # population std (unbiased=False): the n_exp biases are the whole
                        # population, not a sample, and it matches router_logits/std.
                        # Also well-defined at n_exp == 1 (0 rather than NaN).
                        log_dict[f"router_expert_bias/std/layer{layer_idx}"] = b.std(unbiased=False).item()
            if monitor:
                log_dict.update(training_monitor.get_step_metrics())
            wandb.log(log_dict, step=step)
    step += 1

    # termination conditions
    if step > max_steps:
        break

# final evaluation
if master_process:
    val_loss = estimate_loss()
    print(f"final step {step}: val loss {val_loss:.4f}")
    if wandb_log:
        wandb.log({
            "step": step,
            "val/loss": val_loss,
        }, step=step)

if ddp:
    destroy_process_group()
