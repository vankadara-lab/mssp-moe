# Transformer MoE Experiments

Transformer MoE experiments. Code is based on [nanoMoE](https://github.com/wolfecameron/nanoMoE) and
[nanoGPT](https://github.com/karpathy/nanoGPT) (see this
[blog post](https://cameronrwolfe.substack.com/nano-moe) for nanoMoE).

## Quick start

Setup: see the [top-level README](../README.md).

```bash
python data/dolma3_mix-150B-1025/prepare.py
python train.py config/allscale/mssp/sparse/d_model=256.py
```

Multi-GPU: `torchrun --standalone --nproc_per_node=N train.py <config>`.
Overrides: `python train.py <config> --learning_rate=3e-4 --n_exp=8`.

## Scaling paths and configs

Configs are organized as `config/<path>/<parameterization>/<routing>/d_model=<N>.py`, with
`<parameterization>` either `mup` or `mssp` and `<routing>` either `sparse` (top-K, widths 256 to 2048)
or `soft` (every token to every expert, widths 256 to 2048).

| path | experts M | active K (sparse) | expert width | μP | MSSP |
|---|---|---|---|---|---|
| [`fixede`](config/fixede): few large experts | 8 (fixed) | 4 | N/2 | `mup_fixed_e` | `mssp_fixed_e` |
| [`bottleneck`](config/bottleneck): many fine-grained experts | N/4 | M/2 | 16 (fixed) | `mup_bottleneck` | `mssp_bottleneck` |
| [`allscale`](config/allscale): many large experts | N/32 | M/2 | N/2 | `mup_allscale` | `mup_allscale` + `tied_expert_init` |

All configs use 8 layers, `n_head = n_embd / 64`, sequence length 1024, 524 288 tokens per step and
4768 steps (2.5B tokens) with 1400 warmup steps. The learning rate and the per-role multipliers were tuned
at width 256 and transfer unchanged to larger widths. For 10B tokens, use `--max_steps=19073` and half the
config learning rate.

[`config/dense`](config/dense) holds the dense muP baseline (`mup_dense`, widths 256 to 4096).

**Standard scaling baseline.** Run the muP configs with `--scaling=standard` and every `*_lr_mult`,
`*_init_mult` and `attn_forward_mult` set to 1, and tune the learning rate separately at every width.

**Depth.** `--depth_scaling=True` multiplies every residual branch by `base_depth / n_layer` (CompleteP) and
scales the Adam ε of all tensors inside the blocks and the auxiliary and z losses by the same factor, so the
learning rate and multipliers tuned at `base_depth = 8` layers transfer to other depths.

## Load balancing

| method | flags |
|---|---|
| QB expert biases (default in the sparse configs) | `use_expert_bias=True` |
| Switch auxiliary loss | `use_expert_bias=False use_aux_loss=True` |
| DeepSeek-V3 auxiliary loss on normalized scores | `use_expert_bias=False use_aux_loss=True aux_loss_type=deepseek` |

## Optimizers

AdamW by default. `--optimizer_type=muon` trains all hidden, expert and router matrices with Muon
(learning rate `muon_lr` times √(fan-out / fan-in) per matrix) and the embedding, output layer and norms
with AdamW. With `--weight_decay_mode=independent` the weight decay follows only the shape of the learning
rate schedule, independent of the learning rate and the width.

## Coordinate checks

`--monitor=True --reference_model=True` runs the refined coordinate check of
`torch_module_monitor` (see `requirements.txt`). Adding `--hagg_decomposition=True`
decomposes the aggregated output of every MoE layer into its initialization, init-propagating,
effective-init and effective-propagating terms at every evaluation, logged to wandb as
`decomp/layer_<i>/{base,propagating,effective,cross}`.
`--expert_specialization=True` logs the diversity of the experts' weights and outputs at every evaluation
(`specialization/...`), for example to compare tied (MSSP) with independent (muP) expert initialization.

The extremely sparse path with fixed K uses the many-large-experts MSSP configs with `--top_k=4
--router_init_mult=0`. Its Muon coordinate check uses `--optimizer_type=muon`, learning rate
10^(-13/9) ≈ 0.036 for `learning_rate` and `muon_lr`, and `--weight_decay=1.29e-3
--weight_decay_mode=independent`.

## Files

| | |
|---|---|
| `train.py` | training loop: gradient accumulation, mixed precision, DDP, checkpointing, QB bias updates |
| `model.py` | `GPT` + `Block` + `CausalSelfAttention`, optimizer setup (AdamW, SGD, Muon) |
| `router.py` | top-K router: softmax or sigmoid gates, QB expert biases, auxiliary and z losses |
| `nano_moe.py` | sparse MoE layer, `MLPExperts` with 3D weight tensors + `torch.bmm` |
| `soft_moe.py` | soft MoE layer, every token to every expert, bypasses `Router` |
| `moe_to_monitor.py` | MoE layer with one module per expert, for coordinate-check hooks |
| `monitoring.py` | global statistics manager used by the MoE layers |
| `scaling.py` | scaling classes (initialization, learning rates, Adam ε per tensor role) and `classify_parameter` |
| `muon.py` | Muon with AdamW for the remaining parameters |
| `expert_decomposition.py` | decomposition of the aggregated MoE output |
| `expert_specialization.py` | expert diversity of weights and outputs |
| `configurator.py` | exec's a config file, then applies `--key=value` overrides |

### LLM experiment plots (WandB)

Scripts in `plotting/` reproduce the LLM-scale figures from the paper. They fetch data
directly from WandB and require a `wandb login`. Set your WandB entity via `WANDB_ENTITY` (or
pass `--entity` to `plot_lr_transfer_joint_4panel.py`).

```bash
export WANDB_ENTITY=your_entity

python plotting/plot_lr_transfer_joint_4panel.py
python plotting/wandb_rcc_plots.py --project <wandb_project> --config_type <bottleneck|allscale|fixedE>
```

Fetched data is cached under `results/wandb_cache/`.
