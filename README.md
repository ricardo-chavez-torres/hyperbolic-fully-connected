# Fast and Geometrically Grounded Lorentz Neural Networks (FGG-LNN)

Official PyTorch implementation of **Fast and Geometrically Grounded Lorentz Neural Networks** (TMLR 2026).

FGG-LNN formulates a Lorentz fully connected layer directly from signed geodesic distances to learned hyperbolic hyperplanes, resolving the logarithmic distance-scaling bottleneck of ambient Lorentz layers while matching or surpassing their speed via Lorentzian activations, Weight Normalization + centering-only Lorentz BatchNorm, and inference-time caching of the hyperplane normal matrix $\mathbf{V}$.

---

## Quickstart

### Installation

Requires **Python $\ge$ 3.11** and PyTorch with CUDA (tested with PyTorch 2.9 / CUDA 12.6).

```bash
# Using pip
pip install -e .

# Or using uv
uv venv && source .venv/bin/activate
uv pip install -e .
```

### Datasets

Download CIFAR-10 and CIFAR-100 and verify the bundled graph datasets (`disease_nc`, `disease_lp`, `airport`):

```bash
python download_data.py
```

### Using FGG-LNN Layers & Caching $\mathbf{V}$

All Lorentz tensors have shape `(..., D)` where `D = spatial_dim + 1` (coordinate `0` is the time component, coordinates `1..D-1` are spatial).

```python
import torch
from layers import (
    Lorentz,
    LorentzFullyConnectedOurs,
    lorentz_resnet18,
    cache_V,
    clear_V_cache,
    to_deploy,
    restore_from_deploy,
)

manifold = Lorentz(k_value=1.0)

# 1. Single FGG-LNN linear layer (64 spatial in -> 128 spatial out)
fc = LorentzFullyConnectedOurs(
    in_features=65,
    out_features=129,
    manifold=manifold,
    use_weight_norm=True,
    bias_scaling="div_norm",  # paper default: b / ||w||
)

# 2. FGG-LNN ResNet-18
model = lorentz_resnet18(
    num_classes=100,
    base_dim=64,
    manifold=manifold,
    normalisation_mode="centering_only",
    mlr_type="fc_mlr",
    use_weight_norm=True,
    fc_variant="ours",
).eval()

# 3. Inference-time V-caching (exact same outputs; cleared automatically on model.train())
x = torch.randn(8, 3, 32, 32)
cache_V(model)
with torch.inference_mode():
    logits = model(x)
clear_V_cache(model)

# 4. Zero-overhead deploy mode (Proposition 5.8): discards (U/v/g, a) and keeps only V
to_deploy(model)
with torch.inference_mode():
    logits_deployed = model(x)
restore_from_deploy(model)  # invertible recovery of trainable parameters
```

---

## Repository Structure

```text
layers/                Core FGG-LNN & baseline hyperbolic layers
  lorentz.py           Lorentz manifold operations (exp/log maps, parallel transport, direct concat)
  LLinear.py           LorentzFullyConnectedOurs (+ VCacheMixin / to_deploy), unsimplified ablation, MLR
  LConv.py             Lorentz 2D convolution (unfold + direct concat + Lorentz FC)
  LBatchNorm.py        Lorentz BatchNorm (full and centering-only)
  LResBlock.py         Lorentz residual block
  LResNet.py           Lorentz ResNet-18
  LProjection.py       Euclidean-to-Lorentz input projection
  chen.py, ilnn.py,    Single-layer baseline implementations (HCNN/Chen, ILNN, Bdeir, Poincaré)
  bdeir.py, poincare.py

cifar_exp/             CIFAR-10 / CIFAR-100 training & per-layer distance analysis
  main.py              ResNet-18 training script (FGG-LNN, HCNN, Euclidean)
  layer_distances.py   Per-layer hyperbolic distance to the origin (Figure 2b)

hgcn/                  Graph representation learning (Disease & Airport, Table 1 & Appendix D)
  train.py             Single HGCN run
  sweep.py             Validation hyperparameter grid sweep and 7-seed final runs
  summarize_sweep.py   Aggregates sweep results into Table 1 / LaTeX rows
  data/                Bundled disease_nc, disease_lp, and airport datasets

toy_exp/               Hyperplane distance-scaling toy experiment (Figure 2a)
  toy_exp.py

runtime_exp/           Single-GPU runtime and ablation benchmarks (Tables 3–4, Figures 3–4, Appendix E)
  benchmark_single_layer.py        Single-layer inference + Table 4 layer ablation (FP32, inference_mode)
  benchmark_training_time.sh       CIFAR-100 ResNet per-epoch training time (all models on one GPU)
  ablation_resnet_step.py          Table 4 ResNet-18 training-step simplification ablation
  poincare_resnet_timing.py        Poincaré ResNet timing driver
  summarize_training_benchmark.py  Prints Table 3 training-time summary

baselines/             Third-party baseline code (with original licenses & notices; see baselines/README.md)
  ilnn/                ILNN ResNet-18 (Shi et al., ICLR 2026)
  poincare_resnet/     Poincaré ResNet (van Spengler et al., ICCV 2023)
  poincare_resnet18.py Parameter-matched Poincaré ResNet-18
  train_poincare_resnet.py

tests/
  test_v_cache.py      Unit tests for V-caching, deploy mode, Proposition 5.8 invertibility, and ResNet-18
```

---

## Reproducing Paper Experiments

All CIFAR experiments use the same 45k / 5k held-out validation split (`--val_fraction 0.1`, split seed `42`), select the best epoch on validation accuracy, and evaluate that checkpoint once on the test set (`--evaluate_test`). Pass `--no_wandb` (or set `WANDB_MODE=disabled`) to run without Weights & Biases.

### Unit Tests

Verify `V`-caching equivalence, Proposition 5.8 invertibility, safety invariants, HGCN `HypLinearOurs`, end-to-end `LorentzResNet-18`, and `torch.compile(..., fullgraph=True)`:

```bash
python tests/test_v_cache.py
```

---

### Figure 2(a): Hyperplane Distance-Scaling Toy Experiment

Sweeps target hyperbolic distances $1 \dots 19$ (up to $10^4$ SGD steps, seeds `0 1 2`) at each layer's best learning rate (`ours`: `1e-3`, `chen`: `0.1`, `ilnn_original`: `1e-3`, `poincare`: `1e-2`):

```bash
python toy_exp/toy_exp.py --models ours          --lr 1e-3 --seeds 0 1 2 --out outputs/toy_fgglnn
python toy_exp/toy_exp.py --models chen          --lr 0.1  --seeds 0 1 2 --out outputs/toy_hcnn
python toy_exp/toy_exp.py --models ilnn_original --lr 1e-3 --seeds 0 1 2 --out outputs/toy_ilnn
python toy_exp/toy_exp.py --models poincare      --lr 1e-2 --seeds 0 1 2 --out outputs/toy_poincare
```

---

### Figure 2(b): Hyperbolic Distance Across ResNet-18 Layers

After training CIFAR-100 FGG-LNN and HCNN ResNet-18 checkpoints (see Table 2 below), measure the mean hyperbolic distance to the origin after every Lorentz convolution and Lorentz BatchNorm layer:

```bash
python cifar_exp/layer_distances.py \
  --out outputs/layer_distances_fgglnn.json \
  outputs/ckpt_fgglnn_s1/*.pt outputs/ckpt_fgglnn_s2/*.pt outputs/ckpt_fgglnn_s3/*.pt

python cifar_exp/layer_distances.py \
  --out outputs/layer_distances_hcnn.json \
  outputs/ckpt_hcnn_s1/*.pt outputs/ckpt_hcnn_s2/*.pt outputs/ckpt_hcnn_s3/*.pt
```

---

### Table 1: Graph Representation Learning (Disease & Airport)

All five linear layers (`standard` HGCN, `poincare`, `chen` HCNN, `ilnn`, and `ours` FGG-LNN) are tuned over the same hyperparameter grid on seeds `0–2` (validation selection), then evaluated over seeds `0–6`:

```bash
cd hgcn

# 1. Validation grid search (adjust --workers to your CPU core count)
python sweep.py --stage tune --out results_table1 --workers 16

# 2. Pick best validation config per (layer, task)
python summarize_sweep.py tune results_table1 --chosen results_table1/chosen.json

# 3. Evaluate chosen configs over 7 seeds (0-6) and print Table 1
python sweep.py --stage final --chosen results_table1/chosen.json --out results_table1 --workers 1
python summarize_sweep.py final results_table1
```

---

### Table 2 & Figure 3: Image Classification on CIFAR-10 and CIFAR-100

Run across seeds `1 2 3` for both `--dataset cifar10` and `--dataset cifar100` (200 epochs, batch 128, SGD lr `0.1`, weight decay `5e-4`, StepLR $\times 0.2$ at epochs 60/120/160):

```bash
# FGG-LNN ResNet-18 (default configuration)
for SEED in 1 2 3; do
  python cifar_exp/main.py \
    --dataset cifar100 --lorentz_method ours --norm_config centering_weightnorm \
    --seed $SEED --num_epochs 200 --num_workers 8 --compile --evaluate_test --no_wandb \
    --checkpoint_dir outputs/ckpt_fgglnn_s$SEED \
    --runtime_json outputs/fgglnn_cifar100_s$SEED.json
done

# HCNN ResNet-18 (Chen et al. linear layer + full Lorentz BatchNorm)
for SEED in 1 2 3; do
  python cifar_exp/main.py \
    --dataset cifar100 --lorentz_method theirs --norm_config normal_noweightnorm \
    --seed $SEED --num_epochs 200 --num_workers 8 --compile --evaluate_test --no_wandb \
    --checkpoint_dir outputs/ckpt_hcnn_s$SEED \
    --runtime_json outputs/hcnn_cifar100_s$SEED.json
done

# Euclidean ResNet-18
for SEED in 1 2 3; do
  python cifar_exp/main.py \
    --dataset cifar100 --manifold euclidean \
    --seed $SEED --num_epochs 200 --num_workers 8 --compile --evaluate_test --no_wandb \
    --checkpoint_dir outputs/ckpt_eucl_s$SEED \
    --runtime_json outputs/eucl_cifar100_s$SEED.json
done

# ILNN ResNet-18 (original baseline code, same 45k/5k validation split)
for SEED in 1 2 3; do
  mkdir -p "$PWD/outputs/ilnn_cifar100_s$SEED"
  python baselines/ilnn/experiments/vision/train.py \
    -c baselines/ilnn/experiments/vision/config/ILNN-CIFAR100.txt \
    --seed $SEED --data_dir "$PWD/cifar_exp/data/cifar" \
    --output_dir "$PWD/outputs/ilnn_cifar100_s$SEED"
done

# Parameter-matched Poincaré ResNet-18 (11.22M params, Riemannian Adam 3e-4 cosine, 200 epochs)
for SEED in 1 2 3; do
  python baselines/train_poincare_resnet.py \
    --dataset cifar100 --model hyperbolic-resnet-18 \
    --num_epochs 200 --opt adam --lr 3e-4 --scheduler cosine \
    --seed $SEED --out_dir outputs/poincare_r18_cifar100_s$SEED
done
```

For **CIFAR-10**, replace `cifar100` with `cifar10` (and `ILNN-CIFAR100.txt` with `ILNN-CIFAR10.txt`).

---

### Table 3, Table 4 & Figure 4: Single-GPU Runtime & Efficiency Ablations

All runtime benchmarks run in pure FP32 (`NVIDIA_TF32_OVERRIDE=0`) on a single CUDA GPU.

```bash
# 1. Single-layer inference (Table 3 left, Fig. 4a) + single-layer Table 4 ablation
NVIDIA_TF32_OVERRIDE=0 python runtime_exp/benchmark_single_layer.py \
  --dims 16 64 256 1024 4096 --batch 512 --repeats 5 \
  --modes eager compile \
  --out_dir outputs/single_layer_bench

# 2. ResNet-18 per-epoch CIFAR-100 training time (Table 3 right, Fig. 4b, Appendix E)
bash runtime_exp/benchmark_training_time.sh 4 outputs/training_bench

# 3. Table 4 ResNet-18 training-step simplification ablation (interleaved, eager & compiled)
NVIDIA_TF32_OVERRIDE=0 python runtime_exp/ablation_resnet_step.py --rounds 15 --block 20
NVIDIA_TF32_OVERRIDE=0 python runtime_exp/ablation_resnet_step.py --rounds 15 --block 20 --compile
```

---

### Appendix D (Table 5): Hyperplane Offset Parametrization Ablation

Compare $b_i / \|\mathbf{w}^{(i)}\|_\mathbf{o}$ (`div_norm`, default) against the unscaled offset $b_i$ (`none`):

```bash
# Image classification (sweep lr in {0.01, 0.03, 0.05, 0.1}, wd in {5e-4, 1e-3, 5e-3, 1e-2} on seed 0;
# then evaluate chosen config on seeds 1-3)
for BS in div_norm none; do
  python cifar_exp/main.py \
    --dataset cifar100 --lorentz_method ours --norm_config centering_weightnorm \
    --bias_scaling $BS --learning_rate 0.05 --weight_decay 1e-3 \
    --seed 1 --num_epochs 200 --num_workers 8 --compile --evaluate_test --no_wandb
done

# Graph tasks (Disease & Airport, same validation grid + 7-seed evaluation)
cd hgcn
python sweep.py --stage tune --variants ours ours_none --out results_bias --workers 16
python summarize_sweep.py tune results_bias --chosen results_bias/chosen.json
python sweep.py --stage final --variants ours ours_none --chosen results_bias/chosen.json --out results_bias --workers 1
python summarize_sweep.py final results_bias
```

---

### Appendix E (Table 6): Poincaré ResNet Architecture Variants

```bash
# Narrow upstream ResNet-20 (8-16-32, 0.07M params, 500 epochs, Adam 1e-3)
python baselines/train_poincare_resnet.py \
  --dataset cifar100 --model hyperbolic-8-16-32-resnet-20 \
  --num_epochs 500 --opt adam --lr 1e-3 --scheduler none \
  --seed 1 --out_dir outputs/poincare_r20_cifar100_s1

# Width-matched ResNet-20 (104-208-416, 11.45M params, 200 epochs, Adam 3e-4 cosine)
# Note: requires ~37 GiB VRAM at batch 128; add --checkpoint_blocks on 24 GiB GPUs.
python baselines/train_poincare_resnet.py \
  --dataset cifar100 --model hyperbolic-104-208-416-resnet-20 \
  --num_epochs 200 --opt adam --lr 3e-4 --scheduler cosine \
  --seed 1 --out_dir outputs/poincare_r20w_cifar100_s1
```
