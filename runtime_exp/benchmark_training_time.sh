#!/usr/bin/env bash
# Single-GPU CIFAR-100 ResNet training-time benchmark (Table 3 & Appendix E).
#
# Runs each model for NUM_EPOCHS (default 4) on one CUDA GPU in pure FP32
# (NVIDIA_TF32_OVERRIDE=0), discarding epoch 1 (warm-up / torch.compile) and
# taking the median of epochs 2..NUM_EPOCHS.
#
# Usage:
#   bash runtime_exp/benchmark_training_time.sh [NUM_EPOCHS] [OUT_DIR]
#   RUNS="euclidean_eager fgglnn_eager fgglnn_compiled" bash runtime_exp/benchmark_training_time.sh 4
set -uo pipefail

NUM_EPOCHS="${1:-4}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$(mkdir -p "${2:-$REPO/outputs/training_benchmark_$(date +%Y%m%d_%H%M%S)}" && cd "${2:-$REPO/outputs/training_benchmark_$(date +%Y%m%d_%H%M%S)}" && pwd)"
DATA_DIR="$REPO/cifar_exp/data/cifar"
PYTHON="${PYTHON:-python}"

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export TQDM_MININTERVAL=60
export NVIDIA_TF32_OVERRIDE=0

echo "===== epochs/run=$NUM_EPOCHS | $(date) ====="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "OUT_DIR=$OUT_DIR"

run_one() {
    local name=$1; shift
    echo ""
    echo ">>> $name  ($(date +%T))"
    timeout 60m "$@" > "$OUT_DIR/$name.log" 2>&1
    local status=$?
    echo "    exit=$status"
    grep -E "\[timing\] epoch|Error|error:" "$OUT_DIR/$name.log" | tail -n 6 | sed 's/^/    /'
    printf '%-26s exit=%s\n' "$name" "$status" >> "$OUT_DIR/STATUS.txt"
}

ours() {
    local name=$1; shift
    run_one "$name" "$PYTHON" "$REPO/cifar_exp/main.py" \
        --dataset cifar100 --num_epochs "$NUM_EPOCHS" --num_workers 8 --seed 0 \
        --data_dir "$DATA_DIR" --checkpoint_dir "$OUT_DIR/ckpt_$name" \
        --no_wandb --runtime_json "$OUT_DIR/$name.json" "$@"
}

ilnn() {
    local name=$1; shift
    local out="$OUT_DIR/ilnn_outputs/$name"
    mkdir -p "$out"
    (cd "$REPO" && run_one "$name" "$PYTHON" baselines/ilnn/experiments/vision/train.py \
        -c "$REPO/baselines/ilnn/experiments/vision/config/ILNN-CIFAR100.txt" --device cuda:0 \
        --seed 1 --exp_name ILNN --num_epochs "$NUM_EPOCHS" --data_dir "$DATA_DIR" \
        --output_dir "$out" "$@")
    find "$out" -name runtime.json -exec cp {} "$OUT_DIR/$name.json" \; 2>/dev/null || true
}

poincare() {
    local name=$1; shift
    (cd "$REPO" && run_one "$name" "$PYTHON" runtime_exp/poincare_resnet_timing.py \
        --num_epochs "$NUM_EPOCHS" --data_dir "$DATA_DIR" --runtime_json "$OUT_DIR/$name.json" "$@")
}

FGG="--lorentz_method ours --norm_config centering_weightnorm --exp_name FGG-LNN"
HCNN="--lorentz_method theirs --norm_config normal_noweightnorm --exp_name HCNN"

RUNS="${RUNS:-loader_only euclidean_eager euclidean_compiled fgglnn_eager fgglnn_compiled
    hcnn_eager hcnn_compiled ilnn_eager poincare18_eager poincare18_compiled
    poincare_r20_eager poincare_r20w_eager euclidean_eager_end}"

for r in $RUNS; do
    case $r in
        loader_only)         poincare "$r" --loader_only --num_epochs 3 ;;
        euclidean_eager*)    ours "$r" --manifold euclidean --exp_name Euclidean ;;
        euclidean_compiled)  ours "$r" --manifold euclidean --exp_name Euclidean --compile ;;
        fgglnn_eager)        ours "$r" $FGG ;;
        fgglnn_compiled)     ours "$r" $FGG --compile ;;
        hcnn_eager)          ours "$r" $HCNN ;;
        hcnn_compiled)       ours "$r" $HCNN --compile ;;
        ilnn_eager)          ilnn "$r" ;;
        ilnn_compiled)       ilnn "$r" --compile ;;
        poincare18_eager)    poincare "$r" --model hyperbolic-resnet-18 ;;
        poincare18_compiled) poincare "$r" --model hyperbolic-resnet-18 --compile ;;
        poincare_r20_eager)  poincare "$r" --model hyperbolic-8-16-32-resnet-20 ;;
        poincare_r20w_eager) poincare "$r" --model hyperbolic-104-208-416-resnet-20 --micro_batches 1 ;;
        *)                   echo "Unknown run: $r" >&2 ;;
    esac
done

echo ""
echo "===== TRAINING BENCHMARK SUMMARY ====="
"$PYTHON" "$REPO/runtime_exp/summarize_training_benchmark.py" "$OUT_DIR" | tee "$OUT_DIR/summary.txt"
