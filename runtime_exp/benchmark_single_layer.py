"""Clean single-GPU Table 3 (+ Table 4) single-layer inference benchmark.

Fixes all three confounds in my_runtimes.py:
  1. EuclideanLinear uses nn.Linear (fused cuBLAS addmm) + F.relu, matching ChenLinear.
  2. FGG-LNN and FGG-LNN (cached) use (d + 1, d + 1) spatial width and call
     cache_V() before timing.
  3. Runs under model.eval() + torch.inference_mode(), with explicit TF32=False (pure fp32)
     across all models, interleaved round-robin over REPEATS repeats to cancel any thermal drift.

Writes single_layer_inference.csv and summary_inference.txt in --out_dir.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from layers import (
    ChenLinear,
    Lorentz,
    LorentzFullyConnectedOurs,
    LorentzFullyConnectedUnsimplified,
    Poincare,
    PoincareActivation,
    Poincare_linear,
)

ILNN_ROOT = CODE_ROOT / "baselines" / "ilnn"


class EuclideanLinearFused(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.linear(x))


def build_original_ilnn(in_features: int, out_features: int) -> nn.Module:
    if str(ILNN_ROOT) not in sys.path:
        sys.path.append(str(ILNN_ROOT))
    import share
    from lib.lorentz.layers.LFC import PointToHyperplaneLorentzFC
    from lib.lorentz.manifold import CustomLorentz

    share.share_b = 1
    return PointToHyperplaneLorentzFC(CustomLorentz(k=1.0), in_features, out_features)


@torch.inference_mode()
def time_forward_ms(model: nn.Module, x: torch.Tensor,
                    warmup: int = 15, runs: int = 50,
                    cudagraph_step: bool = False) -> tuple[float, float]:
    mark = torch.compiler.cudagraph_mark_step_begin if cudagraph_step else None
    for _ in range(warmup):
        if mark is not None:
            mark()
        _ = model(x)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(runs):
        if mark is not None:
            mark()
        start_ev.record()
        _ = model(x)
        end_ev.record()
        torch.cuda.synchronize()
        times.append(start_ev.elapsed_time(end_ev))
    arr = np.array(times, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    filt = arr[(arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)]
    if len(filt) == 0:
        filt = arr
    return float(np.median(filt)), float(q3 - q1)


def build_models(d: int, device: torch.device):
    lorentz = Lorentz().to(device)
    poincare = Poincare().to(device)

    fgg = LorentzFullyConnectedOurs(d + 1, d + 1, manifold=lorentz, activation=F.relu, reset_params="kaiming").to(device).eval()
    fgg_cached = LorentzFullyConnectedOurs(d + 1, d + 1, manifold=lorentz, activation=F.relu, reset_params="kaiming").to(device).eval()
    fgg_cached.load_state_dict(fgg.state_dict())
    fgg_cached.cache_V()

    fgg_unsimpl = LorentzFullyConnectedUnsimplified(d + 1, d + 1, manifold=lorentz, activation=F.relu).to(device).eval()
    fgg_unsimpl.load_state_dict(fgg.state_dict())

    fgg_explicit = LorentzFullyConnectedUnsimplified(d + 1, d + 1, manifold=lorentz, activation=F.relu, explicit_activation=True).to(device).eval()
    fgg_explicit.load_state_dict(fgg.state_dict())

    chen = ChenLinear(manifold=lorentz, in_features=d + 1, out_features=d + 1, bias=True, normalize=True, learn_scale=True).to(device).eval()
    ilnn = build_original_ilnn(d + 1, d + 1).to(device).eval()
    poinc = nn.Sequential(
        Poincare_linear(d, d, manifold=poincare),
        PoincareActivation(activation=nn.ReLU(), manifold=poincare),
    ).to(device).eval()
    eucl = EuclideanLinearFused(d, d).to(device).eval()

    return lorentz, poincare, [
        ("Euclidean", eucl, "eucl"),
        ("FGG-LNN", fgg, "lorentz"),
        ("FGG-LNN (cached)", fgg_cached, "lorentz"),
        ("FGG-LNN (unsimpl.)", fgg_unsimpl, "lorentz"),
        ("FGG-LNN (explicit)", fgg_explicit, "lorentz"),
        ("HCNN (Chen)", chen, "lorentz"),
        ("ILNN (original)", ilnn, "lorentz"),
        ("Poincare", poinc, "poincare"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=["eager", "compile", "reduce-overhead"],
                    choices=["eager", "compile", "reduce-overhead"])
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    # Pure fp32 across all models so GEMMs and hyperbolic ops use identical precision
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "gpu_name": torch.cuda.get_device_name(device),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "inference_mode": True,
        "batch": args.batch,
        "dims": args.dims,
        "repeats": args.repeats,
        "modes": args.modes,
    }
    (out_dir / "meta_inference.json").write_text(json.dumps(meta, indent=2))
    print("META:", json.dumps(meta), flush=True)

    rows = []
    for mode in args.modes:
        compiled = mode != "eager"
        cudagraph_step = mode == "reduce-overhead"
        for d in args.dims:
            torch.manual_seed(0)
            lorentz, poincare, models = build_models(d, device)
            base = torch.randn(args.batch, d, device=device)
            inputs = {
                "eucl": base.clone(),
                "lorentz": lorentz.expmap0(base.clone()),
                "poincare": poincare.expmap0(base.clone()),
            }
            if compiled:
                comp_models = []
                compile_kwargs = {"fullgraph": True}
                if mode == "reduce-overhead":
                    compile_kwargs["mode"] = "reduce-overhead"
                for name, mod, in_kind in models:
                    if name in ("ILNN (original)", "Poincare"):
                        continue
                    try:
                        cmod = torch.compile(mod, **compile_kwargs)
                        # Trigger compilation once now so fullgraph=True catches any graph break immediately
                        with torch.inference_mode():
                            if cudagraph_step:
                                torch.compiler.cudagraph_mark_step_begin()
                            _ = cmod(inputs[in_kind])
                        comp_models.append((name, cmod, in_kind))
                    except Exception as e:
                        print(f"  WARN: fullgraph=True failed for {name} mode={mode} d={d} ({e}); falling back to fullgraph=False", flush=True)
                        fb_kwargs = {k: v for k, v in compile_kwargs.items() if k != "fullgraph"}
                        cmod = torch.compile(mod, **fb_kwargs)
                        comp_models.append((name, cmod, in_kind))
                active_models = comp_models
            else:
                active_models = models

            for rep in range(args.repeats):
                order = active_models if rep % 2 == 0 else list(reversed(active_models))
                for name, mod, in_kind in order:
                    med_ms, iqr_ms = time_forward_ms(mod, inputs[in_kind], cudagraph_step=cudagraph_step)
                    rows.append({
                        "Model": name,
                        "Mode": mode,
                        "Compiled": compiled,
                        "d": d,
                        "Batch": args.batch,
                        "Repeat": rep,
                        "Fwd Median (ms)": med_ms,
                        "Fwd IQR (ms)": iqr_ms,
                    })
                    print(f"  {mode:15s} d={d:<4d} rep={rep}  {name:<20s} {med_ms:8.4f} ms (IQR {iqr_ms:.4f})", flush=True)

            del models, active_models, inputs, base
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()

    csv_path = out_dir / "single_layer_inference.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Model", "Mode", "Compiled", "d", "Batch", "Repeat", "Fwd Median (ms)", "Fwd IQR (ms)"])
        w.writeheader()
        w.writerows(rows)

    # Print clean summary table
    lines = [f"Single-layer inference summary ({meta['gpu_name']}, TF32=False, inference_mode=True, batch={args.batch}):"]
    for mode in args.modes:
        lines.append(f"\n=== {mode} (median across {args.repeats} interleaved repeats) ===")
        header = f"{'Model':<22s}" + "".join(f"  d={d:<4d} (xEucl)" for d in args.dims)
        lines.append(header)
        eucl_ms = {
            d: statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == "Euclidean" and r["Mode"] == mode and r["d"] == d)
            for d in args.dims
        }
        seen = []
        for r in rows:
            if r["Mode"] == mode and r["Model"] not in seen:
                seen.append(r["Model"])
        for name in seen:
            parts = []
            for d in args.dims:
                ms = statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == name and r["Mode"] == mode and r["d"] == d)
                parts.append(f"  {ms:6.3f} ({ms / eucl_ms[d]:5.2f}x)")
            lines.append(f"{name:<22s}" + "".join(parts))

        # Also print Table 4 single-layer ablation ratios directly
        fgg_ms = {d: statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == "FGG-LNN" and r["Mode"] == mode and r["d"] == d) for d in args.dims}
        cache_ms = {d: statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == "FGG-LNN (cached)" and r["Mode"] == mode and r["d"] == d) for d in args.dims}
        unsimp_ms = {d: statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == "FGG-LNN (unsimpl.)" and r["Mode"] == mode and r["d"] == d) for d in args.dims}
        expl_ms = {d: statistics.median(r["Fwd Median (ms)"] for r in rows if r["Model"] == "FGG-LNN (explicit)" and r["Mode"] == mode and r["d"] == d) for d in args.dims}
        lines.append("  -- Table 4 speedups (higher = faster FGG-LNN) --")
        lines.append(f"  {'Simplification':<20s}" + "".join(f"  d={d}: {unsimp_ms[d]/fgg_ms[d]:.2f}x ({expl_ms[d]/fgg_ms[d]:.2f}x)" for d in args.dims))
        lines.append(f"  {'Caching V':<20s}" + "".join(f"  d={d}: {fgg_ms[d]/cache_ms[d]:.2f}x" for d in args.dims))

    summary = "\n".join(lines)
    (out_dir / "summary_inference.txt").write_text(summary + "\n")
    print("\n" + summary, flush=True)


if __name__ == "__main__":
    main()
