"""Hyperparameter sweep behind the paper's graph table (Table 1), and its final runs.

Every linear-layer variant is run inside the same HGCN model (dimension 16, up to 5000 epochs,
early stopping with patience 200 after at least 100 epochs, the best epoch chosen on validation)
over the same grid:

    learning rate        0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2
    weight decay         0, 5e-4
    number of layers     2, 3, 4
    curvature            1 (fixed), learnable
    gradient clipping    none, 1
    dropout              0, 0.2   (only where the model has dropout: HGCN's own linear layer, and the
                                   linear NC decoder used with the Poincaré-ball variants; the Lorentz
                                   layers take none, so for them the two values would be the same run)

(The first sweep had learning rates 0.001-0.1 and 2-3 layers; as several chosen configurations lay on
those edges, the grid was extended for every variant alike. Node classification then chose 4 layers and,
once, rate 0.2, so for NC it was extended again, to rate 0.5 and 5 layers.)

Variants: standard (HGCN, Poincaré ball), poincare (Shimizu et al., Poincaré ball), and the Lorentz
layers chen (HCNN), ilnn (with its gyro-bias) and ours (FGG-LNN) on the hyperboloid, with the MLR
node-classification decoder. Only with --variants: ours_none and ours_mul_norm, FGG-LNN whose hyperplanes
are displaced by b or b*||w|| instead of b/||w|| (--bias-scaling; the displacement ablation). Features are normalized except on Disease LP, as in the HGCN reference
commands.

    --stage tune   every configuration, seeds 0-2; a configuration is chosen per variant and task
                   by mean validation F1 (NC) or ROC AUC (LP) (summarize_sweep.py)
    --stage final  the chosen configurations (--chosen JSON from summarize_sweep.py), seeds 0-6,
                   one run at a time, variants interleaved, for the reported numbers and times

Each run appends one JSON line (train.py --results-jsonl) to its worker's file in --out; runs
already present there are skipped, so an interrupted sweep can be resumed.

Usage: python sweep.py --stage tune --out DIR --workers 40 [--shard 0/2]
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = {  # variant: (manifold, NC decoder)
    "standard": ("PoincareBall", "standard"),
    "poincare": ("PoincareBall", "standard"),
    "chen": ("Hyperboloid", "mlr"),
    "ilnn": ("Hyperboloid", "mlr"),
    "ours": ("Hyperboloid", "mlr"),
}
# Hyperplane displacement ablation: FGG-LNN with b (Shimizu et al.) or b*||w|| instead of b/||w||.
# Not run by default; select with --variants.
BIAS_ABLATION = {"ours_none": "none", "ours_mul_norm": "mul_norm"}
ALL_VARIANTS = list(VARIANTS) + list(BIAS_ABLATION)
TASKS = {  # name: (task, dataset, extra flags)
    "disease_nc": ("nc", "disease_nc", []),
    "disease_lp": ("lp", "disease_lp", ["--normalize-feats", "0"]),
    "airport_nc": ("nc", "airport", []),
    "airport_lp": ("lp", "airport", []),
}
GRID = {
    "lr": [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2],
    "weight_decay": [0.0, 5e-4],
    "num_layers": [2, 3, 4],
    "c": [1.0, "learnable"],
    "grad_clip": [None, 1.0],
    "dropout": [0.0, 0.2],
}
FIXED = ["--model", "HGCN", "--dim", "16", "--epochs", "5000", "--patience", "200", "--min-epochs", "100",
         "--log-freq", "1000"]


NC_EXTRA = {"lr": [0.5], "num_layers": [5]}  # node classification: chosen depths reached 4, a rate 0.2


def has_dropout(variant, task):
    return variant == "standard" or (variant == "poincare" and task == "nc")


def configs(variant, task):
    grid = {k: v + NC_EXTRA.get(k, []) if task == "nc" else v for k, v in GRID.items()}
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values))
        if cfg["dropout"] and not has_dropout(variant, task):
            continue
        yield cfg


def run_key(variant, task_name, cfg, seed):
    return json.dumps([variant, task_name, sorted(cfg.items(), key=lambda kv: kv[0]), seed], default=str)


def variant_name(r):
    """The sweep variant of a record: the ablation variants are linear_variant ours with a bias_scaling."""
    scaling = r.get("bias_scaling", "div_norm")
    return r["linear_variant"] if scaling == "div_norm" else f"{r['linear_variant']}_{scaling}"


def record_key(r):
    task_name = next(n for n, (t, d, _) in TASKS.items() if t == r["task"] and d == r["dataset"])
    cfg = {"lr": r["lr"], "weight_decay": r["weight_decay"], "num_layers": r["num_layers"], "c": r["c"],
           "grad_clip": r["grad_clip"], "dropout": r["dropout"]}
    return run_key(variant_name(r), task_name, cfg, r["seed"])


def command(variant, task_name, cfg, seed, jsonl):
    task, dataset, extra = TASKS[task_name]
    if variant in BIAS_ABLATION:
        extra = extra + ["--bias-scaling", BIAS_ABLATION[variant]]
        variant = "ours"
    manifold, nc_decoder = VARIANTS[variant]
    cmd = [sys.executable, str(HERE / "train.py"), "--task", task, "--dataset", dataset,
           "--linear-variant", variant, "--manifold", manifold, "--seed", str(seed),
           "--lr", str(cfg["lr"]), "--weight-decay", str(cfg["weight_decay"]),
           "--num-layers", str(cfg["num_layers"]), "--dropout", str(cfg["dropout"]),
           "--c", "None" if cfg["c"] == "learnable" else str(cfg["c"]),
           "--grad-clip", "None" if cfg["grad_clip"] is None else str(cfg["grad_clip"]),
           "--results-jsonl", str(jsonl)] + FIXED + extra
    if task == "nc":
        cmd += ["--decoder-variant", nc_decoder]
    return cmd


def done_keys(out, stage):
    """Runs already recorded by this stage (the final stage reruns the tuning seeds, so that all
    its runs share one node and their times compare)."""
    keys = set()
    for path in out.glob(f"{stage}_*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                keys.add(record_key(json.loads(line)))
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["tune", "final"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per run")
    ap.add_argument("--shard", default="0/1", help="k/n: run every n-th run, starting at the k-th")
    ap.add_argument("--chosen", help="final stage: JSON {variant: {task: config}} from summarize_sweep.py")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=ALL_VARIANTS)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--limit", type=int, help="run only the first LIMIT runs (smoke test)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    if args.stage == "tune":
        for task_name in args.tasks:
            for variant in args.variants:
                for cfg in configs(variant, TASKS[task_name][0]):
                    for seed in (0, 1, 2):
                        runs.append((variant, task_name, cfg, seed))
    else:
        chosen = json.loads(Path(args.chosen).read_text())
        for task_name in args.tasks:
            for seed in range(7):
                for variant in args.variants:  # variants interleaved, so drift affects all alike
                    runs.append((variant, task_name, chosen[variant][task_name], seed))
    k, n = (int(v) for v in args.shard.split("/"))
    runs = runs[k::n][:args.limit]
    done = done_keys(out, args.stage)
    todo = [r for r in runs if run_key(*r) not in done]
    print(f"{args.stage}: {len(runs)} runs in shard {args.shard}, {len(runs) - len(todo)} already done, "
          f"{len(todo)} to run with {args.workers} workers", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               DATAPATH=str(HERE / "data"), PYTHONPATH=str(HERE))
    lock = threading.Lock()
    queue = list(reversed(todo))
    counts = {"ok": 0, "failed": 0}

    def worker(i):
        # one file per task in the final stage, whose tasks run as separate (possibly concurrent) jobs
        tag = "-".join(args.tasks) + "_" if args.stage == "final" else ""
        jsonl = out / f"{args.stage}_{tag}shard{k}_w{i}.jsonl"
        while True:
            with lock:
                if not queue:
                    return
                run = queue.pop()
            proc = subprocess.run(command(*run, jsonl), cwd=HERE, env=env, capture_output=True, text=True)
            with lock:
                counts["ok" if proc.returncode == 0 else "failed"] += 1
                if proc.returncode != 0:
                    print(f"FAILED {run}: {proc.stderr.strip().splitlines()[-1:]}", flush=True)
                total = counts["ok"] + counts["failed"]
                if total % 200 == 0 or total == len(todo):
                    print(f"  {total}/{len(todo)} done ({counts['failed']} failed)", flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"finished: {counts['ok']} ok, {counts['failed']} failed", flush=True)


if __name__ == "__main__":
    main()
