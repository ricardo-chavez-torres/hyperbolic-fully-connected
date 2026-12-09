"""Summarizes sweep.py results.

    summarize_sweep.py tune DIR [--chosen OUT.json]
        For every variant and task, the configuration with the best mean validation F1 (NC) or
        ROC AUC (LP) over seeds 0-2, among configurations with all three seeds; writes the chosen
        configurations for sweep.py --stage final.

    summarize_sweep.py final DIR
        Test F1 / ROC AUC of the final runs (mean and sample standard deviation over seeds 0-6, all
        selected on validation), with mean training time per run, time to the best epoch, and time
        per epoch, as a table and as LaTeX rows.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from sweep import ALL_VARIANTS, TASKS, variant_name

LABELS = {"standard": "HGCN", "chen": "HCNN (Chen et al.)", "ilnn": "ILNN", "poincare": "Poincaré", "ours": "FGG-LNN",
          "ours_none": "FGG-LNN, b", "ours_mul_norm": "FGG-LNN, b*||w||"}
CFG_KEYS = ["lr", "weight_decay", "num_layers", "c", "grad_clip", "dropout"]


def load(directory, stage):
    records = []
    for path in sorted(Path(directory).glob(f"{stage}_*.jsonl")):
        records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return records


def task_name(r):
    return next(n for n, (t, d, _) in TASKS.items() if t == r["task"] and d == r["dataset"])


def metric(task):
    return "f1" if TASKS[task][0] == "nc" else "roc"


def tune(directory, chosen_path):
    groups = defaultdict(dict)  # (variant, task, cfg) -> {seed: record}
    for r in load(directory, "tune"):
        cfg = tuple((k, r[k]) for k in CFG_KEYS)
        groups[(variant_name(r), task_name(r), cfg)][r["seed"]] = r
    chosen = defaultdict(dict)
    print(f"{'task':<11} {'variant':<13} {'configs':>7} {'best val':>9} {'its test':>9}  configuration")
    for task in TASKS:
        for variant in ALL_VARIANTS:
            m = metric(task)
            cands = [(statistics.mean(r["val"][m] for r in seeds.values()), cfg, seeds)
                     for (v, t, cfg), seeds in groups.items() if v == variant and t == task and len(seeds) == 3]
            if not cands:
                continue
            val, cfg, seeds = max(cands, key=lambda c: c[0])
            chosen[variant][task] = dict(cfg)
            test = statistics.mean(r["test"][m] for r in seeds.values())
            print(f"{task:<11} {variant:<13} {len(cands):>7} {val:9.4f} {test:9.4f}  {dict(cfg)}")
    if chosen_path:
        Path(chosen_path).write_text(json.dumps(chosen, indent=1))
        print(f"wrote {chosen_path}")


def final(directory):
    groups = defaultdict(list)
    for r in load(directory, "final"):
        groups[(variant_name(r), task_name(r))].append(r)
    print(f"{'task':<11} {'variant':<13} {'seeds':>5} {'test mean':>9} {'std':>7} {'val mean':>9} "
          f"{'run s':>7} {'to best s':>9} {'ms/epoch':>8} {'best ep':>7}")
    latex = defaultdict(dict)
    for task in TASKS:
        for variant in ALL_VARIANTS:
            rs = groups.get((variant, task), [])
            if not rs:
                continue
            m = metric(task)
            test = [r["test"][m] for r in rs]
            sd = statistics.stdev(test) if len(test) > 1 else float("nan")
            per_epoch = statistics.mean(1000 * r["total_time_s"] / r["epochs_run"] for r in rs)
            print(f"{task:<11} {variant:<13} {len(rs):>5} {statistics.mean(test):9.4f} {sd:7.4f} "
                  f"{statistics.mean(r['val'][m] for r in rs):9.4f} {statistics.mean(r['total_time_s'] for r in rs):7.1f} "
                  f"{statistics.mean(r['time_to_best_s'] for r in rs):9.1f} {per_epoch:8.2f} "
                  f"{statistics.mean(r['best_epoch'] for r in rs):7.0f}")
            latex[task][variant] = f"${statistics.mean(test):.3f} \\pm {sd:.3f}$"
    present = [v for v in ALL_VARIANTS if any(v in cells for cells in latex.values())]
    print("\nLaTeX rows (task & " + " & ".join(LABELS[v] for v in present) + "):")
    for task, cells in latex.items():
        print(task, "& " + " & ".join(cells.get(v, "--") for v in present) + r" \\")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("directory")
    ap.add_argument("--chosen", help="tune: write the chosen configurations here")
    args = ap.parse_args()
    tune(args.directory, args.chosen) if args.stage == "tune" else final(args.directory)
