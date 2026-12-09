"""Trains the Poincaré ResNet baseline on CIFAR-10/100 with the evaluation protocol of
cifar_exp/main.py, and records its accuracy and training time.

Model, optimizer and augmentation come unchanged from baselines/poincare_resnet (van Spengler
et al., ICCV 2023), with that repository's training recipe: model hyperbolic-8-16-32-resnet-20
(curvature 0.1), Riemannian Adam with learning rate 1e-3 and weight decay 1e-4 (the optimizer the
paper and the repository's train.sh use), batch 128, 500 epochs (its train.py default).

What follows cifar_exp/main.py instead of the upstream train.py:
- the same 45k/5k train/validation split of the CIFAR training set (numpy RandomState(42));
  validation images use the evaluation transform;
- the best epoch is selected on validation accuracy (upstream selects it on the test set), and
  only that checkpoint is evaluated on the test set (best_test_acc1), next to the final model;
- 8 DataLoader workers with pinned memory (upstream loads data in the main process);
- a runtime.json record in the schema of main.py --runtime_json (per-epoch training and
  validation seconds, validation loss and accuracy, test accuracies).

Usage: python baselines/train_poincare_resnet.py --dataset cifar100 --seed 1 --out_dir DIR
"""
import argparse
import copy
import importlib.util
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = REPO_ROOT / "baselines" / "poincare_resnet"
DATASETS = {"cifar10": (torchvision.datasets.CIFAR10, 10), "cifar100": (torchvision.datasets.CIFAR100, 100)}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--dataset", default="cifar100", choices=sorted(DATASETS))
parser.add_argument("--model", default="hyperbolic-8-16-32-resnet-20",
                    help="An upstream model name, or hyperbolic-resnet-18 (baselines/poincare_resnet18.py).")
parser.add_argument("--num_epochs", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--checkpoint_blocks", action="store_true",
                    help="Recompute block activations in the backward pass (same result, less memory, slower).")
parser.add_argument("--opt", default="adam", choices=["adam", "sgd"])
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--momentum", type=float, default=0.9)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--scheduler", default="none", choices=["none", "cosine", "step"],
                    help="Learning-rate schedule; 'none' (constant) is the upstream recipe.")
parser.add_argument("--milestones", type=int, nargs="+", default=[60, 120, 160],
                    help="Epochs at which 'step' multiplies the learning rate by --lr_decay.")
parser.add_argument("--lr_decay", type=float, default=0.2)
parser.add_argument("--val_fraction", type=float, default=0.1)
parser.add_argument("--data_split_seed", type=int, default=42)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--data_dir", default=str(REPO_ROOT / "cifar_exp" / "data" / "cifar"))
parser.add_argument("--out_dir", required=True, help="runtime.json and the best checkpoint go here")


def load_transforms():
    # By file path: importing the upstream cifar100 package would read its config.ini.
    spec = importlib.util.spec_from_file_location("poincare_transforms", UPSTREAM / "cifar100" / "transforms.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_standard_transform  # identical for CIFAR-10 and CIFAR-100 upstream


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct1, correct5, n = 0.0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss_sum += torch.nn.functional.cross_entropy(out, y, reduction="sum").item()
        top5 = out.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        n += y.numel()
    return loss_sum / n, 100.0 * correct1 / n, 100.0 * correct5 / n


def main():
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UPSTREAM))
    from models.optimizers import initialize_optimizer
    sys.path.insert(0, str(REPO_ROOT / "baselines"))
    from poincare_resnet18 import build_model, checkpoint_blocks  # upstream models, plus hyperbolic-resnet-18

    dataset_cls, classes = DATASETS[args.dataset]
    get_transform = load_transforms()
    train_full = dataset_cls(args.data_dir, train=True, download=True, transform=get_transform(train=True))
    train_eval = dataset_cls(args.data_dir, train=True, download=True, transform=get_transform(train=False))
    test_set = dataset_cls(args.data_dir, train=False, download=True, transform=get_transform(train=False))
    indices = list(range(len(train_full)))
    np.random.RandomState(args.data_split_seed).shuffle(indices)  # same split as cifar_exp/main.py
    n_val = int(len(train_full) * args.val_fraction)
    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                            num_workers=args.num_workers, pin_memory=True)
    train_loader = loader(Subset(train_full, indices[n_val:]), True)
    val_loader = loader(Subset(train_eval, indices[:n_val]), False)
    test_loader = loader(test_set, False)

    model = build_model(args.model, classes).to(device)
    if args.checkpoint_blocks:
        checkpoint_blocks(model)
    optimizer = initialize_optimizer(model=model, args=args)  # upstream: geoopt Riemannian Adam/SGD
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay)
    else:
        scheduler = None
    loss_fn = torch.nn.CrossEntropyLoss()

    runtime_path = out_dir / "runtime.json"
    runtime = {
        "exp_name": f"Poincare-{args.model}", "dataset": args.dataset, "seed": args.seed,
        "num_epochs": args.num_epochs, "batch_size": args.batch_size, "encoder_manifold": "poincare",
        "decoder_manifold": "poincare", "model_name": args.model, "optimizer": args.opt, "lr": args.lr,
        "momentum": args.momentum if args.opt == "sgd" else None, "weight_decay": args.weight_decay,
        "scheduler": args.scheduler, "milestones": args.milestones if args.scheduler == "step" else None,
        "lr_decay": args.lr_decay if args.scheduler == "step" else None, "compile": False,
        "checkpoint_blocks": args.checkpoint_blocks, "device": device,
        "gpu_name": torch.cuda.get_device_name(device), "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "val_protocol": f"heldout_{args.val_fraction}",
        "data_split_seed": args.data_split_seed, "train_set_size": len(train_loader.dataset),
        "val_set_size": len(val_loader.dataset), "test_set_size": len(test_loader.dataset),
        "num_params": sum(p.numel() for p in model.parameters()),
        "iterations_per_epoch": len(train_loader), "epochs": [],
    }
    save = lambda: runtime_path.write_text(json.dumps(runtime, indent=2))
    save()

    best_acc, best_epoch, best_state, train_time, train_time_to_best = -1.0, 0, None, 0.0, 0.0
    loop_start = time.perf_counter()
    for epoch in range(args.num_epochs):
        model.train()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize(); epoch_train = time.perf_counter() - t0
        train_time += epoch_train
        if scheduler is not None:
            scheduler.step()
        t0 = time.perf_counter()
        val_loss, val_acc1, _ = evaluate(model, val_loader, device)
        if val_acc1 > best_acc:
            best_acc, best_epoch, train_time_to_best = val_acc1, epoch + 1, train_time
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "epoch": best_epoch, "args": vars(args)}, out_dir / "best.pt")
        torch.cuda.synchronize(); epoch_val = time.perf_counter() - t0
        runtime["epochs"].append({"epoch": epoch + 1, "train_time_s": epoch_train, "val_time_s": epoch_val,
                                  "val_loss": val_loss, "val_acc1": val_acc1})
        runtime.update({"epochs_completed": epoch + 1, "train_time_s": train_time,
                        "elapsed_since_loop_start_s": time.perf_counter() - loop_start,
                        "mean_epoch_train_time_s": train_time / (epoch + 1)})
        save()
        print(f"[timing] epoch {epoch + 1}/{args.num_epochs}: train={epoch_train:.1f}s, val={epoch_val:.1f}s, "
              f"val_loss={val_loss:.4f}, val_acc1={val_acc1:.2f}", flush=True)

    times = [e["train_time_s"] for e in runtime["epochs"]]
    runtime.update({"total_loop_time_s": time.perf_counter() - loop_start, "best_epoch": best_epoch,
                    "best_val_acc1": best_acc, "train_time_to_best_epoch_s": train_time_to_best,
                    "median_epoch_train_time_s": statistics.median(times[1:] or times),
                    "first_epoch_train_time_s": times[0]})
    _, runtime["final_test_acc1"], runtime["final_test_acc5"] = evaluate(model, test_loader, device)
    model.load_state_dict(best_state)
    _, runtime["best_test_acc1"], runtime["best_test_acc5"] = evaluate(model, test_loader, device)
    save()
    print(f"best val epoch {best_epoch}: val {best_acc:.2f}, test {runtime['best_test_acc1']:.2f} "
          f"(final model: {runtime['final_test_acc1']:.2f})")


if __name__ == "__main__":
    main()
