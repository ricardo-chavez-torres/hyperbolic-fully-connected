"""Mean hyperbolic distance to the origin of a trained Lorentz ResNet-18's activations after every
Lorentz convolution ("Linear") and every Lorentz batch norm ("BatchNorm"), in forward order (the
input projection's convolution and batch norm are index 0): the data of the paper's Figure 2(b).

The network is rebuilt from the configuration stored in the checkpoint (written by main.py), put
in evaluation mode, and run on the CIFAR test set with the evaluation transform. For each layer, the
distance acosh(sqrt(k) x_0) / sqrt(k) of every output point (every image and pixel) is averaged.

Usage: python cifar_exp/layer_distances.py --out FILE.json CHECKPOINT [CHECKPOINT ...]
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layers import Lorentz, LorentzBatchNorm2d, LorentzConv2d, lorentz_resnet18

MEAN, STD = (0.5074, 0.4867, 0.4411), (0.267, 0.256, 0.276)  # as main.py
DATASETS = {"cifar10": (torchvision.datasets.CIFAR10, 10), "cifar100": (torchvision.datasets.CIFAR100, 100)}


def build(config, num_classes):
    """The model main.py builds for this configuration."""
    norm_config = config.get("norm_config")
    if norm_config == "centering_weightnorm":
        normalisation_mode, use_weight_norm = "centering_only", True
    elif norm_config == "normal_noweightnorm":
        normalisation_mode, use_weight_norm = "normal", False
    else:
        normalisation_mode = config.get("normalisation_mode", config.get("bn_mode", "normal"))
        use_weight_norm = config.get("use_weight_norm", False)
    method = config.get("lorentz_method")
    if method in ("ours", "ours_unsimplified", "ilnn"):
        fc_variant, mlr_type = method, "fc_mlr"
    elif method == "theirs":
        fc_variant, mlr_type = "theirs", "lorentz_mlr"
    else:
        fc_variant = config.get("fc_variant", "ours")
        mlr_type = config.get("mlr_type", config.get("classifier_type", "lorentz_mlr"))
    return lorentz_resnet18(
        num_classes=num_classes, base_dim=config.get("hidden_dim", 64),
        manifold=Lorentz(k_value=config.get("curvature", 1.0)),
        init_method=config.get("init_method", "lorentz_kaiming"),
        input_proj_type=config.get("input_proj_type", "conv_bn_relu"), mlr_init=config.get("mlr_init", "mlr"),
        normalisation_mode=normalisation_mode, mlr_type=mlr_type, use_weight_norm=use_weight_norm,
        fc_variant=fc_variant, embedding_dim=config.get("embedding_dim"),
    )


@torch.no_grad()
def layer_distances(checkpoint_path, data_dir, device, batch_size=500):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    dataset_cls, num_classes = DATASETS[config.get("dataset", "cifar100")]
    model = build(config, num_classes)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.to(device).eval()

    sums = {"Linear": [], "BatchNorm": []}
    counts = {"Linear": [], "BatchNorm": []}
    order = {"Linear": [], "BatchNorm": []}  # module indices in the order of their first call
    hooks = []
    for kind, cls in (("Linear", LorentzConv2d), ("BatchNorm", LorentzBatchNorm2d)):
        for m in model.modules():
            if isinstance(m, cls):
                i = len(sums[kind])
                sums[kind].append(0.0)
                counts[kind].append(0)

                def hook(mod, inp, out, kind=kind, i=i):
                    sqrt_k = mod.manifold.k().sqrt()
                    d = torch.acosh((sqrt_k * out[:, 0]).clamp_min(1.0)) / sqrt_k  # (B, H, W)
                    if counts[kind][i] == 0:
                        order[kind].append(i)
                    sums[kind][i] += d.double().sum().item()
                    counts[kind][i] += d.numel()
                hooks.append(m.register_forward_hook(hook))
    transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                                                torchvision.transforms.Normalize(MEAN, STD)])
    test = dataset_cls(data_dir, train=False, download=False, transform=transform)
    correct = 0
    for x, y in DataLoader(test, batch_size=batch_size, num_workers=4):
        logits = model(x.to(device))
        correct += (logits.argmax(1).cpu() == y).sum().item()
    for h in hooks:
        h.remove()
    return {
        "checkpoint": str(checkpoint_path), "fc_variant": config.get("fc_variant") or config.get("lorentz_method"),
        "lorentz_method": config.get("lorentz_method"), "norm_config": config.get("norm_config"),
        "seed": config.get("seed"), "epoch": ckpt.get("epoch"), "test_acc1": 100 * correct / len(test),
        **{kind: [sums[kind][i] / counts[kind][i] for i in order[kind]] for kind in sums},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default=str(Path(__file__).resolve().parent / "data" / "cifar"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = [layer_distances(p, args.data_dir, device) for p in args.checkpoints]
    for r in results:
        print(f"{r['lorentz_method']} seed {r['seed']} (epoch {r['epoch']}, test acc {r['test_acc1']:.2f}):")
        for kind in ("Linear", "BatchNorm"):
            print(f"  {kind:<9} " + " ".join(f"{v:.2f}" for v in r[kind]))
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
