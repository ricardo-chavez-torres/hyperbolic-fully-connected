"""Training-step time of the FGG-LNN ResNet-18 with and without the simplification of its
layers (ablation_runtimes.py does the same for one layer), next to the Euclidean ResNet-18.

Back-to-back runs of several minutes see the GPU at different clocks when it warms up and
throttles, which can bias a comparison of two runs by as much as the effect measured here. So
the networks are timed interleaved within one process: each round runs BLOCK training steps of
every network, alternating their order between rounds, and a network's step time is the median
over rounds of its mean step time in the round. Data loading is left out (it is the same for all
networks): every step trains on one of a few fixed random CIFAR-sized batches.

The FGG-LNN networks are built as cifar_exp/main.py builds the paper's FGG-LNN (--lorentz_method
ours[_unsimplified] --norm_config centering_weightnorm), start from the same weights and are
trained with the paper's optimizer (Riemannian SGD, lr 0.1, momentum 0.9, Nesterov, weight decay
5e-4, batch 128); the Euclidean ResNet-18 is main.py's too.

Usage: python runtime_exp/ablation_resnet_step.py [--rounds 15] [--block 20] [--compile]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from geoopt.optim import RiemannianSGD

sys.path.insert(0, str(Path(__file__).parent.parent))
from layers import Lorentz, lorentz_resnet18


def fgg_resnet(fc_variant):
    return lorentz_resnet18(num_classes=100, manifold=Lorentz(k_value=1.0), init_method="lorentz_kaiming",
                            input_proj_type="conv_bn_relu", mlr_init="mlr", normalisation_mode="centering_only",
                            mlr_type="fc_mlr", use_weight_norm=True, fc_variant=fc_variant)


def euclidean_resnet():
    model = torchvision.models.resnet18(num_classes=100)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--block", type=int, default=20, help="training steps per network per round")
    parser.add_argument("--warmup", type=int, default=10, help="untimed steps per network first")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}   torch {torch.__version__}   "
          f"{'torch.compile' if args.compile else 'eager'}", flush=True)
    torch.manual_seed(0)
    ours = fgg_resnet("ours")
    unsimplified = fgg_resnet("ours_unsimplified")
    unsimplified.load_state_dict(ours.state_dict())
    models = {"FGG-LNN": ours, "FGG-LNN unsimplified": unsimplified, "Euclidean": euclidean_resnet()}

    batches = [(torch.randn(args.batch, 3, 32, 32, device=device), torch.randint(0, 100, (args.batch,), device=device))
               for _ in range(4)]
    steps, losses = {}, {}
    for name, model in models.items():
        model.to(device).train()
        optimizer = RiemannianSGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True,
                                  stabilize=1)
        forward = torch.compile(model) if args.compile else model

        def step(i, forward=forward, optimizer=optimizer, name=name):
            x, y = batches[i % len(batches)]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(x), y)
            loss.backward()
            optimizer.step()
            losses[name] = loss.detach()

        steps[name] = step

    for name, step in steps.items():
        t0 = time.perf_counter()
        for i in range(args.warmup):
            step(i)
        torch.cuda.synchronize()
        print(f"  warm-up {name}: {time.perf_counter() - t0:.1f} s", flush=True)

    times = {name: [] for name in models}
    order = list(models)
    for r in range(args.rounds):
        for name in (order if r % 2 == 0 else order[::-1]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(args.block):
                steps[name](i)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - t0) / args.block)
        print(f"  round {r + 1}/{args.rounds}: " + "  ".join(f"{n} {1000 * t[-1]:.1f} ms" for n, t in times.items()),
              flush=True)

    med = {name: statistics.median(t) for name, t in times.items()}
    spread = {name: (min(t), max(t)) for name, t in times.items()}
    print(f"\n=== training step, {'torch.compile' if args.compile else 'eager'}, batch {args.batch}: "
          f"median over {args.rounds} rounds of {args.block} steps ===")
    for name in models:
        lo, hi = spread[name]
        print(f"  {name:<22} {1000 * med[name]:8.1f} ms   (rounds {1000 * lo:.1f}-{1000 * hi:.1f})   "
              f"x Euclidean {med[name] / med['Euclidean']:.2f}   last loss {losses[name].item():.3f}")
    ratios = [u / o for u, o in zip(times["FGG-LNN unsimplified"], times["FGG-LNN"])]
    print(f"  speedup of the simplification: {med['FGG-LNN unsimplified'] / med['FGG-LNN']:.3f}x "
          f"(per-round ratios {min(ratios):.3f}-{max(ratios):.3f})")


if __name__ == "__main__":
    main()
