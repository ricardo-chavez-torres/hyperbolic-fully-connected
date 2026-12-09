import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import argparse
import matplotlib.pyplot as plt
import json
import sys
from typing import List, Dict, Union
from pathlib import Path

# --- Path Setup ---
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

# Attempt imports, assuming the directory structure is correct
try:
    from layers import Lorentz, LorentzFullyConnected, ChenLinear, ILNNLinear, Poincare, Poincare_linear, project
except ImportError:
    print("⚠️  Could not import 'layers'. Ensure you are running this from the correct directory.")
    sys.exit(1)


SEEDS = [0]
# Testing distances: 1 to 50, step 3
HYPERBOLIC_DISTANCES = range(1, 20)
LEARNING_RATE = 0.001
LR_OVERRIDE = None  # --lr: one learning rate for every model (the learning-rate sweep)
MAX_ITERATIONS = 10000
# LOSS_THRESHOLD = 0.01
ABS_DIST_THRESHOLD = 0.1
BATCH_SIZE = 64
DIM = 10

# Output Files
OUTPUT_TXT = "./hyperplane_convergence_results.txt"
OUTPUT_JSON = "./hyperplane_convergence_results.json"
OUTPUT_PLOT = "./hyperplane_convergence_plot.png"


def original_ilnn_linear(in_features, out_features):
    """ILNN's own PointToHyperplaneLorentzFC (baselines/ilnn), with the gyro-bias it enables by
    default (share_b = 1); ILNNLinear omits that bias. Curvature K = -1, as Lorentz(k_value=1)."""
    root = str(parent_dir / "baselines" / "ilnn")
    if root not in sys.path:
        sys.path.append(root)
    import share
    from lib.lorentz.manifold import CustomLorentz
    from lib.lorentz.layers.LFC import PointToHyperplaneLorentzFC

    share.share_b = 1
    return PointToHyperplaneLorentzFC(CustomLorentz(k=1.0), in_features, out_features)


def set_seed(seed: int):
    """Sets the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tangent_space_mse_loss(
    y_pred: torch.Tensor, y_target: torch.Tensor, manifold: Union[Lorentz, Poincare]
) -> torch.Tensor:
    """Calculates MSE in the tangent space at the origin."""
    tangent_pred = manifold.logmap0(y_pred)
    tangent_target = manifold.logmap0(y_target)
    return nn.functional.mse_loss(tangent_pred, tangent_target)


def create_target_point(
    hyperbolic_distance: float, manifold: Union[Lorentz, Poincare], dim: int
) -> torch.Tensor:
    """Creates a target point at a specified hyperbolic distance from the origin."""
    if isinstance(manifold, Lorentz):
        d = float(hyperbolic_distance)
        sqrt_k = manifold.k().sqrt().double()

        time = (1.0 / sqrt_k) * torch.cosh(sqrt_k * d)
        space_first = (1.0 / sqrt_k) * torch.sinh(sqrt_k * d)

        point = torch.zeros(dim + 1, dtype=torch.float64)
        point[0] = time
        point[1] = space_first
        return point
    
    else: # Poincare
        d = float(hyperbolic_distance)
        sqrt_c = manifold.c().sqrt().double()

        # ||x|| = (1 / sqrt(c)) * tanh(sqrt(c) * d / 2)
        euclidean_norm = (1.0 / sqrt_c) * torch.tanh(sqrt_c * d / 2.0)

        point = torch.zeros(dim, dtype=torch.float64)
        point[0] = euclidean_norm.item()
        
        # Project for numerical stability
        point = project(point.unsqueeze(0), manifold.c().double()).squeeze(0)
        return point


def create_input_point(manifold: Union[Lorentz, Poincare], dim: int) -> torch.Tensor:
    """Creates an input point at hyperbolic distance sqrt(2) from the origin."""
    dist_input = np.sqrt(2)

    if isinstance(manifold, Lorentz):
        sqrt_k = manifold.k().sqrt()
        time_input = (1.0 / sqrt_k) * torch.cosh(sqrt_k * dist_input)
        space_input = (1.0 / sqrt_k) * torch.sinh(sqrt_k * dist_input)

        point = torch.tensor(
            [time_input.item(), space_input.item()] + [0.0] * (dim - 1), dtype=torch.float64
        )
        point = point.unsqueeze(0).repeat(BATCH_SIZE, 1)
        return point
    
    else: # Poincare
        sqrt_c = manifold.c().sqrt().double()
        euclidean_norm = (1.0 / sqrt_c) * torch.tanh(sqrt_c * dist_input / 2.0)

        point = torch.zeros(dim, dtype=torch.float64)
        point[0] = euclidean_norm.item()
        point = project(point.unsqueeze(0), manifold.c().double()).squeeze(0)
        point = point.unsqueeze(0).repeat(BATCH_SIZE, 1)
        return point


def poincare_dist(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Geodesic distance on the Poincaré ball using Möbius addition."""
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)

    num = (1 + 2 * c * xy + c * y2) * (-x) + (1 - c * x2) * y
    den = 1 + 2 * c * xy + (c * c) * x2 * y2
    mobius = num / den.clamp_min(1e-15)

    mobius_norm = mobius.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    sqrt_c = c.sqrt()
    return (2.0 / sqrt_c) * torch.atanh((sqrt_c * mobius_norm).clamp(max=0.9999))


def run_experiment(
    hyperbolic_distance: int,
    seed: int,
    manifold: Union[Lorentz, Poincare],
    model_type: str,
    dim: int,
) -> int:
    """Runs a single training instance and returns iterations to converge."""
    set_seed(seed)

    # Initialize Model
    if model_type == "ours":
        model = LorentzFullyConnected(
            in_features=dim + 1,
            out_features=dim + 1,
            manifold=manifold,
        ).double()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)
    elif model_type == "chen":
        model = ChenLinear(
            in_features=dim + 1,
            out_features=dim + 1,
            manifold=manifold,
        ).double()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE * 100)
    elif model_type == "ilnn":
        model = ILNNLinear(
            in_features=dim + 1,
            out_features=dim + 1,
            manifold=manifold,
        ).double()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE * 100)
    elif model_type == "ilnn_original":
        model = original_ilnn_linear(dim + 1, dim + 1).double()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE * 100)
    else: # Poincare
        model = Poincare_linear(
            in_features=dim,
            out_features=dim,
            manifold=manifold,
        ).double()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)
    if LR_OVERRIDE is not None:
        for group in optimizer.param_groups:
            group["lr"] = LR_OVERRIDE

    x = create_input_point(manifold, dim)
    y = create_target_point(hyperbolic_distance, manifold, dim)
    print(y)
    y = y.unsqueeze(0).repeat(BATCH_SIZE, 1)

    

    # Tracking
    grad_norms = []

    for i in range(MAX_ITERATIONS):
        optimizer.zero_grad()
        y_pred = model(x)
        if isinstance(manifold, Lorentz):
            dist_to_target = manifold.dist(y_pred, y, keepdim=False)
        else:
            dist_to_target = poincare_dist(y_pred, y, manifold.c()).squeeze(-1)

        loss = dist_to_target.pow(2).mean()
        mean_dist_to_target = dist_to_target.mean().item()

        if mean_dist_to_target < ABS_DIST_THRESHOLD:
            # Calculate gradient norm for display
            total_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
            grad_norms.append(np.sqrt(total_grad_norm))

            print(
                f"  Step {i}: dist={hyperbolic_distance}, loss={loss.item():.6f}, "
                f"grad_norm={grad_norms[-1]:.6e}, dist_to_target={mean_dist_to_target:.4f}"
            )
            return i + 1

        


        loss.backward()

        torch.nn.utils.clip_grad_norm(model.parameters(), 1)
        
        # Diagnostic Logging
        if i % 1000 == 0:
            # Calculate gradient norm for display
            total_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
            grad_norms.append(np.sqrt(total_grad_norm))
            
            print(
                f"  Step {i}: dist={hyperbolic_distance}, loss={loss.item():.6f}, "
                f"grad_norm={grad_norms[-1]:.6e}, dist_to_target={mean_dist_to_target:.4f}"
            )

        optimizer.step()

    return MAX_ITERATIONS


def save_results_to_file(results: Dict[str, Dict[int, Dict]], filename: str):
    """Saves results to a readable text file."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("📊 Hyperplane Distance Convergence Results\n")
        f.write("========================================\n")
        
        for model_name, data in results.items():
            f.write(f"\nModel: {model_name.upper()}\n")
            f.write(f"{'Distance':<10} | {'Mean Iters':<12} | {'Std Dev':<10} | {'Status':<10}\n")
            f.write("-" * 50 + "\n")
            
            for dist, stats in data.items():
                mean = stats['mean']
                std = stats['std']
                status = "✅ OK"
                if mean >= MAX_ITERATIONS: status = "❌ FAIL"
                elif mean > MAX_ITERATIONS * 0.8: status = "⚠️ STRUGGLE"
                
                f.write(f"{dist:<10} | {mean:<12.1f} | {std:<10.1f} | {status:<10}\n")
    print(f"\n✅ Text results saved to '{filename}'")


def plot_results(results: Dict[str, Dict[int, Dict]], filename: str):
    """Plots the convergence results."""
    plt.figure(figsize=(10, 6))
    
    colors = {'ours': 'green', 'chen': 'blue', 'poincare': 'red', 'ilnn': 'purple', 'ilnn_original': 'violet'}
    markers = {'ours': 'o', 'chen': 's', 'poincare': '^', 'ilnn': 'D', 'ilnn_original': 'P'}

    for model_name, data in results.items():
        if not data: continue
        
        distances = sorted(data.keys())
        means = [data[d]['mean'] for d in distances]
        stds = [data[d]['std'] for d in distances]
        
        plt.errorbar(
            distances, means, yerr=stds, 
            label=model_name, color=colors.get(model_name, 'black'),
            fmt=f'-{markers.get(model_name, "o")}', capsize=3, alpha=0.8
        )

    plt.axhline(y=MAX_ITERATIONS, color='gray', linestyle='--', alpha=0.5, label="Max Iterations")
    plt.xlabel("Hyperbolic Distance")
    plt.ylabel("Iterations to Convergence")
    plt.title(f"Convergence vs Hyperbolic Distance (Batch {BATCH_SIZE})")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.savefig(filename, dpi=300)
    print(f"✅ Plot saved to '{filename}'")


def main():
    global LR_OVERRIDE, SEEDS, OUTPUT_TXT, OUTPUT_JSON, OUTPUT_PLOT
    parser = argparse.ArgumentParser(description="Hyperbolic Hyperplane Convergence Test")
    parser.add_argument("--models", nargs="+", choices=["ours", "chen", "ilnn", "ilnn_original", "poincare"],
                        default=["ours", "chen", "ilnn", "poincare"],
                        help="Models to run (ilnn: our port without ILNN's gyro-bias; ilnn_original: ILNN's own layer)")
    parser.add_argument("--lr", type=float, default=None,
                        help="One learning rate for all models (default: each model's own, as in the paper)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default=None, help="Prefix of the output files (default: ./hyperplane_convergence_results)")
    args = parser.parse_args()
    LR_OVERRIDE, SEEDS = args.lr, args.seeds
    if args.out:
        OUTPUT_TXT, OUTPUT_JSON, OUTPUT_PLOT = (args.out + ext for ext in (".txt", ".json", ".png"))

    print("🚀 Starting Hyperplane Distance Test")
    print(f"Models: {args.models}")
    print(f"Distance Range: {min(HYPERBOLIC_DISTANCES)} - {max(HYPERBOLIC_DISTANCES)}")
    print("-" * 80)

    # Manifolds (Instantiate once)
    lorentz_manifold = Lorentz(k_value=1.0)
    poincare_manifold = Poincare(c=0.01)

    # Results Structure: results[model][distance] = {mean, std, raw}
    results = {m: {} for m in args.models}
    
    # Track which models have failed to stop running them on larger distances
    failed_models = set()

    for dist in HYPERBOLIC_DISTANCES:
        print(f"\n📏 Testing distance: {dist}")

        # If all requested models have failed, we can stop the experiment entirely
        if len(failed_models) == len(args.models):
            print("🛑 All models failed. Stopping experiment.")
            break

        for model_name in args.models:
            if model_name in failed_models:
                continue

            # Select Manifold
            if model_name in ["ours", "chen", "ilnn", "ilnn_original"]:
                manifold = lorentz_manifold
            else:
                manifold = poincare_manifold

            print(f"   ▶️  Running {model_name}...", end="", flush=True)

            current_iterations = []
            for seed in SEEDS:
                iters = run_experiment(dist, seed, manifold, model_name, DIM)
                current_iterations.append(iters)

            # Analyze Results
            mean_iters = np.mean(current_iterations)
            std_iters = np.std(current_iterations)
            
            results[model_name][dist] = {
                "mean": mean_iters,
                "std": std_iters,
                "raw": current_iterations
            }

            # Check Status
            if mean_iters >= MAX_ITERATIONS:
                print(f" ❌ FAILED (Avg {mean_iters:.0f}) -> Skipping future distances for {model_name}")
                failed_models.add(model_name)
            elif mean_iters > MAX_ITERATIONS * 0.8:
                print(f" ⚠️  STRUGGLING (Avg {mean_iters:.0f})")
            else:
                print(f" ✅ (Avg {mean_iters:.0f})")

    # --- Save & Plot ---
    save_results_to_file(results, OUTPUT_TXT)
    
    # Save JSON for programmatic access
    with open(OUTPUT_JSON, "w") as f:
        # Convert np types to python native for JSON serialization
        json_ready = {
            m: {d: {"mean": float(v["mean"]), "std": float(v["std"]), "raw": [int(x) for x in v["raw"]]} 
                for d, v in dists.items()}
            for m, dists in results.items()
        }
        json.dump(json_ready, f, indent=4)
        
    plot_results(results, OUTPUT_PLOT)
    print("\nExperiment Complete.")

if __name__ == "__main__":
    main()