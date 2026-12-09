"""Unit tests for FGG-LNN V-caching and zero-overhead deploy mode (Proposition 5.8).

Covers:
  1. Numerical equivalence between cached, deployed, and uncached outputs across all
     combinations of use_weight_norm, do_mlr, bias_scaling, and curvature k.
  2. Exact equivalence on HypLinearOurs (HGCN, no-activation path and do_mlr=True).
  3. Safety invariants: train() and load_state_dict() clear _V; training with cached/deployed V
     raises RuntimeError; V_auxiliary is no longer a parameter; legacy checkpoints containing
     V_auxiliary still load with strict=True.
  4. Invertibility (Proposition 5.8): params_from_V / to_deploy / restore_from_deploy recover
     (U, a) (and get_U(), a under WeightNorm) and free original parameters in deploy mode.
  5. End-to-end LorentzResNet-18: cached and deployed logits/argmax match uncached exactly,
     and torch.compile(fullgraph=True) succeeds cleanly under inference_mode.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from layers import (
    BIAS_SCALINGS,
    Lorentz,
    LorentzFullyConnectedOurs,
    LorentzFullyConnectedUnsimplified,
    cache_V,
    clear_V_cache,
    lorentz_resnet18,
    restore_from_deploy,
    to_deploy,
)


def test_single_layer_equivalence_all_configs():
    torch.manual_seed(42)
    for k_val in (0.1, 1.0):
        manifold = Lorentz(k_value=k_val)
        x = manifold.expmap0(0.5 * torch.randn(16, 12))
        for use_wn in (False, True):
            for do_mlr in (False, True):
                for bias_scaling in BIAS_SCALINGS:
                    layer = LorentzFullyConnectedOurs(
                        13,
                        9,
                        manifold=manifold,
                        activation=F.relu,
                        do_mlr=do_mlr,
                        use_weight_norm=use_wn,
                        bias_scaling=bias_scaling,
                        reset_params="kaiming",
                    ).eval()
                    with torch.no_grad():
                        layer.a.uniform_(-0.7, 0.7)

                    with torch.inference_mode():
                        y_uncached = layer(x)
                        layer.cache_V()
                        assert layer.is_V_cached
                        y_cached = layer(x)

                        # Deployed mode (discards U/v/g/a)
                        layer_dep = copy.deepcopy(layer)
                        layer_dep.to_deploy()
                        assert layer_dep.is_deployed
                        assert list(layer_dep.parameters()) == [] or all(
                            n.startswith("manifold.") for n, _ in layer_dep.named_parameters()
                        )
                        y_deployed = layer_dep(x)

                        # Restore from deploy and re-run uncached
                        layer_dep.restore_from_deploy()
                        assert not layer_dep.is_deployed
                        y_restored = layer_dep(x)

                    assert y_cached.shape == y_uncached.shape
                    assert torch.allclose(y_cached, y_uncached, atol=1e-6, rtol=1e-5), (
                        f"cached mismatch: wn={use_wn} mlr={do_mlr} bs={bias_scaling} k={k_val}"
                    )
                    assert torch.allclose(y_deployed, y_uncached, atol=1e-6, rtol=1e-5), (
                        f"deployed mismatch: wn={use_wn} mlr={do_mlr} bs={bias_scaling} k={k_val}"
                    )
                    assert torch.allclose(y_restored, y_uncached, atol=1e-5, rtol=1e-4), (
                        f"restored mismatch: wn={use_wn} mlr={do_mlr} bs={bias_scaling} k={k_val}"
                    )


def test_unsimplified_subclass_cache():
    torch.manual_seed(7)
    manifold = Lorentz(k_value=1.0)
    x = manifold.expmap0(0.4 * torch.randn(10, 8))
    layer = LorentzFullyConnectedUnsimplified(9, 7, manifold=manifold, activation=F.relu).eval()
    with torch.inference_mode():
        y0 = layer(x)
        layer.cache_V()
        y1 = layer(x)
    assert torch.allclose(y0, y1, atol=1e-6, rtol=1e-5)


def test_params_from_V_invertibility():
    torch.manual_seed(123)
    for k_val in (0.1, 1.0):
        manifold = Lorentz(k_value=k_val)
        for use_wn in (False, True):
            for bias_scaling in BIAS_SCALINGS:
                layer = LorentzFullyConnectedOurs(
                    11,
                    8,
                    manifold=manifold,
                    use_weight_norm=use_wn,
                    bias_scaling=bias_scaling,
                    reset_params="kaiming",
                ).eval()
                with torch.no_grad():
                    layer.a.uniform_(-1.0, 1.0)
                    U_orig = layer.get_U().clone()
                    a_orig = layer.a.clone()
                    V_orig = layer.create_spacelike_vector().clone()

                    U_rec, a_rec = layer.params_from_V(V_orig)
                    assert torch.allclose(U_rec, U_orig, atol=1e-5, rtol=1e-4), (
                        f"U inversion failed: wn={use_wn} bs={bias_scaling} k={k_val}"
                    )
                    assert torch.allclose(a_rec, a_orig, atol=1e-5, rtol=1e-4), (
                        f"a inversion failed: wn={use_wn} bs={bias_scaling} k={k_val}"
                    )

                    layer.to_deploy()
                    sd = layer.state_dict()
                    assert "_deployed_V" in sd
                    assert "U" not in sd and "v" not in sd and "g" not in sd and "a" not in sd
                    layer.restore_from_deploy()
                    assert torch.allclose(layer.get_U(), U_orig, atol=1e-5, rtol=1e-4)
                    assert torch.allclose(layer.a, a_orig, atol=1e-5, rtol=1e-4)


def test_safety_invariants_and_legacy_checkpoint():
    torch.manual_seed(0)
    manifold = Lorentz(k_value=1.0)
    x = manifold.expmap0(0.3 * torch.randn(4, 6))
    layer = LorentzFullyConnectedOurs(7, 5, manifold=manifold, use_weight_norm=False)

    # No V_auxiliary parameter
    param_names = {n for n, _ in layer.named_parameters()}
    assert "V_auxiliary" not in param_names
    assert "_V" not in layer.state_dict()
    assert param_names == {"U", "a"} or param_names == {"U", "a", "manifold._k"}

    # Caching + grad enabled raises RuntimeError
    layer.eval()
    layer.cache_V()
    assert layer.is_V_cached
    assert not layer._V.requires_grad
    raised = False
    try:
        _ = layer(x)
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError when calling cached layer with grad enabled"

    # train() clears cache automatically
    layer.train()
    assert not layer.is_V_cached
    y = layer(x)
    y.sum().backward()
    assert layer.U.grad is not None and layer.a.grad is not None

    # load_state_dict clears cache and ignores legacy V_auxiliary key under strict=True
    layer.eval()
    layer.cache_V()
    sd = layer.state_dict()
    sd["V_auxiliary"] = torch.randn(7, 4)
    layer.load_state_dict(sd, strict=True)
    assert not layer.is_V_cached

    # to_deploy -> train() raises RuntimeError until restore_from_deploy()
    layer.to_deploy()
    raised = False
    try:
        layer.train()
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError when calling train() on deployed layer"
    layer.restore_from_deploy()
    layer.train()


def test_hgcn_hyp_linear_ours():
    # Run in a clean sys.path context because hgcn/ also has a top-level `layers` package
    import importlib.util
    import types

    hgcn_root = CODE_ROOT / "hgcn"
    saved_layers = sys.modules.pop("layers", None)
    saved_att = sys.modules.pop("layers.att_layers", None)
    try:
        pkg = types.ModuleType("layers")
        pkg.__path__ = [str(hgcn_root / "layers")]
        sys.modules["layers"] = pkg

        att_spec = importlib.util.spec_from_file_location(
            "layers.att_layers", hgcn_root / "layers" / "att_layers.py"
        )
        att_mod = importlib.util.module_from_spec(att_spec)
        sys.modules["layers.att_layers"] = att_mod
        att_spec.loader.exec_module(att_mod)

        hyp_spec = importlib.util.spec_from_file_location(
            "layers.hyp_layers", hgcn_root / "layers" / "hyp_layers.py"
        )
        hyp_mod = importlib.util.module_from_spec(hyp_spec)
        hyp_spec.loader.exec_module(hyp_mod)
        HypLinearOurs = hyp_mod.HypLinearOurs
    finally:
        sys.modules.pop("layers", None)
        sys.modules.pop("layers.att_layers", None)
        if saved_layers is not None:
            sys.modules["layers"] = saved_layers
        if saved_att is not None:
            sys.modules["layers.att_layers"] = saved_att

    torch.manual_seed(99)
    manifold = Lorentz(k_value=1.0)
    x = manifold.expmap0(0.5 * torch.randn(12, 8))
    for do_mlr in (False, True):
        for use_wn in (False, True):
            layer = HypLinearOurs(
                manifold=manifold,
                in_features=9,
                out_features=7,
                do_mlr=do_mlr,
                use_weight_norm=use_wn,
            ).eval()
            with torch.no_grad():
                layer.a.uniform_(-0.5, 0.5)
            with torch.inference_mode():
                y0 = layer(x)
                layer.cache_V()
                y1 = layer(x)
                layer.to_deploy()
                y2 = layer(x)
                layer.restore_from_deploy()
                y3 = layer(x)
            assert torch.allclose(y1, y0, atol=1e-6, rtol=1e-5)
            assert torch.allclose(y2, y0, atol=1e-6, rtol=1e-5)
            assert torch.allclose(y3, y0, atol=1e-5, rtol=1e-4)
            assert "V_auxiliary" not in dict(layer.named_parameters())


def test_end_to_end_resnet18():
    torch.manual_seed(0)
    model = lorentz_resnet18(
        num_classes=10,
        base_dim=16,
        manifold=Lorentz(k_value=1.0),
        init_method="lorentz_kaiming",
        input_proj_type="conv_bn_relu",
        mlr_init="mlr",
        normalisation_mode="centering_only",
        mlr_type="fc_mlr",
        use_weight_norm=True,
        fc_variant="ours",
    ).eval()

    x = torch.randn(4, 3, 32, 32)
    with torch.inference_mode():
        logits_uncached = model(x)
        cache_V(model)
        # Verify every FGG-LNN submodule (convs + classifier head) is cached
        fgg_layers = [m for m in model.modules() if isinstance(m, LorentzFullyConnectedOurs)]
        assert len(fgg_layers) > 0
        assert all(m.is_V_cached for m in fgg_layers)
        logits_cached = model(x)

        model_dep = copy.deepcopy(model)
        to_deploy(model_dep)
        dep_layers = [m for m in model_dep.modules() if isinstance(m, LorentzFullyConnectedOurs)]
        assert all(m.is_deployed for m in dep_layers)
        logits_deployed = model_dep(x)

        restore_from_deploy(model_dep)
        logits_restored = model_dep(x)

    assert torch.allclose(logits_cached, logits_uncached, atol=1e-5, rtol=1e-4)
    assert torch.equal(logits_cached.argmax(dim=1), logits_uncached.argmax(dim=1))
    assert torch.allclose(logits_deployed, logits_uncached, atol=1e-5, rtol=1e-4)
    assert torch.allclose(logits_restored, logits_uncached, atol=1e-4, rtol=1e-3)

    clear_V_cache(model)
    assert all(not m.is_V_cached for m in fgg_layers)


def test_torch_compile_cached_fullgraph():
    torch.manual_seed(0)
    manifold = Lorentz(k_value=1.0)
    x = manifold.expmap0(0.3 * torch.randn(16, 16))
    layer = LorentzFullyConnectedOurs(17, 17, manifold=manifold, activation=F.relu, reset_params="kaiming").eval()
    backend = "inductor" if torch.cuda.is_available() else "aot_eager"
    with torch.inference_mode():
        y_ref = layer(x)
        layer.cache_V()
        compiled_cached = torch.compile(layer, fullgraph=True, backend=backend)
        y_comp_cached = compiled_cached(x)

        layer_dep = copy.deepcopy(layer)
        layer_dep.to_deploy()
        compiled_dep = torch.compile(layer_dep, fullgraph=True, backend=backend)
        y_comp_dep = compiled_dep(x)

    assert torch.allclose(y_comp_cached, y_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(y_comp_dep, y_ref, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    tests = [
        test_single_layer_equivalence_all_configs,
        test_unsimplified_subclass_cache,
        test_params_from_V_invertibility,
        test_safety_invariants_and_legacy_checkpoint,
        test_hgcn_hyp_linear_ours,
        test_end_to_end_resnet18,
        test_torch_compile_cached_fullgraph,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} V-cache test suites passed!")
