"""Hyperbolic layers."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn.modules.module import Module

from layers.att_layers import DenseAtt


def get_dim_act_curv(args):
    """
    Helper function to get dimension and activation at every layer.
    :param args:
    :return:
    """
    if not args.act:
        act = lambda x: x
    else:
        act = getattr(F, args.act)
    acts = [act] * (args.num_layers - 1)
    dims = [args.feat_dim] + ([args.dim] * (args.num_layers - 1))
    if args.task in ['lp', 'rec']:
        dims += [args.dim]
        acts += [act]
        n_curvatures = args.num_layers
    else:
        n_curvatures = args.num_layers - 1
    if args.c is None:
        # create list of trainable curvature parameters
        curvatures = [nn.Parameter(torch.Tensor([1.])) for _ in range(n_curvatures)]
    else:
        # fixed curvature
        curvatures = [torch.tensor([args.c]) for _ in range(n_curvatures)]
        if not args.cuda == -1:
            curvatures = [curv.to(args.device) for curv in curvatures]
    return dims, acts, curvatures


class HNNLayer(nn.Module):
    """
    Hyperbolic neural networks layer.
    """

    def __init__(self, manifold, in_features, out_features, c, dropout, act, use_bias):
        super(HNNLayer, self).__init__()
        self.linear = HypLinear(Lorentz(c), in_features, out_features, c, dropout, use_bias)
        self.hyp_act = HypAct(manifold, c, c, act)

    def forward(self, x):
        h = self.linear.forward(x)
        h = self.hyp_act.forward(h)
        return h


class HyperbolicGraphConvolution(nn.Module):
    """
    Hyperbolic graph convolution layer.
    """

    def __init__(self, manifold, in_features, out_features, c_in, c_out, dropout, act, use_bias, use_att, local_agg, linear_variant='standard'):
        super(HyperbolicGraphConvolution, self).__init__()
        self.linear_variant = linear_variant
        if linear_variant == 'ours':
            self.linear = HypLinearOurs(manifold=manifold, in_features=in_features, out_features=out_features)
        elif linear_variant == 'chen':
            self.linear = HypLinearChen(manifold=manifold, in_features=in_features, out_features=out_features)
        elif linear_variant in ('ilnn', 'ilnn_nobias'):
            self.linear = HypLinearILNN(manifold=manifold, in_features=in_features, out_features=out_features,
                                        gyro_bias=(linear_variant == 'ilnn'))
        elif linear_variant == 'poincare':
            self.linear = HypLinearPoincare(manifold, in_features, out_features, c_in)
        else:
            self.linear = HypLinear(manifold, in_features, out_features, c_in, dropout, use_bias)
        self.agg = HypAgg(manifold, c_in, out_features, dropout, use_att, local_agg)
        self.hyp_act = HypAct(manifold, c_in, c_out, act)

    def forward(self, input):
        x, adj = input
        h = self.linear.forward(x)
        h = self.agg.forward(h, adj)
        h = self.hyp_act.forward(h)
        output = h, adj
        return output


class HypLinear(nn.Module):
    """
    Hyperbolic linear layer.
    """

    def __init__(self, manifold, in_features, out_features, c, dropout, use_bias):
        super(HypLinear, self).__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))
        init.constant_(self.bias, 0)

    def forward(self, x):
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        mv = self.manifold.mobius_matvec(drop_weight, x, self.c)
        res = self.manifold.proj(mv, self.c)
        if self.use_bias:
            bias = self.manifold.proj_tan0(self.bias.view(1, -1), self.c)
            hyp_bias = self.manifold.expmap0(bias, self.c)
            hyp_bias = self.manifold.proj(hyp_bias, self.c)
            res = self.manifold.mobius_add(res, hyp_bias, c=self.c)
            res = self.manifold.proj(res, self.c)
        return res

    def extra_repr(self):
        return 'in_features={}, out_features={}, c={}'.format(
            self.in_features, self.out_features, self.c
        )


BIAS_SCALINGS = ("div_norm", "none", "mul_norm")


def scale_bias(a, U_norm, bias_scaling):
    """Hyperplane displacement from the origin (see layers/LLinear.py): div_norm a / ||U|| (default),
    none a (Shimizu et al.), mul_norm a * ||U||."""
    if bias_scaling == "div_norm":
        return a / U_norm
    if bias_scaling == "none":
        return a
    if bias_scaling == "mul_norm":
        return a * U_norm
    raise ValueError(f"Unknown bias_scaling: {bias_scaling}")


class HypLinearOurs(nn.Module):
    def __init__(
        self,
        manifold,
        in_features,
        out_features,
        a_default=0.0,
        activation=nn.functional.relu,
        do_mlr = False,
        mlr_init: str | None = None,
        use_weight_norm: bool = False,
        bias_scaling: str = "div_norm",
    ):
        super().__init__()
        self.manifold = manifold
        self.use_weight_norm = use_weight_norm
        self.bias_scaling = bias_scaling
        in_features = in_features - 1
        out_features = out_features - 1
        if self.use_weight_norm:
            self.v = nn.Parameter(torch.randn(in_features, out_features))
            self.g = nn.Parameter(torch.ones(out_features))
            self.U = None
        else:
            self.U = nn.Parameter(torch.randn(in_features, out_features))
            self.v = None
            self.g = None
        self.a = nn.Parameter(torch.zeros(1, out_features))  # -b
        self.register_buffer("_V", None, persistent=False)
        self.register_buffer("_deployed_V", None, persistent=False)
        self._register_load_state_dict_pre_hook(self._v_cache_load_state_dict_pre_hook)
        
        self.activation = activation
        self.do_mlr = do_mlr
        if do_mlr:
            reset_params = mlr_init if mlr_init is not None else "mlr"
        self.reset_parameters(a_default=a_default)

    def _v_cache_load_state_dict_pre_hook(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self.clear_V_cache()
        state_dict.pop(prefix + "V_auxiliary", None)

    @property
    def is_V_cached(self) -> bool:
        return self._V is not None or self._deployed_V is not None

    @property
    def is_deployed(self) -> bool:
        return self._deployed_V is not None

    def get_V(self):
        if self._deployed_V is not None:
            if torch.is_grad_enabled():
                raise RuntimeError(
                    "Layer is in deployed V-only mode; call restore_from_deploy() before training."
                )
            return self._deployed_V
        if self._V is not None:
            if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
                raise RuntimeError(
                    "V is cached; call clear_V_cache() or model.train() before training."
                )
            return self._V
        return self.create_spacelike_vector()

    @torch.no_grad()
    def cache_V(self):
        if self._deployed_V is not None:
            return
        self._V = self.create_spacelike_vector().detach()

    def clear_V_cache(self):
        self._V = None

    def train(self, mode: bool = True):
        if mode:
            if self._deployed_V is not None:
                raise RuntimeError(
                    "Cannot switch a deployed V-only layer to train mode; "
                    "call restore_from_deploy() first."
                )
            self.clear_V_cache()
        return super().train(mode)

    @staticmethod
    def _inv_softplus(y):
        y = y.clamp(min=1e-7)
        return torch.where(y > 20.0, y, torch.log(torch.expm1(y)))

    @torch.no_grad()
    def params_from_V(self, V):
        dtype = V.dtype
        v_t = V[0:1, :].double()
        v_s = V[1:, :].double()
        v_lorentz_sq = (v_s * v_s).sum(dim=0, keepdim=True) - v_t * v_t
        if (v_lorentz_sq <= 0).any():
            raise ValueError("Columns of V must be spacelike (||v_s||^2 - v_t^2 > 0).")
        U_norm = v_lorentz_sq.sqrt()
        v_s_norm = v_s.norm(dim=0, keepdim=True).clamp(min=1e-12)
        U = (U_norm / v_s_norm) * v_s
        sqrt_k = self.manifold.k().double().sqrt()
        theta = -torch.asinh(v_t / U_norm)
        displacement = theta / sqrt_k
        if self.bias_scaling == "div_norm":
            a = displacement * U_norm
        elif self.bias_scaling == "none":
            a = displacement
        elif self.bias_scaling == "mul_norm":
            a = displacement / U_norm
        else:
            raise ValueError(f"Unknown bias_scaling: {self.bias_scaling}")
        return U.to(dtype), a.to(dtype)

    @torch.no_grad()
    def to_deploy(self):
        if self._deployed_V is not None:
            return
        V = self.create_spacelike_vector().detach().clone()
        self.clear_V_cache()
        self.U = None
        self.v = None
        self.g = None
        self.a = None
        self.register_buffer("_deployed_V", V, persistent=True)

    @torch.no_grad()
    def restore_from_deploy(self):
        if self._deployed_V is None:
            return
        U, a = self.params_from_V(self._deployed_V)
        if self.use_weight_norm:
            self.v = nn.Parameter(U.clone())
            self.g = nn.Parameter(self._inv_softplus(U.norm(dim=0)).clone())
            self.U = None
        else:
            self.U = nn.Parameter(U.clone())
            self.v = None
            self.g = None
        self.a = nn.Parameter(a.clone())
        self.register_buffer("_deployed_V", None, persistent=False)

    def get_U(self):
        if not self.use_weight_norm:
            return self.U
        v_norm = self.v.norm(dim=0, keepdim=True).clamp(min=1e-8)
        g_pos = F.softplus(self.g)
        return g_pos.unsqueeze(0) * self.v / v_norm

    def reset_parameters(self, a_default):
        if self.use_weight_norm:
            in_features, out_features = self.v.shape
            # Initialize direction randomly
            nn.init.kaiming_normal_(self.v)
            # Initialize magnitude based on desired init scheme
            self.g.data.fill_((1.0 / (in_features + out_features)) ** 0.5)
            self.a.data.fill_(a_default)
            return

        in_features, out_features = self.U.shape
        std = (1.0 / (in_features + out_features)) ** 0.5
        with torch.no_grad():
            self.U.data.normal_(0, std)

        self.a.data.fill_(a_default)

    def create_spacelike_vector(self):
        U = self.get_U()
        U_norm = U.norm(dim=0, keepdim=True).clamp(1e-10)
        displacement = scale_bias(self.a, U_norm, self.bias_scaling)
        # Clamp the sinh/cosh argument to prevent overflow
        U_norm_sqrt_k_b = (self.manifold.k().sqrt() * displacement).clamp(-100, 100)
        time = -U_norm * torch.sinh(U_norm_sqrt_k_b)
        space = torch.cosh(U_norm_sqrt_k_b) * U
        return torch.cat([time, space], dim=0)

    def signed_dist2hyperplanes_scaled_angle(self, x):
        """Scale the distances by scaling the angle (implicitly)"""
        V = self.get_V()
        sqrt_k = self.manifold.k().sqrt()
        return 1 / sqrt_k * torch.asinh(sqrt_k * x @ V)

    def signed_dist2hyperplanes_scaled_dist(self, x):
        """Scale the distances by scaling the total distance (explicitly)"""
        V = self.get_V()
        V_norm = self.manifold.normL(V.transpose(0, 1)).transpose(0, 1)
        sqrt_k = self.manifold.k().sqrt()
        return V_norm / sqrt_k * torch.asinh(sqrt_k * x @ (V / V_norm))

    def compute_output_space(self, x):
        V = self.get_V()
        return x @ V
        # return self.activation(x @ V)

    def forward(self, x):
        if self.do_mlr:
            return self.mlr(x)
        output_space = self.compute_output_space(x)
        return self.manifold.projection_space_orthogonal(output_space)

    def mlr(self, x):
        return self.signed_dist2hyperplanes_scaled_angle(x)



class HypLinearChen(nn.Module):
    """
    Lorentz linear layer (Chen et al. 2020), adapted for the HGCN pipeline.
    Applies nn.Linear, then reprojects space components onto the hyperboloid.
    """

    def __init__(
        self,
        manifold,
        in_features,
        out_features,
        bias=False,
        init_scale=None,
        learn_scale=False,
        normalize=False,
    ):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.normalize = normalize

        self.weight = nn.Linear(self.in_features, self.out_features, bias=bias)

        self.init_std = 0.02
        self.reset_parameters()

        if init_scale is not None:
            self.scale = nn.Parameter(
                torch.ones(()) * init_scale, requires_grad=learn_scale
            )
        else:
            self.scale = nn.Parameter(torch.ones(()) * 2.3, requires_grad=learn_scale)

        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.weight(x)
        x_space = x.narrow(-1, 1, x.shape[-1] - 1)

        if self.normalize:
            scale = x.narrow(-1, 0, 1).sigmoid() * self.scale.exp()
            square_norm = (x_space * x_space).sum(dim=-1, keepdim=True)

            mask = square_norm <= 1e-10

            square_norm[mask] = 1
            unit_length = x_space / torch.sqrt(square_norm)
            x_space = scale * unit_length

            x_time = torch.sqrt(scale**2 + 1 / self.manifold.k() + 1e-5)
            x_time = x_time.masked_fill(mask, 1 / self.manifold.k().sqrt())

            mask = mask == False  # noqa: E712
            x_space = x_space * mask

            x = torch.cat([x_time, x_space], dim=-1)
        else:
            x = self.manifold.projection_space_orthogonal(x_space)

        return self.activation(x)

    def reset_parameters(self):
        nn.init.uniform_(self.weight.weight, -self.init_std, self.init_std)
        if self.weight.bias is not None:
            nn.init.constant_(self.weight.bias, 0)


class HypLinearILNN(nn.Module):
    """Point-to-Hyperplane Lorentz linear layer (ILNN, ICLR 2026), adapted for HGCN.

    Baseline re-implementation of ``PointToHyperplaneLorentzFC`` from Shi et al.,
    "Intrinsic Lorentz Neural Network" (https://github.com/Longchentong/ILNN; MIT
    License, Copyright (c) 2026 ILNN authors; original in ``baselines/ilnn``).
    Computes the signed geodesic distance to learned hyperplanes (the ``asinh``
    formula) and maps it back onto the hyperboloid via ``sinh`` + orthogonal
    projection.

    Uses the same manifold API (``k()``, ``projection_space_orthogonal``) as
    ``HypLinearOurs``, so the curvature convention is shared with the rest of the
    pipeline. With ``gyro_bias`` (the reference's default, ``share_b = 1``; variant
    ``ilnn``) the output is gyro-translated by a learned point, with the reference's
    own ``gyroadd_radius`` and ``exp0``; variant ``ilnn_nobias`` leaves the bias out.
    """

    def __init__(self, manifold, in_features, out_features, eps=1e-9, gyro_bias=True):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.gyro_bias = gyro_bias

        self.z = nn.Parameter(torch.empty(out_features - 1, in_features - 1))  # (m, n)
        self.a = nn.Parameter(torch.zeros(out_features - 1))  # (m,)
        if gyro_bias:
            self.b = nn.Parameter(torch.zeros(out_features - 1))  # (m,)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.z, mean=0.0, std=0.02)
        nn.init.zeros_(self.a)
        if self.gyro_bias:
            nn.init.zeros_(self.b)

    def forward(self, x):
        sqrt_k = self.manifold.k().sqrt()  # sqrt(-K)
        inv_sqrt_k = 1.0 / sqrt_k

        x_t = x[..., 0]
        x_s = x[..., 1:]

        norm_z = torch.linalg.norm(self.z, dim=-1)
        cosh_term = torch.cosh(sqrt_k * self.a)
        sinh_term = torch.sinh(sqrt_k * self.a)

        z_dot_xs = torch.einsum('mk,...k->...m', self.z, x_s)
        alpha = cosh_term * z_dot_xs - sinh_term * norm_z * x_t.unsqueeze(-1)
        beta = torch.sqrt((cosh_term * norm_z) ** 2 - (sinh_term * norm_z) ** 2 + self.eps)

        ratio = sqrt_k * alpha / beta
        v = inv_sqrt_k * torch.sign(alpha) * beta * torch.abs(torch.asinh(ratio))
        v = v.clamp(min=-10.0, max=10.0)

        w = inv_sqrt_k * torch.sinh((sqrt_k * v).clamp(-100, 100))
        y = self.manifold.projection_space_orthogonal(w)
        if self.gyro_bias:
            # As in the reference: y <- gyroadd(y, exp0(b)), with ILNN's curvature K = -k < 0.
            gyroadd_radius, exp0 = _ilnn_gyro_ops()
            K = -torch.as_tensor(self.manifold.k(), dtype=y.dtype, device=y.device)
            L_b = torch.cat([torch.zeros(1, device=y.device, dtype=y.dtype), self.b]).unsqueeze(0)
            y = gyroadd_radius(y, exp0(L_b, K), K)
        return y


def _ilnn_gyro_ops():
    """gyroadd_radius and exp0 from ILNN's own code (baselines/ilnn), imported on first use."""
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2] / "baselines" / "ilnn")
    if root not in sys.path:
        sys.path.append(root)
    from lib.GyroBN.Geometry.constantcurvature.utils.math_hyperboloid import gyroadd_radius, exp0
    return gyroadd_radius, exp0


class HypLinearPoincare(nn.Module):
    """Poincaré linear layer of Shimizu et al. (2021), adapted for HGCN on the PoincareBall.

    Same computation and initialization as ``Poincare_linear`` in ``layers/poincare.py``
    (the Poincaré baseline of the toy and runtime experiments): signed, scaled distances
    to learned Poincaré hyperplanes (normals ``Z``, offsets ``a``), mapped back into the
    ball through ``sinh`` and the inverse of the distance-to-axis map, then projected onto
    the ball. The curvature is HGCN's per-layer ``c`` (fixed or learnable).
    """

    def __init__(self, manifold, in_features, out_features, c):
        super().__init__()
        self.manifold = manifold
        self.c = c
        self.Z = nn.Parameter(torch.empty(in_features, out_features))
        self.a = nn.Parameter(torch.zeros(1, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # The "eye" initialization of layers/poincare.py, with its fallback when in > out.
        in_features, out_features = self.Z.shape
        with torch.no_grad():
            if in_features <= out_features:
                self.Z.copy_(0.5 * torch.eye(in_features, out_features))
            else:
                self.Z.copy_(torch.randn(in_features, out_features) * (2 * in_features * out_features) ** -0.5)
            self.a.zero_()

    def forward(self, x):
        c = self.c if torch.is_tensor(self.c) else torch.tensor(self.c, dtype=x.dtype, device=x.device)
        sqrt_c = c.sqrt()
        lambda_x = 2 / (1 - c * x.pow(2).sum(dim=-1, keepdim=True)).clamp_min(1e-15)
        Z_norm = self.Z.norm(dim=0, keepdim=True).clamp_min(1e-15)
        scores = 2 / sqrt_c * Z_norm * torch.asinh(
            lambda_x * torch.matmul(sqrt_c * x, self.Z / Z_norm) * torch.cosh(2 * sqrt_c * self.a)
            - (lambda_x - 1) * torch.sinh(2 * sqrt_c * self.a)
        )
        # Clamp only guards sinh against overflow; beyond |15| the point is already on the
        # boundary of the ball, where proj() puts it anyway.
        w = torch.sinh((sqrt_c * scores).clamp(-15, 15)) / sqrt_c
        y = w / (1 + torch.sqrt(1 + c * w.pow(2).sum(dim=-1, keepdim=True)))
        return self.manifold.proj(y, c)


class HypAgg(Module):
    """
    Hyperbolic aggregation layer.
    """

    def __init__(self, manifold, c, in_features, dropout, use_att, local_agg):
        super(HypAgg, self).__init__()
        self.manifold = manifold
        self.c = c

        self.in_features = in_features
        self.dropout = dropout
        self.local_agg = local_agg
        self.use_att = use_att
        if self.use_att:
            self.att = DenseAtt(in_features, dropout)

    def forward(self, x, adj):
        x_tangent = self.manifold.logmap0(x, c=self.c)
        if self.use_att:
            if self.local_agg:
                x_local_tangent = []
                for i in range(x.size(0)):
                    x_local_tangent.append(self.manifold.logmap(x[i], x, c=self.c))
                x_local_tangent = torch.stack(x_local_tangent, dim=0)
                adj_att = self.att(x_tangent, adj)
                att_rep = adj_att.unsqueeze(-1) * x_local_tangent
                support_t = torch.sum(adj_att.unsqueeze(-1) * x_local_tangent, dim=1)
                output = self.manifold.proj(self.manifold.expmap(x, support_t, c=self.c), c=self.c)
                return output
            else:
                adj_att = self.att(x_tangent, adj)
                support_t = torch.matmul(adj_att, x_tangent)
        else:
            support_t = torch.spmm(adj, x_tangent)
        output = self.manifold.proj(self.manifold.expmap0(support_t, c=self.c), c=self.c)
        return output

    def extra_repr(self):
        return 'c={}'.format(self.c)


class HypAct(Module):
    """
    Hyperbolic activation layer.
    """

    def __init__(self, manifold, c_in, c_out, act):
        super(HypAct, self).__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
        self.act = act

    def forward(self, x):
        xt = self.act(self.manifold.logmap0(x, c=self.c_in))
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        return self.manifold.proj(self.manifold.expmap0(xt, c=self.c_out), c=self.c_out)

    def extra_repr(self):
        return 'c_in={}, c_out={}'.format(
            self.c_in, self.c_out
        )
