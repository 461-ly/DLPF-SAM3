"""Fixed multichannel TGV2 denoising, equation port of Bredies' PyCUDA code.

Original: Copyright (C) 2013, 2025 Kristian Bredies
(kristian.bredies@uni-graz.at). Licensed under the Apache License, Version 2.0.
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software under the
License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
OF ANY KIND, either express or implied. See the License for permissions and
limitations. A copy of that license must accompany subsequent redistribution.

Modified 2026-10-21: Torch CHW port; arbitrary C instead of CUDA arrays[4];
input validation, disabled identity and diagnostics added. No GT/RGB/model.
Algorithm truth is author code at commit 9cd20ec40b2874ba610b570f77be0c49e91581e2,
denoise_pycuda.py::tgv_denoise and its norm=2 kernels. Its symmetric gradient
uses FORWARD differences, unlike the backward-E convention in the 2012 paper.
This is not a bit-exact CUDA port or a newly invented segmentation method.

Cite: K. Bredies, Recovering Piecewise Smooth Multichannel Images by
Minimization of Convex Functionals with Total Generalized Variation Penalty,
LNCS 8293:44-77, 2014. DOI:10.1007/978-3-642-54774-4_3.
"""
import torch


RULE = dict(
    method="author_code_multichannel_second_order_TGV_L2",
    alpha1=.1, alpha0=.2, fac=2., fidelity_norm=2, maxiter=500,
    primal_step="1/(k+1), k=0..499", dual_step="(k+1)/12",
    extrapolation=2., boundary="forward differences zero at terminal row/column",
    coupling="joint norm across ALL class channels and spatial components",
    objective=".5||u-f||F^2 + .1||grad(u)-w||2,1 + .2||E_forward(w)||F,1",
    parameter_source="Author function defaults, NOT segmentation optimum",
    source_commit="9cd20ec40b2874ba610b570f77be0c49e91581e2",
    normalization="none", clipping="none inside operator",
    stopping="fixed 500 iterations; no convergence certification",
    precision="FP32, autocast disabled; FP64 diagnostic reductions",
    independent_channels=False, GT_in_inference=False, extra_models=0,
    extra_neural_forwards=0,
)


def gradient(u):
    """Forward row/column derivatives, each in CHW layout."""
    x = torch.zeros_like(u)
    y = torch.zeros_like(u)
    x[:, :-1, :] = u[:, 1:, :] - u[:, :-1, :]
    y[:, :, :-1] = u[:, :, 1:] - u[:, :, :-1]
    return x, y


def divergence(x, y):
    """Negative adjoint of gradient (terminal flux values are ignored)."""
    out = torch.zeros_like(x)
    out[:, :-1, :] += x[:, :-1, :]
    out[:, 1:, :] -= x[:, :-1, :]
    out[:, :, :-1] += y[:, :, :-1]
    out[:, :, 1:] -= y[:, :, :-1]
    return out


def symmetric_gradient(wx, wy):
    xx, xy = gradient(wx)
    yx, yy = gradient(wy)
    return xx, yy, .5 * (xy + yx)


def symmetric_divergence(qxx, qyy, qxy):
    """-E* for Frobenius tensor product xx*xx+yy*yy+2*xy*xy."""
    return divergence(qxx, qxy), divergence(qxy, qyy)


def joint_norm(x, y, z=None):
    sq = x.square() + y.square()
    if z is not None:
        sq = sq + 2. * z.square()
    return sq.sum(dim=0, keepdim=True).sqrt()


def _project(x, y, radius, z=None):
    # Same multiply-by-reciprocal operation as author kernels.
    norm_ratio = joint_norm(x, y, z) * (1. / radius)
    factor = norm_ratio.clamp_min(1.).reciprocal()
    if z is None:
        return x * factor, y * factor
    return x * factor, y * factor, z * factor


def _iterate(f, iterations):
    """Internal fixed-iteration routine; exposed only for synthetic references."""
    u, ub = f.clone(), f.clone()
    wx = torch.zeros_like(f)
    wy = torch.zeros_like(f)
    wbx, wby = wx.clone(), wy.clone()
    px, py = wx.clone(), wy.clone()
    qxx, qyy, qxy = wx.clone(), wy.clone(), wx.clone()
    last_u_change = torch.zeros((), dtype=f.dtype, device=f.device)
    last_w_change = last_u_change.clone()
    for k in range(iterations):
        tp, td = 1. / (k + 1), (k + 1) / 12.
        gx, gy = gradient(ub)
        px, py = _project(px + td * (gx - wbx),
                          py + td * (gy - wby), RULE["alpha1"])
        exx, eyy, exy = symmetric_gradient(wbx, wby)
        qxx, qyy, qxy = _project(qxx + td * exx, qyy + td * eyy,
                               RULE["alpha0"], qxy + td * exy)
        # Author norm=2 kernel: v=f+div(p); u=v+(u-v)/(1+tp).
        v = f + divergence(px, py)
        un = v + (u - v) * (1. / (1. + tp))
        dx, dy = symmetric_divergence(qxx, qyy, qxy)
        wxn = wx + tp * (px + dx)
        wyn = wy + tp * (py + dy)
        if k == iterations - 1:
            last_u_change = (un - u).abs().amax()
            last_w_change = torch.maximum((wxn - wx).abs().amax(),
                                          (wyn - wy).abs().amax())
        ub = 2. * un - u
        wbx, wby = 2. * wxn - wx, 2. * wyn - wy
        u, wx, wy = un, wxn, wyn
    return u, (wx, wy, px, py, qxx, qyy, qxy), last_u_change, last_w_change


def _diagnostics(f, u, state, iterations, du, dw):
    wx, wy, px, py, qxx, qyy, qxy = state
    gx, gy = gradient(u)
    exx, eyy, exy = symmetric_gradient(wx, wy)
    fidelity = .5 * (u - f).square().sum(dtype=torch.float64)
    first = joint_norm(gx - wx, gy - wy).sum(dtype=torch.float64)
    second = joint_norm(exx, eyy, exy).sum(dtype=torch.float64)
    energy = fidelity + RULE["alpha1"] * first + RULE["alpha0"] * second
    dp = divergence(px, py)
    dx, dy = symmetric_divergence(qxx, qyy, qxy)
    station_u = (u - f - dp).square().mean(dtype=torch.float64).sqrt()
    station_w = ((px + dx).square() + (py + dy).square()).mean(dtype=torch.float64).sqrt()
    scalars = torch.stack((energy, fidelity, first, second,
                          u.amin(), u.amax(), joint_norm(px, py).amax(),
                          joint_norm(qxx, qyy, qxy).amax(), station_u, station_w,
                          du, dw)).detach().cpu().tolist()
    if not all(float("-inf") < v < float("inf") for v in scalars):
        raise ValueError("TGV_NONFINITE_OUTPUT_OR_DIAGNOSTIC")
    if scalars[6] > .100002 or scalars[7] > .200002:
        raise ValueError("TGV_DUAL_BALL_PROJECTION_INVALID")
    return dict(
        iterations=iterations, true_objective=scalars[0],
        objective_definition="actual primal energy at (u,w); NOT inf_w evaluated exactly",
        fidelity=scalars[1], first_order_residual=scalars[2],
        symmetric_gradient_regularizer=scalars[3],
        range=scalars[4:6], dual_p_norm_max=scalars[6], dual_q_norm_max=scalars[7],
        stationarity_u_rms=scalars[8], stationarity_w_rms=scalars[9],
        last_u_change_max=scalars[10], last_w_change_max=scalars[11],
        relative_last_change=scalars[10] / max(abs(scalars[4]), abs(scalars[5]), 1e-12),
        under_zero_max=max(0., -scalars[4]), over_one_max=max(0., scalars[5] - 1.),
        out_of_0_1_count=int(((u < 0) | (u > 1)).sum()),
        p_constraint_violation=max(0., scalars[6] - .1),
        q_constraint_violation=max(0., scalars[7] - .2),
        max_abs_channel_mass_change=float((u-f).sum((1, 2), dtype=torch.float64).abs().amax()),
        convergence_certified=False,
        duality_gap=None,
        gap_unavailable_reason="unbounded auxiliary w needs exact p+div_E(q)=0 for finite dual certificate",
        clip_applied=False, source_shape=list(f.shape), dtype=str(f.dtype),
        device=str(f.device), GT_read=False, neural_forwards=0,
    )


@torch.no_grad()
def denoise(source, enabled=True):
    """Return new raw FP32 CHW tensor and diagnostics, never clip/normalize.

    All classes participate in a single joint projection. Splitting C is not
    equivalent. Values may overshoot [0,1]; caller must declare any clipping.
    Fixed 500 updates are author defaults, not a convergence claim.
    """
    if not isinstance(source, torch.Tensor) or source.ndim != 3:
        raise ValueError("TGV_REQUIRES_C_H_W_TENSOR")
    if source.dtype != torch.float32 or min(source.shape) < 1:
        raise ValueError("TGV_REQUIRES_NONEMPTY_FLOAT32")
    if not isinstance(enabled, bool):
        raise ValueError("TGV_ENABLED_MUST_BE_BOOL")
    if not bool(torch.isfinite(source).all()):
        raise ValueError("TGV_SOURCE_NONFINITE")
    if float(source.amin()) < 0 or float(source.amax()) > 1:
        raise ValueError("TGV_SOURCE_REQUIRES_UNNORMALIZED_0_1_RESPONSES")
    if not enabled:
        return source.clone(), dict(enabled=False, iterations=0, disabled_exact=True,
                                    range=[float(source.amin()), float(source.amax())],
                                    clip_applied=False, GT_read=False, neural_forwards=0)
    with torch.autocast(device_type=source.device.type, enabled=False):
        result, state, du, dw = _iterate(source, RULE["maxiter"])
        info = _diagnostics(source, result, state, RULE["maxiter"], du, dw)
    info["enabled"] = True
    return result, info
