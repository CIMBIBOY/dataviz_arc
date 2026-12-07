"""Per-frame alignments of a model output to metric depth.

Relative models (DA2) predict an affine-invariant disparity d. The fits work in disparity space,
target t = 1 / GT depth:
  fit_disp_affine_ls    closed-form least squares  a*d + b ~ t          (MiDaS-style)
  fit_disp_scale_only   least squares              a*d     ~ t
  fit_disp_huber        Huber-IRLS on a*d + b ~ t, started from least squares
Metric models (MoGe-2, MapAnything) predict depth z in metres; one scale factor s is fitted:
  fit_depth_median      s = median(GT) / median(z)
  fit_depth_huber_scale Huber-IRLS on s*z ~ GT, started from the median ratio

Huber-IRLS: residual scale sigma = 1.4826 * MAD, threshold c = 1.345 * sigma, 3 iterations.
Every function returns (a, b) as 0-d tensors (b = 0 for scale-only fits), computed in the dtype
of the inputs (float64 in the pipeline). torch.median returns the lower middle element for even
counts; this convention is kept because the shipped results were computed with it.
"""
from __future__ import annotations

import torch

from .constants import DISP_FLOOR, HUBER_ITERS, HUBER_K, MAD_TO_SIGMA


def _weighted_affine_ls(d, t, w=None):
    w = torch.ones_like(d) if w is None else w
    sw = w.sum()
    md, mt = (w * d).sum() / sw, (w * t).sum() / sw
    var = (w * (d - md) ** 2).sum()
    nan = torch.full_like(var, float("nan"))
    a = torch.where(var > 1e-18, (w * (d - md) * (t - mt)).sum() / var.clamp_min(1e-18), nan)
    return a, mt - a * md


def _huber_weights(res):
    sigma = MAD_TO_SIGMA * (res - res.median()).abs().median() + 1e-12
    c = HUBER_K * sigma
    return torch.where(res.abs() <= c, torch.ones_like(res), c / res.abs().clamp_min(1e-12))


def fit_disp_affine_ls(d, t):
    return _weighted_affine_ls(d, t)


def fit_disp_scale_only(d, t):
    den = (d * d).sum()
    return (d * t).sum() / den.clamp_min(1e-18), torch.zeros_like(den)


def fit_disp_huber(d, t, iters: int = HUBER_ITERS):
    a, b = _weighted_affine_ls(d, t)
    for _ in range(iters):
        a, b = _weighted_affine_ls(d, t, _huber_weights(a * d + b - t))
    return a, b


def fit_depth_median(z, g):
    return torch.median(g) / torch.median(z).clamp_min(1e-9), torch.zeros((), dtype=z.dtype, device=z.device)


def fit_depth_huber_scale(z, g, iters: int = HUBER_ITERS):
    s = torch.median(g) / torch.median(z).clamp_min(1e-9)
    for _ in range(iters):
        w = _huber_weights(s * z - g)
        s = (w * z * g).sum() / (w * z * z).sum().clamp_min(1e-18)
    return s, torch.zeros_like(s)


def apply_disp(pred, ab):
    """Disparity fit -> (depth, floored-pixel mask)."""
    d = pred * ab[0] + ab[1]
    return 1.0 / d.clamp_min(DISP_FLOOR), (d < DISP_FLOOR)


def apply_depth(pred, ab):
    """Depth scale fit -> (depth, all-False mask)."""
    return pred * ab[0], torch.zeros_like(pred, dtype=torch.bool)
