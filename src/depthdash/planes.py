"""Planar regions of the ground-truth depth (for the plane-deviation metric).

Sequential RANSAC on the GT point cloud of one frame (CPU, seeded, deterministic):
  1. back-project the valid GT pixels with GT <= max_range_m;
  2. repeat up to max_planes times on the not yet assigned points: score `iters` random
     3-point planes on a random subsample (inlier = point-plane distance < thresh_m), take
     the best, refit it by SVD on its inliers among all remaining points, assign those inliers;
     stop when fewer than min_pixels inliers are found;
  3. keep a region if it has >= min_pixels pixels and its median range is <= near_m.
Returns [(mask [H,W] bool, centroid [3], unit normal [3]), ...] as numpy arrays.

The thresholds follow the original homework settings (<= 10 m, at most 4 planes, 5 cm inlier
threshold, 1500-pixel minimum). The random sampling is an independent implementation, so the
planes are not bit-identical to the ones behind the shipped plane_dev_m column (see README).
"""
from __future__ import annotations

import torch

from .metrics import eval_mask, pixel_rays


def _plane_from_points(p: torch.Tensor):
    c = p.mean(0)
    _, _, vh = torch.linalg.svd(p - c, full_matrices=False)
    n = vh[-1] / vh[-1].norm().clamp_min(1e-12)
    return c, n


def extract_planes(gt, valid, K, seed: int, max_range_m: float = 30.0, thresh_m: float = 0.05,
                   min_pixels: int = 1500, max_planes: int = 4, iters: int = 300, subsample: int = 20000,
                   near_m: float = 10.0):
    gt, valid, K = gt.cpu().double(), valid.cpu(), K.cpu().double()
    H, W = gt.shape
    E = eval_mask(gt, valid) & (gt <= max_range_m)
    pts_all = gt.flatten().unsqueeze(-1) * pixel_rays(K, H, W)
    remaining = E.flatten().nonzero().squeeze(1)
    g = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(max_planes):
        if remaining.numel() < min_pixels:
            break
        P = pts_all[remaining]
        sub = P[torch.randperm(P.shape[0], generator=g)[:subsample]]
        tri = sub[torch.randint(0, sub.shape[0], (iters, 3), generator=g)]
        n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norm = n.norm(dim=1)
        ok = norm > 1e-9
        if not bool(ok.any()):
            break
        n = n[ok] / norm[ok, None]
        d = (n * tri[ok, 0]).sum(1)
        score = ((sub @ n.T - d).abs() < thresh_m).sum(0)
        best = int(score.argmax())
        inl = (P @ n[best] - d[best]).abs() < thresh_m
        if int(inl.sum()) < min_pixels:
            break
        c, nn = _plane_from_points(P[inl])
        inl = (P @ nn - (c * nn).sum()).abs() < thresh_m
        if int(inl.sum()) < min_pixels:
            break
        idx = remaining[inl]
        remaining = remaining[~inl]
        reg = pts_all[idx]
        if float(reg.norm(dim=1).median()) > near_m:
            continue
        c, nn = _plane_from_points(reg)
        mask = torch.zeros(H * W, dtype=torch.bool)
        mask[idx] = True
        out.append((mask.reshape(H, W).numpy(), c.numpy(), nn.numpy()))
    return out
