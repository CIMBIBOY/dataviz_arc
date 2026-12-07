"""Per-frame depth metrics.

Every metric is computed on the evaluation mask E = valid GT & MIN_EVAL_DEPTH < GT <= MAX_EVAL_DEPTH,
always on the FULL valid GT of the frame (a sparse sensor only feeds the alignment, never the score).

  AbsRel          mean |z - g| / g over E
  delta1          share of E where max(z/g, g/z) < 1.25
  absrel_<lo>_<hi>m  AbsRel inside a GT depth band (NaN if the band has < 200 pixels)
  absrel_r<i><j>  AbsRel inside cell (i, j) of a 3 x 3 image grid (NaN if < 500 pixels)
  plane_dev_m     median over the GT planes of the RMS distance of the predicted 3D points of the
                  plane's pixels to the GT plane (NaN if the frame has no plane, see planes.py)
A pixel AbsRel histogram (bin edges ERR_EDGES) is returned as well, for the distribution plots.
"""
from __future__ import annotations

import numpy as np
import torch

from .constants import MAX_EVAL_DEPTH, MIN_EVAL_DEPTH

BANDS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, MAX_EVAL_DEPTH)]
BAND_COLUMNS = [f"absrel_{int(lo)}_{int(hi)}m" for lo, hi in BANDS]
REGION_COLUMNS = [f"absrel_r{r}{c}" for r in range(3) for c in range(3)]
METRIC_COLUMNS = ["absrel", "delta1", "plane_dev_m"] + BAND_COLUMNS + REGION_COLUMNS
ERR_EDGES = np.concatenate([[0.0], np.geomspace(0.005, 5.0, 60)])
MIN_BAND_PIXELS, MIN_REGION_PIXELS = 200, 500


def pixel_rays(K: torch.Tensor, H: int, W: int, dtype=torch.float64) -> torch.Tensor:
    """[H*W, 3] back-projection directions with unit z: ((u - cx) / fx, (v - cy) / fy, 1), u, v = pixel index."""
    v, u = torch.meshgrid(torch.arange(H, dtype=dtype, device=K.device), torch.arange(W, dtype=dtype, device=K.device), indexing="ij")
    K = K.to(dtype)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return torch.stack([x, y, torch.ones_like(x)], -1).reshape(-1, 3)


def eval_mask(gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return valid & (gt > MIN_EVAL_DEPTH) & (gt <= MAX_EVAL_DEPTH)


class FrameEvaluator:
    """Constants of one frame shared by every row of that frame (all on `device`, float64)."""

    def __init__(self, gt, valid, K, planes, device):
        g = gt.to(device).double()
        self.device = device
        self.H, self.W = g.shape
        self.E = eval_mask(g, valid.to(device))
        self.g = g.clamp_min(1e-6)
        self.rays = pixel_rays(K.to(device), self.H, self.W)
        self.nE = self.E.double().sum()
        rows, mins = [], []
        for lo, hi in BANDS:
            rows.append((self.E & (self.g > lo) & (self.g <= hi)).double().flatten())
            mins.append(MIN_BAND_PIXELS)
        H, W = self.H, self.W
        for r in range(3):
            for c in range(3):
                m = torch.zeros(H, W, dtype=torch.bool, device=device)
                m[r * H // 3:(r + 1) * H // 3, c * W // 3:(c + 1) * W // 3] = True
                rows.append((m & self.E).double().flatten())
                mins.append(MIN_REGION_PIXELS)
        self.M = torch.stack(rows)
        self.cnt = self.M.sum(1)
        self.ok = self.cnt >= torch.tensor(mins, device=device, dtype=torch.float64)
        if planes:
            self.plane_masks = torch.stack([torch.as_tensor(p[0]).to(device).double().flatten() for p in planes])
            centroids = torch.stack([torch.as_tensor(p[1]).to(device).double() for p in planes])
            self.normals = torch.stack([torch.as_tensor(p[2]).to(device).double() for p in planes])
            self.plane_cnt = self.plane_masks.sum(1)
            self.plane_offset = (centroids * self.normals).sum(1)
        else:
            self.plane_masks = None
        self.gt_median = torch.median(self.g[self.E])
        self.edges = torch.tensor(ERR_EDGES, device=device, dtype=torch.float64)

    def error_map(self, z):
        return (z.clamp_min(1e-3) - self.g).abs() / self.g

    def evaluate(self, z):
        """z [H,W] float64 depth -> (metrics [17] in METRIC_COLUMNS order, pixel AbsRel histogram)."""
        zz = z.clamp_min(1e-3)
        err = (zz - self.g).abs() / self.g
        ratio = torch.maximum(zz / self.g, self.g / zz)
        Ef = self.E.double()
        absrel = (err * Ef).sum() / self.nE
        d1 = ((ratio < 1.25).double() * Ef).sum() / self.nE
        cells = (self.M @ err.flatten()) / self.cnt.clamp_min(1)
        cells = torch.where(self.ok, cells, torch.full_like(cells, float("nan")))
        if self.plane_masks is not None:
            pts = zz.flatten().unsqueeze(-1) * self.rays
            dist = pts @ self.normals.T - self.plane_offset
            rms = ((dist ** 2) * self.plane_masks.T).sum(0).div(self.plane_cnt).sqrt()
            plane = torch.quantile(rms, 0.5)
        else:
            plane = torch.full_like(absrel, float("nan"))
        vec = torch.cat([torch.stack([absrel, d1, plane]), cells])
        hist = torch.bincount(torch.bucketize(err[self.E], self.edges), minlength=len(self.edges) + 1)
        return vec, hist
