"""Question 6: MapAnything on multi-view windows, with and without the ground-truth camera poses.

Windows: V in {1, 2, 4, 8} consecutive entries of the fixed frame list (the list is itself an even
subsample, so neighbours are ~6 dataset frames apart); the same windows for every setting; the
reference view is the first frame of the window. Only the TartanGround sequences have GT poses.

Per window and setting the row holds:
  AbsRel, delta1, plane_dev_m   reference-view depth, oracle median scale, same mask and metrics as the main table
  AbsRel_raw                    the same without alignment
  map_acc_m / map_comp_m        map accuracy (predicted point -> nearest GT point) and completeness (GT -> predicted),
                                mean distance, capped at 5 m, on 1500 random valid pixels per view (same pixels for
                                prediction and GT; reference-view median scale applied to the prediction)
  map_f10                       F-score of the two at a 10 cm threshold
  wall_s, peak_gpu_mib          time of the call (CUDA-synchronised; one warm-up call per setting excluded) and
                                torch peak GPU memory
Without poses, the predicted map is MapAnything's own pts3d output (expressed in the frame of the first view);
with poses, the predicted depths are back-projected with the known K and the GT relative poses.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .align import apply_depth, fit_depth_median
from .constants import MAX_EVAL_DEPTH, MIN_EVAL_DEPTH
from .metrics import FrameEvaluator, pixel_rays
from .models import mapanything_views

WINDOW_SIZES = (1, 2, 4, 8)
MAP_PIXELS = 1500
MAP_CAP_M = 5.0


def window_starts(n_per_seq: int, n_windows: int, vmax: int = max(WINDOW_SIZES)):
    return [int(round(k * (n_per_seq - vmax) / max(n_windows - 1, 1))) for k in range(n_windows)]


def fuse(depth, K, T, idx):
    """depth [N,H,W], K [N,3,3], T [N,4,4] (reference <- view), idx: list of flat pixel ids per view -> points [M,3]."""
    out = []
    for v in range(depth.shape[0]):
        H, W = depth[v].shape
        d = depth[v].flatten()[idx[v]]
        p = d[:, None] * pixel_rays(K[v], H, W, dtype=depth.dtype)[idx[v]]
        p = torch.where(torch.isfinite(d)[:, None], p, torch.full_like(p, float("nan")))
        out.append(p @ T[v, :3, :3].T.to(p.dtype) + T[v, :3, 3].to(p.dtype))
    return torch.cat(out)


def _nearest_distance(a, b, chunk=4096):
    return torch.cat([torch.cdist(a[i:i + chunk], b).min(1).values for i in range(0, a.shape[0], chunk)])


def map_metrics(pred, gt, cap=MAP_CAP_M):
    p = pred[torch.isfinite(pred).all(1)]
    if p.shape[0] < 100:
        return dict(acc=np.nan, comp=np.nan, f10=np.nan)
    da = _nearest_distance(p, gt).clamp(max=cap)
    dc = _nearest_distance(gt, p).clamp(max=cap)
    P, R = float((da < 0.10).float().mean()), float((dc < 0.10).float().mean())
    return dict(acc=float(da.mean()), comp=float(dc.mean()), f10=0.0 if P + R == 0 else 2 * P * R / (P + R))


def _sample_pixels(valid, n, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for v in range(valid.shape[0]):
        ok = valid[v].flatten().nonzero().squeeze(1).cpu()
        out.append(ok[torch.randperm(ok.numel(), generator=g)[:n]].to(device))
    return out


@torch.no_grad()
def run_window(model, im, gt, vm, K, c2w, planes_ref, device, warmed: set, keep_cloud: bool = False):
    """One window (tensors with a leading view axis of length max(WINDOW_SIZES)) -> (rows, cloud dict)."""
    T = torch.linalg.inv(c2w[0])[None] @ c2w                    # poses relative to the first view
    ev = FrameEvaluator(gt[0].cpu(), vm[0].cpu(), K[0].cpu(), planes_ref, device)
    valid = vm & (gt > MIN_EVAL_DEPTH) & (gt <= MAX_EVAL_DEPTH)
    rows, cloud = [], {}
    for V in WINDOW_SIZES:
        for pose in ((0,) if V == 1 else (0, 1)):
            views = [dict(im=im[v:v + 1], K=K[v:v + 1], pose=(T[v][None] if pose else None)) for v in range(V)]
            if (V, pose) not in warmed:
                mapanything_views(model, views)
                warmed.add((V, pose))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            zs, _conf, pts = mapanything_views(model, views)
            torch.cuda.synchronize()
            dt = time.time() - t
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            z = zs[0][0].double()
            ab = fit_depth_median(z[ev.E], ev.g[ev.E])
            vec, _ = ev.evaluate(apply_depth(z, ab)[0])
            vraw, _ = ev.evaluate(z)
            vec, vraw = vec.cpu().numpy(), vraw.cpu().numpy()
            idx = _sample_pixels(valid[:V], MAP_PIXELS, 11, device)
            s = float(ab[0])
            if pose:
                pmap = fuse(torch.stack([zz[0] for zz in zs]) * s, K[:V], T[:V], idx)
            else:
                pmap = torch.cat([pts[v][0].reshape(-1, 3)[idx[v]] for v in range(V)]) * s
            gmap = fuse(gt[:V], K[:V], T[:V], idx)
            mm = map_metrics(pmap.float(), gmap.float())
            rows.append(dict(V=V, poses=pose, AbsRel=vec[0], delta1=vec[1], plane_dev_m=vec[2], AbsRel_raw=float(vraw[0]),
                             wall_s=dt, peak_gpu_mib=peak, scale=s, map_acc_m=mm["acc"], map_comp_m=mm["comp"], map_f10=mm["f10"]))
            if keep_cloud and V == max(WINDOW_SIZES):
                idc = _sample_pixels(valid[:V], MAP_PIXELS, 7, device)
                if pose:
                    cloud["pose"] = fuse(torch.stack([zz[0] for zz in zs]), K[:V], T[:V], idc).cpu().numpy().astype(np.float16)
                    cloud["gt"] = fuse(gt[:V], K[:V], T[:V], idc).cpu().numpy().astype(np.float16)
                    cloud["view"] = np.concatenate([np.full(len(i), v) for v, i in enumerate(idc)]).astype(np.int8)
                else:
                    cloud["free"] = torch.cat([pts[v][0].reshape(-1, 3)[idc[v]] for v in range(V)]).cpu().numpy().astype(np.float16)
    return rows, cloud
