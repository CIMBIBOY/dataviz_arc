"""Simulated sparse depth sensors.

A sensor turns a ground-truth depth map into a sparse set of measurements (mask S, values D),
as a real robot sensor would deliver them. The samples are deterministic per frame: the random
generator is seeded with 20000 + frame index, so every model sees the same points.

Patterns (parameters in constants.CONDITIONS):
  random  uniformly drawn valid pixels at a given density (10 % or 1 %)
  beams   LiDAR-like: 16 horizontal scan lines, every 2nd pixel, 2 % multiplicative noise,
          10 % dropout, 5 % outliers (value multiplied by a factor in [0.3, 3.0])
  tof     ToF-like multi-zone sensor: 8 x 8 zones, one median range per zone at the zone centre,
          zones with < 20 % valid pixels are empty, range limited to 4 m, 5 % noise
"""
from __future__ import annotations

import torch


def make_sensor(spec: dict, gt: torch.Tensor, valid: torch.Tensor, frame_index: int):
    """-> (S [H,W] bool, D [H,W] float) on the device of `gt`. Computed on the CPU."""
    H, W = gt.shape
    g = torch.Generator(device="cpu")
    g.manual_seed(20_000 + int(frame_index))
    gtc, vc = gt.cpu().float(), valid.cpu()
    S = torch.zeros(H, W, dtype=torch.bool)
    D = torch.zeros(H, W)
    if spec["pattern"] == "random":
        flat = vc.flatten().nonzero().squeeze(1)
        n = max(1, int(round(spec["density"] * flat.numel())))
        S.view(-1)[flat[torch.randperm(flat.numel(), generator=g)[:n]]] = True
        D = gtc * S
    elif spec["pattern"] == "beams":
        for i in range(spec["beams"]):
            S[int(round((i + 0.5) * H / spec["beams"])), :: spec["step"]] = True
        S &= vc
        D = gtc * S
    elif spec["pattern"] == "tof":
        z = spec["zones"]
        zh, zw = H // z, W // z

        def blocks(t):
            return t[: z * zh, : z * zw].reshape(z, zh, z, zw).permute(0, 2, 1, 3).reshape(z * z, zh * zw)

        gv, vv = blocks(gtc), blocks(vc)
        med = torch.where(vv, gv, torch.full_like(gv, float("nan"))).nanmedian(dim=1).values
        enough = vv.float().mean(1) >= 0.2
        for zi in range(z * z):
            if enough[zi] and torch.isfinite(med[zi]):
                cy, cx = (zi // z) * zh + zh // 2, (zi % z) * zw + zw // 2
                S[cy, cx] = True
                D[cy, cx] = med[zi]
    else:
        raise ValueError(f"unknown sensor pattern {spec['pattern']!r}")
    if "max_range" in spec:
        S &= D <= spec["max_range"]
    if spec.get("drop", 0) > 0:
        S &= torch.rand(H, W, generator=g) >= spec["drop"]
    D = D * S
    if spec.get("noise", 0) > 0:
        D = D * (1 + spec["noise"] * torch.randn(H, W, generator=g)).clamp(0.5, 1.5)
    if spec.get("outliers", 0) > 0:
        o = S & (torch.rand(H, W, generator=g) < spec["outliers"])
        D = torch.where(o, D * (0.3 + 2.7 * torch.rand(H, W, generator=g)), D)
    S &= D > 0.1
    return S.to(gt.device), (D * S).to(gt.device)
