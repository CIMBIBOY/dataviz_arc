"""The five depth models, through their public code and public weights only.

  da2_small / da2_large    Depth Anything V2, official code (github.com/DepthAnything/Depth-Anything-V2,
                           package `depth_anything_v2`; point DEPTHDASH_DA2_REPO at a clone),
                           weights depth-anything/Depth-Anything-V2-{Small,Large}
  moge2_small / moge2_large MoGe-2, public package `moge` (github.com/microsoft/MoGe),
                           weights Ruicheng/moge-2-{vits,vitl}-normal
  mapanything_apache       MapAnything, public package `mapanything` (github.com/facebookresearch/map-anything),
                           weights facebook/map-anything-apache

Common contract: load_model(name) -> fn(im, K) -> (pred [B,H,W], conf [B,H,W] or None)
  im  [B,3,336,448] float32, ImageNet-normalised RGB (the 4:3 centre crop of data.py)
  K   [B,3,3] intrinsics of that crop
  pred: DA2 = raw affine-invariant disparity; all others = metric z-depth in metres, at 336x448.

Per-model settings (identical to the ones behind the shipped results):
  DA2         fp32 forward at 336x448 (both sides are multiples of the 14-pixel patch).
  MoGe-2      infer() on the [0,1] RGB with the known horizontal FoV from K, apply_mask=False,
              other arguments at their defaults (resolution_level=9, fp16). Its mask output is a validity
              mask, not a confidence, so conf = None.
  MapAnything image resized bicubically to 518x392 (W x H), K rescaled per axis, data_norm_type "dinov2"
              (== ImageNet normalisation), bf16 autocast, memory-efficient inference, all output masks off;
              the documented depth_z output and the confidence are resized bilinearly back to 336x448.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

from .constants import H, W

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

HF_WEIGHTS = {
    "da2_small": ("depth-anything/Depth-Anything-V2-Small", "depth_anything_v2_vits.pth"),
    "da2_large": ("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth"),
    "moge2_small": ("Ruicheng/moge-2-vits-normal", None),
    "moge2_large": ("Ruicheng/moge-2-vitl-normal", None),
    "mapanything_apache": ("facebook/map-anything-apache", None),
}
DA2_CONFIGS = {
    "da2_small": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384]),
    "da2_large": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
}
MAPANYTHING_HW = (392, 518)


def denormalize(im: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised -> [0,1] RGB."""
    return (im * IMAGENET_STD.to(im.device) + IMAGENET_MEAN.to(im.device)).clamp(0, 1)


def normalize(rgb01: torch.Tensor) -> torch.Tensor:
    return (rgb01 - IMAGENET_MEAN.to(rgb01.device)) / IMAGENET_STD.to(rgb01.device)


def fov_x_deg(K: torch.Tensor, width: int) -> torch.Tensor:
    return torch.rad2deg(2.0 * torch.atan((width / 2.0) / K[:, 0, 0]))


def _load_da2(name, device):
    repo_dir = os.environ.get("DEPTHDASH_DA2_REPO")       # a clone of the official repository (it is not a pip package)
    if repo_dir and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from depth_anything_v2.dpt import DepthAnythingV2
    from huggingface_hub import hf_hub_download
    repo, fname = HF_WEIGHTS[name]
    m = DepthAnythingV2(**DA2_CONFIGS[name])
    m.load_state_dict(torch.load(hf_hub_download(repo, fname), map_location="cpu"))
    m = m.to(device).eval()

    @torch.no_grad()
    def fn(im, K):
        return m(im).float(), None
    return fn


def _load_moge2(name, device):
    from moge.model.v2 import MoGeModel
    m = MoGeModel.from_pretrained(HF_WEIGHTS[name][0]).to(device).eval()

    @torch.no_grad()
    def fn(im, K):
        out = m.infer(denormalize(im), fov_x=fov_x_deg(K, im.shape[-1]).to(im.device), apply_mask=False)
        return out["depth"].float(), None
    return fn


def load_mapanything(device):
    from mapanything.models import MapAnything
    return MapAnything.from_pretrained(HF_WEIGHTS["mapanything_apache"][0]).to(device).eval()


@torch.no_grad()
def mapanything_views(model, views, out_hw=(H, W)):
    """Run MapAnything on a list of views at its 518x392 setting.
    views: list of dict(im [B,3,h,w] ImageNet-normalised, K [B,3,3], pose [B,4,4] cam-to-world (OpenCV axes) or None).
    -> (depth list [B,h,w], conf list [B,h,w], pts3d list [B,h,w,3]); everything resized back to out_hw."""
    Ht, Wt = MAPANYTHING_HW
    h, w = views[0]["im"].shape[-2:]
    inputs = []
    for v in views:
        K2 = v["K"].clone().float()
        K2[:, 0, :] *= Wt / w
        K2[:, 1, :] *= Ht / h
        d = {"img": F.interpolate(v["im"].float(), size=(Ht, Wt), mode="bicubic", align_corners=False),
             "intrinsics": K2, "data_norm_type": ["dinov2"] * v["im"].shape[0]}
        if v.get("pose") is not None:
            d["camera_poses"] = v["pose"]
        inputs.append(d)
    outs = model.infer(inputs, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=False,
                       mask_edges=False, apply_confidence_mask=False, use_multiview_confidence=False)

    def back(x):
        return F.interpolate(x[:, None].float(), size=out_hw, mode="bilinear", align_corners=False)[:, 0]
    depth = [back(o["depth_z"].squeeze(-1)) for o in outs]
    conf = [back(o["conf"].squeeze(-1) if o["conf"].dim() == 4 else o["conf"]) for o in outs]
    pts = [F.interpolate(o["pts3d"].float().permute(0, 3, 1, 2), size=out_hw, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
           for o in outs]
    return depth, conf, pts


def _load_mapanything_single(device):
    m = load_mapanything(device)

    def fn(im, K):
        depth, conf, _ = mapanything_views(m, [dict(im=im, K=K)])
        return depth[0], conf[0]
    return fn


def load_model(name: str, device: str = "cuda"):
    if name in DA2_CONFIGS:
        return _load_da2(name, device)
    if name.startswith("moge2"):
        return _load_moge2(name, device)
    if name == "mapanything_apache":
        return _load_mapanything_single(device)
    raise ValueError(f"unknown model {name!r}")
