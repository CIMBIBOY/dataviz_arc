"""Loaders for the public raw formats of the two datasets.

Every loader returns `Frame` objects at the evaluation resolution 336 x 448 (H x W):
  rgb    uint8 [H,W,3]
  depth  float32 [H,W] metres, 0 where invalid
  valid  bool [H,W]
  K      float32 [3,3] intrinsics of the returned crop
  c2w    float32 [4,4] camera-to-world pose, OpenCV camera axes (x right, y down, z forward), or None

TartanGround (https://tartanair.org/tartanground.html), raw layout of one trajectory:
  <root>/<Environment>/<Data_omni>/<Pxxxx>/image_lcam_front/<nnnnnn>_lcam_front.png   RGB, 640 x 640
  <root>/<Environment>/<Data_omni>/<Pxxxx>/depth_lcam_front/<nnnnnn>_lcam_front_depth.png
      depth as float32 metres packed into the 4 bytes of an RGBA PNG
  <root>/<Environment>/<Data_omni>/<Pxxxx>/pose_lcam_front.txt   one line per frame: x y z qx qy qz qw
      (camera-to-world in the NED convention: x forward, y right, z down)
  Pinhole, 90 deg FoV: fx = fy = cx = cy = 320 at 640 x 640.
  Processing: resize to 448 x 448 (RGB: PIL Lanczos; depth: nearest), 4:3 centre crop -> 448 x 336
  (K: f = 224, cx = 224, cy = 168); valid = finite & 0.1 <= depth <= 100 m (0 = sky / no geometry).

CitrusFarm (https://github.com/UCR-Robotics/Citrus-Farm-Dataset), raw ROS1 bags of the ZED2i camera
  (<root>/<run>/zed_*.bag), read with the pure-Python `rosbags` package. Topics:
    /zed2i/zed_node/depth/depth_registered    32FC1, metres (the ZED SDK stereo depth = pseudo-GT)
    /zed2i/zed_node/left/image_rect_color     bgra8
    /zed2i/zed_node/confidence/confidence_map 32FC1 (lower = more confident)
    /zed2i/zed_node/depth/camera_info
  Processing per depth message (in bag order): nearest RGB / confidence within 50 ms (else skipped);
  4:3 centre crop 1280x720 -> 960x720; resize to 448 x 336 (RGB: cv2 INTER_AREA; depth and confidence:
  nearest); frames with mean grey value < 40 are skipped; valid = finite & 0.35 < depth <= 19.9 m &
  confidence <= 50; frames with < 10 % valid pixels are skipped. The frame index of a bag counts the
  kept frames only.

Preprocessed copy. The shipped results were computed from a preprocessed copy of the same raw data in
which the RGB frames were stored as JPEG (quality 95): CitrusFarm once, after the resize; TartanGround
twice, at 640 x 640 and again after the resize. `jpeg_quality=95` (the default) applies the same JPEG
round trips, so the model inputs follow the ones behind data/; pass None for the plain raw images.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np

from .constants import H, W


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    c2w: Optional[np.ndarray] = None


def _jpeg_roundtrip(rgb: np.ndarray, quality: Optional[int]) -> np.ndarray:
    if quality is None:
        return rgb
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def _quat_to_rot(qx, qy, qz, qw) -> np.ndarray:
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# OpenCV camera axes expressed in the NED body axes: x_cv = right = y_ned, y_cv = down = z_ned, z_cv = forward = x_ned
NED_FROM_OPENCV = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def decode_tartan_depth(path: str) -> np.ndarray:
    """TartanAir/TartanGround depth PNG (RGBA bytes of a float32) -> float32 metres."""
    import cv2
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"not a 4-channel depth PNG: {path}")
    return np.ascontiguousarray(rgba).view("<f4").squeeze(-1).copy()


class TartanGroundTrajectory:
    """One raw TartanGround trajectory, e.g. TartanGroundTrajectory(root, "Ruins", "P0005")."""

    RAW_SIZE, RESIZED = 640, 448
    MIN_DEPTH, MAX_DEPTH = 0.1, 100.0

    def __init__(self, root: str, environment: str, trajectory: str, modality: str = "Data_omni",
                 camera: str = "lcam_front", jpeg_quality: Optional[int] = 95):
        self.dir = os.path.join(root, environment, modality, trajectory)
        self.camera, self.jpeg_quality = camera, jpeg_quality
        img_dir = os.path.join(self.dir, f"image_{camera}")
        self.stems = sorted(f[: -len(f"_{camera}.png")] for f in os.listdir(img_dir) if f.endswith(f"_{camera}.png"))
        pose_file = os.path.join(self.dir, f"pose_{camera}.txt")
        self.poses = np.loadtxt(pose_file).reshape(-1, 7) if os.path.exists(pose_file) else None
        s = self.RESIZED / self.RAW_SIZE
        top = (self.RESIZED - H) // 2
        self.top = top
        self.K = np.array([[320.0 * s, 0, 320.0 * s], [0, 320.0 * s, 320.0 * s - top], [0, 0, 1]], np.float32)

    def __len__(self) -> int:
        return len(self.stems)

    def c2w(self, i: int) -> Optional[np.ndarray]:
        if self.poses is None:
            return None
        x, y, z, qx, qy, qz, qw = self.poses[i]
        T = np.eye(4)
        T[:3, :3] = _quat_to_rot(qx, qy, qz, qw) @ NED_FROM_OPENCV
        T[:3, 3] = (x, y, z)
        return T.astype(np.float32)

    def __getitem__(self, i: int) -> Frame:
        import torch
        import torch.nn.functional as F
        from PIL import Image
        stem, cam, R, top = self.stems[i], self.camera, self.RESIZED, self.top
        img = np.array(Image.open(os.path.join(self.dir, f"image_{cam}", f"{stem}_{cam}.png")).convert("RGB"))
        img = Image.fromarray(_jpeg_roundtrip(img, self.jpeg_quality))
        rgb = _jpeg_roundtrip(np.array(img.resize((R, R), Image.LANCZOS)), self.jpeg_quality)
        d = decode_tartan_depth(os.path.join(self.dir, f"depth_{cam}", f"{stem}_{cam}_depth.png"))
        d = F.interpolate(torch.from_numpy(d)[None, None], size=(R, R), mode="nearest")[0, 0].numpy()
        rgb, d = rgb[top:top + H, :W], d[top:top + H, :W]
        valid = np.isfinite(d) & (d >= self.MIN_DEPTH) & (d <= self.MAX_DEPTH)
        return Frame(rgb=rgb, depth=np.where(valid, d, 0.0).astype(np.float32), valid=valid, K=self.K.copy(), c2w=self.c2w(i))


class CitrusFarmBag:
    """Frames of one raw CitrusFarm ZED bag (see the module docstring for the processing)."""

    DEPTH_TOPIC = "/zed2i/zed_node/depth/depth_registered"
    RGB_TOPIC = "/zed2i/zed_node/left/image_rect_color"
    CONF_TOPIC = "/zed2i/zed_node/confidence/confidence_map"
    INFO_TOPIC = "/zed2i/zed_node/depth/camera_info"
    NATIVE_W, NATIVE_H = 1280, 720
    MIN_DEPTH, MAX_DEPTH, MAX_CONF = 0.35, 19.9, 50.0
    DARK_GREY, MIN_COVERAGE, SYNC_TOL_S = 40.0, 0.10, 0.05

    def __init__(self, bag_path: str, jpeg_quality: Optional[int] = 95):
        self.path, self.jpeg_quality = bag_path, jpeg_quality
        self.crop_w = self.NATIVE_H * W // H                   # 960
        self.x0 = (self.NATIVE_W - self.crop_w) // 2           # 160
        self.scale = W / self.crop_w

    @staticmethod
    def _nearest(t, times, tol):
        if len(times) == 0:
            return None
        k = int(np.searchsorted(times, t))
        cand = [c for c in (k - 1, k) if 0 <= c < len(times)]
        best = min(cand, key=lambda c: abs(times[c] - t))
        return best if abs(times[best] - t) <= tol else None

    def frames(self) -> Iterator[Frame]:
        """Kept frames in bag order. Two passes over the bag (timestamps, then data), so that only the
        messages still waiting for their partner are held in memory."""
        import cv2
        from pathlib import Path
        from rosbags.highlevel import AnyReader
        topics = (self.DEPTH_TOPIC, self.RGB_TOPIC, self.CONF_TOPIC)
        with AnyReader([Path(self.path)]) as reader:
            conns = [c for c in reader.connections if c.topic in topics]
            info = [c for c in reader.connections if c.topic == self.INFO_TOPIC]
            K_native = None
            for conn, _ts, raw in reader.messages(connections=info):
                K_native = np.array(reader.deserialize(raw, conn.msgtype).K, np.float64).reshape(3, 3)
                break
            if K_native is None:
                raise ValueError(f"{self.path}: no camera_info")
            times = {t: [] for t in topics}
            for conn, ts, _raw in reader.messages(connections=conns):
                times[conn.topic].append(ts / 1e9)
            times = {k: np.array(v) for k, v in times.items()}
            match = [(self._nearest(t, times[self.RGB_TOPIC], self.SYNC_TOL_S), self._nearest(t, times[self.CONF_TOPIC], self.SYNC_TOL_S))
                     for t in times[self.DEPTH_TOPIC]]
            need = {self.RGB_TOPIC: {m[0] for m in match if m[0] is not None},
                    self.CONF_TOPIC: {m[1] for m in match if m[0] is not None and m[1] is not None}}
            K = np.array([[K_native[0, 0] * self.scale, 0, (K_native[0, 2] - self.x0) * self.scale],
                          [0, K_native[1, 1] * self.scale, K_native[1, 2] * self.scale], [0, 0, 1]], np.float32)
            cache = {self.DEPTH_TOPIC: {}, self.RGB_TOPIC: {}, self.CONF_TOPIC: {}}
            count = {t: 0 for t in topics}
            next_depth = 0

            def decode(conn, raw):
                msg = reader.deserialize(raw, conn.msgtype)
                if conn.topic == self.RGB_TOPIC:
                    return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 4)
                return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)

            for conn, _ts, raw in reader.messages(connections=conns):
                tp = conn.topic
                k = count[tp]
                count[tp] += 1
                if tp == self.DEPTH_TOPIC:
                    if match[k][0] is not None:
                        cache[tp][k] = decode(conn, raw)
                elif k in need[tp]:
                    cache[tp][k] = decode(conn, raw)
                # emit every depth frame whose partners have arrived (in order)
                while next_depth < len(match):
                    ri, ci = match[next_depth]
                    if ri is None:
                        next_depth += 1
                        continue
                    if next_depth not in cache[self.DEPTH_TOPIC] or ri not in cache[self.RGB_TOPIC] or \
                            (ci is not None and ci not in cache[self.CONF_TOPIC]):
                        break
                    depth = cache[self.DEPTH_TOPIC].pop(next_depth)
                    rgba = cache[self.RGB_TOPIC][ri]
                    conf = cache[self.CONF_TOPIC][ci] if ci is not None else None
                    frame = self._process(depth, rgba, conf, K, cv2)
                    next_depth += 1
                    later = [m for m in match[next_depth:] if m[0] is not None]
                    for c_ in [c_ for c_ in cache[self.RGB_TOPIC] if all(m[0] != c_ for m in later)]:
                        del cache[self.RGB_TOPIC][c_]
                    for c_ in [c_ for c_ in cache[self.CONF_TOPIC] if all(m[1] != c_ for m in later)]:
                        del cache[self.CONF_TOPIC][c_]
                    if frame is not None:
                        yield frame

    def _process(self, depth, rgba, conf, K, cv2) -> Optional[Frame]:
        x0, cw = self.x0, self.crop_w
        bgr = cv2.resize(np.ascontiguousarray(rgba[:, x0:x0 + cw, :3]), (W, H), interpolation=cv2.INTER_AREA)
        d = cv2.resize(np.ascontiguousarray(depth[:, x0:x0 + cw]), (W, H), interpolation=cv2.INTER_NEAREST)
        if float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()) < self.DARK_GREY:
            return None
        valid = np.isfinite(d) & (d > self.MIN_DEPTH) & (d <= self.MAX_DEPTH)
        if conf is not None:
            c = cv2.resize(np.ascontiguousarray(conf[:, x0:x0 + cw]), (W, H), interpolation=cv2.INTER_NEAREST)
            valid &= c <= self.MAX_CONF
        if float(valid.mean()) < self.MIN_COVERAGE:
            return None
        rgb = _jpeg_roundtrip(np.ascontiguousarray(bgr[..., ::-1]), self.jpeg_quality)
        return Frame(rgb=rgb, depth=np.where(valid, d, 0.0).astype(np.float32), valid=valid, K=K.copy())

    def load(self, indices: List[int]) -> dict:
        """{index: Frame} for the requested kept-frame indices (one pass over the bag)."""
        want, out = set(indices), {}
        for k, f in enumerate(self.frames()):
            if k in want:
                out[k] = f
            if len(out) == len(want):
                break
        return out


def load_frames(frames: list, tartanground_root: Optional[str], citrusfarm_root: Optional[str],
                jpeg_quality: Optional[int] = 95) -> List[Frame]:
    """Frames of a frame list (data/frames.json format) in list order.
    Each entry: {"seq", "pos", "source": {"dataset", "sequence", "file", "index"}}."""
    out: List[Optional[Frame]] = [None] * len(frames)
    by_file = {}
    for i, f in enumerate(frames):
        src = f["source"]
        by_file.setdefault((src["dataset"], src["sequence"], src["file"]), []).append((i, src["index"]))
    for (ds, seq, file), items in by_file.items():
        if ds == "TartanGround":
            env, traj = file.split("/")
            tr = TartanGroundTrajectory(tartanground_root, env, traj, jpeg_quality=jpeg_quality)
            for i, k in items:
                out[i] = tr[k]
        elif ds == "CitrusFarm":
            got = CitrusFarmBag(os.path.join(citrusfarm_root, seq, file), jpeg_quality=jpeg_quality).load([k for _, k in items])
            for i, k in items:
                out[i] = got[k]
        else:
            raise ValueError(ds)
    return out
