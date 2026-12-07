"""Question 6: MapAnything multi-view windows on the two TartanGround sequences -> q6_table.parquet, q6_cloud.npz.

Uses the same fixed frame list as the main table (data/frames.json). Window k of a sequence starts at list
position round(k * (n_per_seq - 8) / (windows - 1)) and covers 8 consecutive list entries; the settings
V = 1, 2, 4, 8 (with and without GT poses, see depthdash.q6) use the first V of them. The first window of
every sequence also stores a subsampled point cloud of the V = 8 setting (with poses / without / GT map).

  --tartanground-root / DEPTHDASH_TARTANGROUND   raw TartanGround root
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from depthdash.data import TartanGroundTrajectory
from depthdash.models import load_mapanything, normalize
from depthdash.planes import extract_planes
from depthdash.q6 import WINDOW_SIZES, run_window, window_starts

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=os.path.join(HERE, "..", "data", "frames.json"))
    ap.add_argument("--tartanground-root", default=os.environ.get("DEPTHDASH_TARTANGROUND"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    fj = json.load(open(a.frames))
    fl, n_per = fj["frames"], fj["n_per_seq"]
    jpeg = a.jpeg_quality if a.jpeg_quality > 0 else None
    T0 = time.time()
    model = load_mapanything(dev)
    log = {"load_s": time.time() - T0}
    starts = window_starts(n_per, a.windows)
    rows, cloud, warmed, trajs = [], {}, set(), {}
    for seq in ("tg_ruins", "tg_supermarket"):
        base = min(i for i, f in enumerate(fl) if f["seq"] == seq)
        for w, p0 in enumerate(starts):
            idxs = [base + p0 + v for v in range(max(WINDOW_SIZES))]
            frames = []
            for i in idxs:
                src = fl[i]["source"]
                env, traj = src["file"].split("/")
                if src["file"] not in trajs:
                    trajs[src["file"]] = TartanGroundTrajectory(a.tartanground_root, env, traj, jpeg_quality=jpeg)
                frames.append(trajs[src["file"]][src["index"]])
            im = torch.stack([normalize(torch.from_numpy(f.rgb).permute(2, 0, 1).float()[None] / 255.0)[0].half() for f in frames]).to(dev).float()
            gt = torch.stack([torch.from_numpy(f.depth) for f in frames]).to(dev)
            vm = torch.stack([torch.from_numpy(f.valid) for f in frames]).to(dev)
            K = torch.stack([torch.from_numpy(f.K) for f in frames]).to(dev)
            c2w = torch.stack([torch.from_numpy(f.c2w) for f in frames]).to(dev)
            planes = extract_planes(gt[0].cpu(), vm[0].cpu(), K[0].cpu(), seed=idxs[0])
            r, c = run_window(model, im, gt, vm, K, c2w, planes, dev, warmed, keep_cloud=(w == 0))
            rows += [dict(seq=seq, window=w, start_pos=p0, **x) for x in r]
            cloud.update({f"{seq}/{k}": v for k, v in c.items()})
            print(f"[q6] {seq} window {w + 1}/{len(starts)} ({time.time() - T0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_parquet(f"{a.out}/q6_table.parquet", index=False)
    np.savez_compressed(f"{a.out}/q6_cloud.npz", **cloud)
    log.update(total_s=time.time() - T0, rows=len(rows), starts=starts)
    json.dump(log, open(f"{a.out}/q6_log.json", "w"), indent=1)
    print("[q6] done", json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
