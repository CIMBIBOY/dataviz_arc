"""Main computation: every model on every frame of the fixed frame list -> result tables in --out.

Pipeline (one GPU job):
  1. load the frames of data/frames.json from the raw datasets (CPU process pool, one task per
     TartanGround trajectory / CitrusFarm bag);
  2. CPU pool: GT planes (RANSAC) and the sparse sensor samples of every frame;
  3. GPU: each model once per frame (models loaded one at a time);
  4. GPU: every alignment x sensor condition on the stored predictions -> table rows.

Table unit: frame x model x alignment (family, variant) x condition (x control).
  family none    raw output (metric models; NaN metrics for the relative DA2)       condition = GT
  family oracle  fit on the full valid GT (DA2: affine_ls / scale_only / huber in disparity;
                 metric models: median_scale)                                       condition = GT
  family sparse  Huber-IRLS fit on the sensor points (DA2: affine in disparity; metric models:
                 scale in depth), condition in clean / random10 / random1 / lidar16 / tof8;
                 control = 1: the sensor points of another frame of the same sequence
                 (list position + n/2, cyclic) are used for the fit.
Every row is scored on the full valid GT of its own frame.

Outputs: table.parquet, hist.parquet, calib.parquet, err_edges.npy, examples.npz, frames.json, run_log.json,
and pred_<model>.npy / conf_mapanything_apache.npy (raw predictions, for independent re-checks).

Paths come from the command line or the environment:
  --tartanground-root  / DEPTHDASH_TARTANGROUND   raw TartanGround root (contains Ruins/, Supermarket/)
  --citrusfarm-root    / DEPTHDASH_CITRUSFARM     raw CitrusFarm root (contains 03_13B_Jackal/zed_*.bag)
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from depthdash.align import (apply_depth, apply_disp, fit_depth_huber_scale, fit_depth_median, fit_disp_affine_ls,
                             fit_disp_huber, fit_disp_scale_only)
from depthdash.constants import CONDITIONS, CONFIDENCE_MODELS, H, MODELS, RELATIVE_MODELS, SEQUENCES, SPARSE_CONDITIONS, W
from depthdash.dashboard import compact_examples
from depthdash.data import load_frames
from depthdash.metrics import ERR_EDGES, METRIC_COLUMNS, FrameEvaluator, eval_mask
from depthdash.models import load_model, normalize
from depthdash.planes import extract_planes
from depthdash.sensors import make_sensor

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FRAMES = os.path.join(HERE, "..", "data", "frames.json")


def _load_group(args):
    """Worker: frames of one trajectory / bag -> list of (list index, rgb, depth, valid, K)."""
    items, tg_root, cf_root, jpeg = args
    frames = load_frames([f for _, f in items], tg_root, cf_root, jpeg)
    return [(i, f.rgb, f.depth, f.valid, f.K) for (i, _), f in zip(items, frames)]


def _planes_and_sensors(args):
    """Worker (CPU only): GT planes and the sensor samples of one frame."""
    k, seed, gt, valid, K = args
    E = eval_mask(gt, valid)
    planes = extract_planes(gt, valid, K, seed=seed)
    sens = {}
    for name in SPARSE_CONDITIONS:
        S, D = make_sensor(CONDITIONS[name], gt, E, seed)
        idx = S.flatten().nonzero().squeeze(1)
        sens[name] = (idx.numpy().astype(np.int32), D.flatten()[idx].numpy().astype(np.float32))
    return k, planes, sens


def half_res(x):
    return torch.nn.functional.avg_pool2d(x.float()[None], 2)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=DEFAULT_FRAMES)
    ap.add_argument("--tartanground-root", default=os.environ.get("DEPTHDASH_TARTANGROUND"))
    ap.add_argument("--citrusfarm-root", default=os.environ.get("DEPTHDASH_CITRUSFARM"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--workers", type=int, default=None, help="CPU pool size (default: allocated cores - 1)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--example-stride", type=int, default=10, help="save maps for every n-th list position")
    ap.add_argument("--jpeg-quality", type=int, default=95, help="JPEG round trip of the preprocessed copy; <= 0 = off")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames of every sequence (smoke tests)")
    ap.add_argument("--sequences", nargs="+", default=None, help="subset of sequence keys (smoke tests), e.g. citrus")
    ap.add_argument("--extra-invalid", default=None,
                    help="optional .npz with one bool [336,448] mask per frame-list index (key = str(index)); True pixels are "
                         "removed from the valid GT (e.g. an external sky mask, see README)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ncpu = len(os.sched_getaffinity(0))
    nw = a.workers or max(1, ncpu - 1)
    jpeg = a.jpeg_quality if a.jpeg_quality > 0 else None
    fj = json.load(open(a.frames))
    # gidx = index in the full frame list: it seeds the sensor samples and the plane RANSAC, so a subset run
    # draws exactly the same points as the full run
    fl = [dict(f, gidx=g) for g, f in enumerate(fj["frames"])
          if (a.limit is None or f["pos"] < a.limit) and (a.sequences is None or f["seq"] in a.sequences)]
    n_seq = fj["n_per_seq"] if a.limit is None else a.limit
    N = len(fl)
    log = {"cpus": ncpu, "workers": nw, "n_frames": N, "models": a.models}
    json.dump({**fj, "frames": [{k: v for k, v in f.items() if k != "gidx"} for f in fl], "n_per_seq": n_seq}, open(f"{a.out}/frames.json", "w"))
    T0 = time.time()
    pool = ProcessPoolExecutor(nw, mp_context=multiprocessing.get_context("spawn"))

    # ---- 1. frames (CPU pool, one task per trajectory / bag); then planes + sensors in the same pool
    groups = {}
    for i, f in enumerate(fl):
        s = f["source"]
        groups.setdefault((s["dataset"], s["sequence"], s["file"]), []).append((i, f))
    IM = torch.empty(N, 3, H, W, dtype=torch.half)
    GT = torch.empty(N, H, W)
    VM = torch.empty(N, H, W, dtype=torch.bool)
    KK = torch.empty(N, 3, 3)
    for got in pool.map(_load_group, [(items, a.tartanground_root, a.citrusfarm_root, jpeg) for items in groups.values()]):
        for i, rgb, depth, valid, K in got:
            IM[i] = normalize(torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0)[0].half()
            GT[i], VM[i], KK[i] = torch.from_numpy(depth), torch.from_numpy(valid), torch.from_numpy(K)
    if a.extra_invalid:
        ex_inv = np.load(a.extra_invalid)
        for i in range(N):
            if str(i) in ex_inv.files:
                VM[i] &= ~torch.from_numpy(ex_inv[str(i)])
    futs = [pool.submit(_planes_and_sensors, (i, fl[i]["gidx"], GT[i].clone(), VM[i].clone(), KK[i].clone())) for i in range(N)]
    log["frame_load_s"] = time.time() - T0
    print(f"[compute] {N} frames loaded in {log['frame_load_s']:.0f}s", flush=True)

    # ---- 2. models (GPU), one at a time
    PRED, CONF, log["forward"] = {}, {}, {}
    for name in a.models:
        t = time.time()
        fn = load_model(name, dev)
        t_load = time.time() - t
        pr = np.empty((N, H, W), np.float32)
        cf = np.empty((N, H, W), np.float32) if name in CONFIDENCE_MODELS else None
        if dev == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for s in range(0, N, a.bs):
            p, c = fn(IM[s:s + a.bs].to(dev).float(), KK[s:s + a.bs].to(dev))
            pr[s:s + a.bs] = p.float().cpu().numpy()
            if cf is not None and c is not None:
                cf[s:s + a.bs] = c.float().cpu().numpy()
        dt = time.time() - t
        log["forward"][name] = dict(load_s=t_load, forward_s=dt, ms_per_frame=1000 * dt / N,
                                    peak_gpu_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else None)
        print(f"[compute] {name}: load {t_load:.0f}s, forward {dt:.0f}s", flush=True)
        PRED[name], CONF[name] = pr, cf
        np.save(f"{a.out}/pred_{name}.npy", pr)
        if cf is not None:
            np.save(f"{a.out}/conf_{name}.npy", cf)
        del fn
        if dev == "cuda":
            torch.cuda.empty_cache()

    # ---- 3. planes and sensor samples
    PL, SE = {}, {}
    for f in futs:
        k, planes, sens = f.result()
        PL[k], SE[k] = planes, sens
    pool.shutdown(wait=True)

    # ---- 4. rows (GPU, one frame at a time)
    t = time.time()
    meta_rows, vec_rows, HIST, CAL, EX = [], [], {}, [], {}
    f64 = dict(device=dev, dtype=torch.float64)
    for i in range(N):
        f = fl[i]
        partner = (i - f["pos"]) + (f["pos"] + n_seq // 2) % n_seq
        ev = FrameEvaluator(GT[i], VM[i], KK[i], PL[i], dev)
        gflat, Ef = ev.g.flatten(), ev.E.flatten()
        sens_own = {c: (torch.from_numpy(SE[i][c][0]).long().to(dev), torch.from_numpy(SE[i][c][1]).double().to(dev)) for c in SPARSE_CONDITIONS}
        sens_par = {c: (torch.from_numpy(SE[partner][c][0]).long().to(dev), torch.from_numpy(SE[partner][c][1]).double().to(dev)) for c in SPARSE_CONDITIONS}
        want_ex = f["pos"] % a.example_stride == 0
        if want_ex:
            from depthdash.models import denormalize
            EX[f"{i}/rgb"] = half_res(denormalize(IM[i].float()[None])[0]).numpy().astype(np.float16)
            EX[f"{i}/gt"] = half_res(torch.where(ev.E, ev.g, torch.zeros_like(ev.g)).float()[None])[0].cpu().numpy().astype(np.float16)
        for m in a.models:
            pred = torch.from_numpy(PRED[m][i]).to(dev).double()
            conf = torch.from_numpy(CONF[m][i]).to(dev).double() if CONF[m] is not None else None
            mconf = conf[ev.E].mean() if conf is not None else torch.full((), float("nan"), **f64)
            frame_cols = torch.stack([mconf, ev.gt_median, ev.nE / (H * W)])
            nan = torch.full((len(METRIC_COLUMNS) + 3,), float("nan"), **f64)
            pf = pred.flatten()

            def emit(family, variant, cond, ctrl, z, ab, clamp, n_fit, example_key=None):
                meta_rows.append(dict(frame=i, seq=f["seq"], model=m, family=family, variant=variant, condition=cond, control=ctrl, n_fit=n_fit))
                if z is None:
                    vec_rows.append(torch.cat([nan, frame_cols]))
                    return
                v, h = ev.evaluate(z)
                cs = (clamp.flatten() & Ef).double().sum() / ev.nE if clamp is not None else torch.zeros((), **f64)
                vec_rows.append(torch.cat([v, torch.stack([ab[0], ab[1], cs]), frame_cols]))
                key = (f["seq"], m, family, variant, cond, ctrl)
                HIST[key] = HIST.get(key, 0) + h
                if want_ex and example_key:
                    err = torch.where(ev.E, ev.error_map(z), torch.full_like(z, float("nan")))
                    EX[f"{i}/{m}/{example_key}"] = half_res(err[None])[0].cpu().numpy().astype(np.float16)
                    if example_key == "oracle":
                        EX[f"{i}/{m}/oracle_z"] = half_res(z[None])[0].cpu().numpy().astype(np.float16)

            def sparse_rows(variant, fit, target, apply):
                for cond in ["clean"] + SPARSE_CONDITIONS:
                    for ctrl in (0, 1):
                        if cond == "clean" and ctrl:
                            continue
                        if cond == "clean":
                            xv, tv = pf[Ef], target(gflat[Ef])
                        else:
                            idx, D = (sens_par if ctrl else sens_own)[cond]
                            if len(idx) < 3:
                                emit("sparse", variant, cond, ctrl, None, None, None, int(len(idx)))
                                continue
                            xv, tv = pf[idx], target(D)
                        ab = fit(xv, tv)
                        z, cl = apply(pred, ab)
                        ex = f"sparse_{cond}" if (cond in ("lidar16", "random1") and not ctrl) else None
                        emit("sparse", variant, cond, ctrl, z, ab, cl, int(xv.numel()), ex)

            if m in RELATIVE_MODELS:
                emit("none", "raw", "GT", 0, None, None, None, 0)
                for var, fit in (("affine_ls", fit_disp_affine_ls), ("scale_only", fit_disp_scale_only), ("huber", fit_disp_huber)):
                    ab = fit(pred[ev.E], (1.0 / ev.g)[ev.E])
                    z, cl = apply_disp(pred, ab)
                    emit("oracle", var, "GT", 0, z, ab, cl, int(ev.E.sum()), "oracle" if var == "huber" else None)
                sparse_rows("huber", fit_disp_huber, lambda d: 1.0 / d, apply_disp)
            else:
                one, zero = torch.ones((), **f64), torch.zeros((), **f64)
                emit("none", "raw", "GT", 0, pred, (one, zero), None, 0, "raw")
                ab = fit_depth_median(pf[Ef], gflat[Ef])
                z, cl = apply_depth(pred, ab)
                emit("oracle", "median_scale", "GT", 0, z, ab, cl, int(ev.E.sum()), "oracle")
                if conf is not None:      # confidence deciles vs pixel error (oracle-aligned)
                    e = ev.error_map(z)[ev.E]
                    c_ = conf[ev.E]
                    o = torch.argsort(c_)
                    nb = torch.arange(len(o), device=dev) * 10 // len(o)
                    sums = [torch.zeros(10, **f64).index_add_(0, nb, x) for x in (c_[o], e[o], torch.ones_like(c_))]
                    CAL.append((i, f["seq"], m, torch.stack(sums)))
                    if want_ex:
                        EX[f"{i}/{m}/conf"] = half_res(torch.where(ev.E, conf, torch.full_like(conf, float("nan")))[None])[0].cpu().numpy().astype(np.float16)
                sparse_rows("huber_scale", fit_depth_huber_scale, lambda d: d, apply_depth)
        if i % 50 == 0:
            print(f"[compute] rows: frame {i}/{N} ({time.time() - t:.0f}s)", flush=True)
    log["rows_s"] = time.time() - t

    # ---- 5. write
    cols = METRIC_COLUMNS + ["fit_a", "fit_b", "clamp_share", "mean_conf", "gt_median_depth_m", "valid_share"]
    df = pd.concat([pd.DataFrame(meta_rows), pd.DataFrame(torch.stack(vec_rows).cpu().numpy(), columns=cols)], axis=1)
    df["dataset"] = df["seq"].map(lambda s: SEQUENCES[s][0])
    df["sequence"] = df["seq"].map(lambda s: SEQUENCES[s][1])
    df["environment"] = df["seq"].map(lambda s: SEQUENCES[s][2])
    # DA2 sparse/clean = the same estimator on the same data as DA2 oracle/huber
    df["duplicate_row"] = ((df["family"] == "sparse") & (df["condition"] == "clean") & df["model"].isin(sorted(RELATIVE_MODELS))).astype(int)
    df["density"] = np.where(df["family"] == "sparse", df["n_fit"] / (H * W), np.nan)
    df["source_index"] = df["frame"].map(lambda i: fl[i]["source"]["index"])
    df["frame_pos"] = df["frame"].map(lambda i: fl[i]["pos"])
    df = df.rename(columns={"absrel": "AbsRel"})
    df.to_parquet(f"{a.out}/table.parquet", index=False)
    pd.DataFrame([dict(seq=k[0], model=k[1], family=k[2], variant=k[3], condition=k[4], control=k[5],
                       counts=v.cpu().numpy().astype(np.int64).tolist()) for k, v in HIST.items()]).to_parquet(f"{a.out}/hist.parquet", index=False)
    np.save(f"{a.out}/err_edges.npy", ERR_EDGES)
    if CAL:
        pd.DataFrame([dict(frame=i, seq=s, model=m, conf_sum=x[0].cpu().numpy().tolist(), err_sum=x[1].cpu().numpy().tolist(),
                           n=x[2].cpu().numpy().tolist()) for i, s, m, x in CAL]).to_parquet(f"{a.out}/calib.parquet", index=False)
    np.savez_compressed(f"{a.out}/examples.npz", **compact_examples(EX))
    log["total_s"] = time.time() - T0
    log["rows"] = int(len(df))
    json.dump(log, open(f"{a.out}/run_log.json", "w"), indent=1)
    print("[compute] done", json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
