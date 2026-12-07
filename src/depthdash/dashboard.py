"""Builds the static HTML dashboard from the data/ folder (no GPU, no dataset access).

Inputs (all in the data folder):
  table.parquet   one row per frame x model x alignment x condition (x control)
  hist.parquet    pooled pixel AbsRel histograms (bin edges in err_edges.npy)
  calib.parquet   MapAnything confidence deciles vs pixel error, per frame
  frames.json     the fixed frame list (row `frame` = index into it)
  examples.npz    half-resolution maps of every 10th list position (compact format, see compact_examples)
  k_seq.json      intrinsics per sequence (for the 3D viewer)
  q6/q6_table.parquet, q6/q6_cloud.npz   question 6
Outputs: the HTML file and describe.csv (summary statistics of the numeric variables).

Every number on the page is either computed in the browser from the embedded table or, for the
describe() table and the answer text (report.py), computed here from the same files.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os

import numpy as np
import pandas as pd

from .constants import MODEL_LABELS

SEQ_LABELS = {"tg_ruins": "TartanGround Omni / Ruins_P0005 (kültéri, szintetikus)",
              "tg_supermarket": "TartanGround Omni / Supermarket_P0003 (beltéri, szintetikus)",
              "citrus": "CitrusFarm / 03_13B_Jackal (kültéri, valós, pszeudo-GT)"}
NUMERIC = ["AbsRel", "delta1", "plane_dev_m", "absrel_0_2m", "absrel_2_5m", "absrel_5_10m", "absrel_10_20m", "absrel_20_40m"] \
    + [f"absrel_r{r}{c}" for r in range(3) for c in range(3)] \
    + ["mean_conf", "gt_median_depth_m", "valid_share", "density", "clamp_share", "n_fit"]
ERROR_RANGE, CONF_RANGE, DEPTH_RANGE = (0.0, 0.5), (1.0, 3.0), (0.0, 20.0)
PC_STRIDE = 4
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html")


# ----------------------------------------------------------------------------------- example maps
def _encode_index(x, lo, hi):
    """float map -> uint8 colour-map index 0..255 (the index matplotlib's 256-entry LUT uses); NaN -> 0 (see the frame's nan mask)."""
    x = np.asarray(x, np.float32)
    y = np.clip((np.nan_to_num(x) - lo) / (hi - lo), 0, 1)
    return np.minimum((y * 256).astype(np.int32), 255).astype(np.uint8)


def _decode_index(q, lo, hi, nan_mask):
    x = lo + (q.astype(np.float32) + 0.5) / 256 * (hi - lo)
    x[nan_mask] = np.nan
    return x


def compact_examples(ex: dict) -> dict:
    """Float16 example maps -> the compact stored form, lossless for the rendered images:
      <i>/rgb               uint8 [h,w,3]
      <i>/gt, <i>/<m>/oracle_z   depth in cm, uint16 (0 = invalid GT / non-finite)
      <i>/<m>/<error map>, <i>/<m>/conf   uint8 colour-map index; <i>/nan = bool mask of the invalid pixels
                            (identical for every map of a frame: the half-resolution invalid-GT mask)
    Unused maps are dropped."""
    out = {}
    for k, v in ex.items():
        parts = k.split("/")
        v = np.asarray(v).astype(np.float32)
        v = v[0] if (v.ndim == 3 and parts[-1] != "rgb") else v
        if parts[-1] == "rgb":
            out[k] = (np.clip(np.transpose(v, (1, 2, 0)), 0, 1) * 255).astype(np.uint8)
        elif parts[-1] in ("gt", "oracle_z"):
            out[k] = np.round(np.clip(np.nan_to_num(v), 0, 655.35) * 100).astype(np.uint16)
        elif parts[-1] in ("oracle", "sparse_lidar16", "sparse_random1", "raw", "conf"):
            nan = ~np.isfinite(v)
            key = f"{parts[0]}/nan"
            if key in out:
                assert np.array_equal(out[key], nan), f"NaN pattern differs: {k}"
            out[key] = nan
            out[k] = _encode_index(v, *(CONF_RANGE if parts[-1] == "conf" else ERROR_RANGE))
    return out


def _jpeg_uri(rgb_u8):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(rgb_u8).save(b, format="JPEG", quality=68)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _colorize(x, lo, hi, cmap, invalid=None):
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    x = np.asarray(x, np.float32)
    bad = ~np.isfinite(x) if invalid is None else (~np.isfinite(x)) | invalid
    rgb = (cm(np.clip((np.nan_to_num(x) - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    rgb[bad] = (40, 40, 40)
    return rgb


def _example_frames(ex):
    return sorted({int(k.split("/")[0]) for k in ex.files})


LK_ALIGNS = ("raw", "oracle", "sparse_random1", "sparse_lidar16")   # alignments whose error maps are stored in examples.npz
DISP_FLOOR = 0.01


def _fit_row(rows, a):
    """table row of one frame x model for a linked-view alignment (the same rows the stored error maps come from)."""
    if a == "raw":
        r = rows[rows.family == "none"]
    elif a == "oracle":
        r = rows[(rows.family == "oracle") & rows.variant.isin(["huber", "median_scale"])]
    else:
        r = rows[(rows.family == "sparse") & (rows.condition == a.split("_", 1)[1])]
    return r.iloc[0] if len(r) else None


def aligned_depths(z_oracle, rows, relative):
    """Depth maps of the other alignments, recomputed from the stored oracle-aligned depth and the stored fits
    (fit_a, fit_b of table.parquet). Metric models: z = s * raw, so raw = z_oracle / s_oracle (exact; the half-resolution
    pooling is linear). DA2: disparity d_aligned = a * d_rel + b, so d_rel = (1/z_oracle - b) / a and z = 1 / max(a' d_rel + b', floor)
    (approximate: the stored depth is pooled after the non-linear inversion, and floored pixels cannot be inverted).
    Returns {alignment: depth in m, or for DA2 'raw' the relative disparity}."""
    out = {"oracle": z_oracle}
    ro = _fit_row(rows, "oracle")
    if ro is None or not np.isfinite(ro.fit_a):
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        if relative:
            d = (1.0 / z_oracle - ro.fit_b) / ro.fit_a
            out["raw"] = d
        else:
            d = z_oracle / ro.fit_a
            out["raw"] = d
        for a in LK_ALIGNS[2:]:
            r = _fit_row(rows, a)
            if r is None or not np.isfinite(r.fit_a):
                continue
            out[a] = 1.0 / np.maximum(r.fit_a * d + r.fit_b, DISP_FLOOR) if relative else d * r.fit_a
    return out


def build_examples(ex, frames, models, df):
    out = {}
    T = df[df.control == 0]
    T = T[T.frame.isin(_example_frames(ex))]
    grp = {k: g for k, g in T.groupby(["frame", "model"])}
    for i in _example_frames(ex):
        e = {"seq": frames[i]["seq"], "pos": frames[i]["pos"], "rgb": _jpeg_uri(ex[f"{i}/rgb"])}
        gt = ex[f"{i}/gt"].astype(np.float32) / 100
        nan = ex[f"{i}/nan"] if f"{i}/nan" in ex.files else None
        e["gt"] = _jpeg_uri(_colorize(gt, *DEPTH_RANGE, "turbo", invalid=gt <= 0))
        for m in models:
            d = {}
            rows = grp.get((i, m))
            for k in LK_ALIGNS:
                if f"{i}/{m}/{k}" in ex.files:
                    d[k] = _jpeg_uri(_colorize(_decode_index(ex[f"{i}/{m}/{k}"], *ERROR_RANGE, nan), *ERROR_RANGE, "magma"))
                if rows is not None:
                    r = _fit_row(rows, k)
                    if r is not None and np.isfinite(r.AbsRel):
                        d.setdefault("abs", {})[k] = round(float(r.AbsRel), 3)
            if f"{i}/{m}/oracle_z" in ex.files:
                zo = ex[f"{i}/{m}/oracle_z"].astype(np.float32) / 100
                zo[zo <= 0] = np.nan
                rel = m.startswith("da2")
                for k, z in (aligned_depths(zo, rows, rel) if rows is not None else {"oracle": zo}).items():
                    if k == "raw" and rel:
                        v = z[np.isfinite(z) & (gt > 0)]
                        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0.0, 1.0))
                        d["z_raw"] = _jpeg_uri(_colorize(z, lo, hi, "viridis", invalid=gt <= 0))
                    else:
                        d["z_" + k] = _jpeg_uri(_colorize(z, *DEPTH_RANGE, "turbo", invalid=gt <= 0))
            if f"{i}/{m}/conf" in ex.files:
                d["conf"] = _jpeg_uri(_colorize(_decode_index(ex[f"{i}/{m}/conf"], *CONF_RANGE, nan), *CONF_RANGE, "viridis"))
            if d:
                e[m] = d
        out[str(i)] = e
    return out


def build_point_clouds(ex, frames, models, k_seq):
    """3D viewer data: GT and oracle-aligned depth of the example frames, every PC_STRIDE-th pixel, in cm (0 = invalid),
    RGB packed into one int per point; the browser back-projects with the (half-resolution) intrinsics."""
    s = PC_STRIDE
    out = {"stride": s, "K": {k: [v[0][0] / 2, v[1][1] / 2, v[0][2] / 2, v[1][2] / 2] for k, v in k_seq.items()}, "f": {}}

    def cm(z_cm):
        z = np.asarray(z_cm, np.int64)[s // 2::s, s // 2::s]
        return np.where((z >= 1) & (z <= 4000), z, 0)
    for i in _example_frames(ex):
        rgb = ex[f"{i}/rgb"][s // 2::s, s // 2::s].astype(int)
        packed = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
        e = {"seq": frames[i]["seq"], "pos": frames[i]["pos"], "h": int(packed.shape[0]), "w": int(packed.shape[1]),
             "rgb": packed.flatten().tolist(), "gt": cm(ex[f"{i}/gt"]).flatten().tolist(), "m": {}}
        gt_ok = np.asarray(e["gt"]) > 0
        for m in models:
            if f"{i}/{m}/oracle_z" in ex.files:
                # a model point is drawn only where the GT has a point too (the same pixels the scores use); without this
                # a model that gives the sky a finite depth shows a wall of points with no GT counterpart
                e["m"][m] = np.where(gt_ok, cm(ex[f"{i}/{m}/oracle_z"]).flatten(), 0).tolist()
        out["f"][str(i)] = e
    return out


# ----------------------------------------------------------------------------------- statistics
def describe_tables(df):
    d = df[df["duplicate_row"] == 0]
    names = {"AbsRel": "AbsRel", "delta1": "δ1", "plane_dev_m": "Sík-eltérés hiba (medián) [m]", "mean_conf": "Átlagos konfidencia",
             "gt_median_depth_m": "GT medián mélység [m]", "valid_share": "Érvényes pixelarány", "density": "Ritka pontsűrűség"}
    rows = [(n, d[c].min(), d[c].max(), d[c].mean(), d[c].quantile(0.25), d[c].median(), d[c].quantile(0.75), d[c].std(), d[c].isna().mean())
            for c, n in names.items()]
    t = pd.DataFrame(rows, columns=["Változó", "min", "max", "átlag", "Q1", "medián", "Q3", "szórás", "NA-arány"])
    h = ["<table class='st'><tr>" + "".join(f"<th>{c}</th>" for c in t.columns) + "</tr>"]
    for _, r in t.iterrows():
        h.append("<tr><td>" + str(r.iloc[0]) + "</td>" + "".join(f"<td>{v:.4g}</td>" for v in r.iloc[1:]) + "</tr>")
    h.append("</table>")
    cat = ["<table class='st'><tr><th>Felsorolt változó</th><th>Különböző értékek</th><th>Értékek</th></tr>"]
    for c, n in (("dataset", "Adatkészlet"), ("sequence", "Szekvencia"), ("environment", "Környezet"), ("model", "Modell"),
                 ("family", "Illesztés (család)"), ("variant", "Illesztés (változat)"), ("condition", "Szenzorfeltétel")):
        u = sorted(d[c].unique())
        cat.append(f"<tr><td>{n}</td><td>{len(u)}</td><td>{', '.join(map(str, u))}</td></tr>")
    cat.append("</table>")
    return "".join(h), "".join(cat), t, len(d), len(df)


def frames_hash(frames):
    return hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------- page
def build(data_dir: str, out_html: str, describe_csv: str | None = None) -> dict:
    from .report import text_html
    df = pd.read_parquet(f"{data_dir}/table.parquet")
    hist = pd.read_parquet(f"{data_dir}/hist.parquet")
    cal = pd.read_parquet(f"{data_dir}/calib.parquet") if os.path.exists(f"{data_dir}/calib.parquet") else None
    fj = json.load(open(f"{data_dir}/frames.json"))
    frames = fj["frames"]
    ex = np.load(f"{data_dir}/examples.npz")
    models = [m for m in MODEL_LABELS if m in set(df["model"])]

    cats, cols = {}, {}
    for c in ("seq", "model", "family", "variant", "condition"):
        u = sorted(df[c].unique(), key=lambda s: list(MODEL_LABELS).index(s) if c == "model" and s in MODEL_LABELS else str(s))
        cats[c] = u
        cols[c] = df[c].map({v: i for i, v in enumerate(u)}).astype(int).tolist()
    cols["control"] = df["control"].astype(int).tolist()
    cols["frame"] = df["frame"].astype(int).tolist()
    cols["pos"] = df["frame_pos"].astype(int).tolist()
    cols["dup"] = df["duplicate_row"].astype(int).tolist()
    values = {c: [None if not np.isfinite(x) else round(float(x), 5) for x in df[c].to_numpy(float)] for c in NUMERIC}

    H = [dict(seq=r.seq, model=r.model, family=r.family, variant=r.variant, condition=r.condition, control=int(r.control),
              counts=[int(x) for x in r.counts]) for r in hist.itertuples()]
    C = []
    if cal is not None:
        for (s, m), g in cal.groupby(["seq", "model"]):
            cs, es, n = (np.sum(np.stack(g[k].to_numpy()), 0) for k in ("conf_sum", "err_sum", "n"))
            C.append(dict(seq=s, model=m, conf=(cs / n).round(4).tolist(), err=(es / n).round(4).tolist(), n=n.tolist()))

    k_seq = json.load(open(f"{data_dir}/k_seq.json"))
    stat_html, cat_html, stats, n_stat, n_all = describe_tables(df)
    stats.to_csv(describe_csv or f"{data_dir}/describe.csv", index=False)

    q6 = None
    if os.path.exists(f"{data_dir}/q6/q6_table.parquet"):
        qt = pd.read_parquet(f"{data_dir}/q6/q6_table.parquet")
        qcols = ["seq", "window", "V", "poses", "AbsRel", "delta1", "plane_dev_m", "wall_s", "peak_gpu_mib", "map_acc_m", "map_comp_m", "map_f10"]
        rows6 = [[(None if (isinstance(x, float) and not np.isfinite(x)) else (x if isinstance(x, str) else float(x))) for x in r]
                 for r in qt[qcols].itertuples(index=False)]
        cz = np.load(f"{data_dir}/q6/q6_cloud.npz")
        cloud = {}
        for k in cz.files:
            sq, kind = k.split("/")
            arr = cz[k].astype(np.float32)
            cloud.setdefault(sq, {})[kind] = arr.round(3).tolist() if kind != "view" else arr.astype(int).tolist()
        q6 = dict(rows=dict(cols=qcols, data=rows6), cloud=cloud)

    data = dict(pc=build_point_clouds(ex, frames, models, k_seq), q6=q6, n=len(df), cats=cats, c=cols, v=values, frames=frames,
                hist=H, edges=np.load(f"{data_dir}/err_edges.npy").tolist(), cal=C, ex=build_examples(ex, frames, models, df),
                seqLabel=SEQ_LABELS, modelLabel=MODEL_LABELS, hash=frames_hash(frames), nperseq=int(max(f["pos"] for f in frames) + 1))
    plotly_js = open(os.path.join(os.path.dirname(__import__("plotly").__file__), "package_data", "plotly.min.js")).read()
    html = (open(TEMPLATE, encoding="utf-8").read().replace("__PLOTLY__", plotly_js).replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__STATS__", stat_html).replace("__CATS__", cat_html).replace("__NSTAT__", f"{n_stat}").replace("__NALL__", f"{n_all}")
            .replace("__TEXT__", text_html(data_dir)))
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    return dict(path=out_html, mb=len(html) / 1e6, rows=len(df), example_frames=len(data["ex"]))
