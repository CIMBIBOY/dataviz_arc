"""Fixed settings shared by the computation, the dashboard and the report."""

H, W = 336, 448              # evaluation resolution (4:3 centre crop)
MIN_EVAL_DEPTH = 0.01        # m; a pixel is scored if MIN_EVAL_DEPTH < GT <= MAX_EVAL_DEPTH and the GT is valid
MAX_EVAL_DEPTH = 40.0        # m
DISP_FLOOR = 1.0 / 100.0     # fitted disparity is floored at 1/100 m (share of floored pixels: column clamp_share)

# key -> (dataset, sequence, environment)
SEQUENCES = {
    "tg_ruins": ("TartanGround Omni", "Ruins_P0005", "outdoor"),
    "tg_supermarket": ("TartanGround Omni", "Supermarket_P0003", "indoor"),
    "citrus": ("CitrusFarm", "03_13B_Jackal", "outdoor"),
}

MODELS = ["da2_small", "da2_large", "moge2_small", "moge2_large", "mapanything_apache"]
RELATIVE_MODELS = {"da2_small", "da2_large"}      # output = affine-invariant disparity; all others: metric depth (m)
CONFIDENCE_MODELS = {"mapanything_apache"}        # only MapAnything returns a per-pixel confidence

MODEL_LABELS = {"da2_small": "DA2-small", "da2_large": "DA2-large", "moge2_small": "MoGe-2-small",
                "moge2_large": "MoGe-2-large", "mapanything_apache": "MapAnything"}

# Sensor conditions. "clean" = the fit uses every valid GT pixel.
CONDITIONS = {
    "clean": None,
    "random10": dict(pattern="random", density=0.10),
    "random1": dict(pattern="random", density=0.01),
    "lidar16": dict(pattern="beams", beams=16, step=2, noise=0.02, drop=0.10, outliers=0.05),
    "tof8": dict(pattern="tof", zones=8, noise=0.05, max_range=4.0),
}
SPARSE_CONDITIONS = [c for c, spec in CONDITIONS.items() if spec is not None]

# Huber-IRLS settings used by every robust fit
HUBER_K = 1.345
MAD_TO_SIGMA = 1.4826
HUBER_ITERS = 3
