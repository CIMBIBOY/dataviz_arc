"""Consistency of the shipped data/ folder and of the answer text generated from it."""
import json
import os

import numpy as np
import pandas as pd

from depthdash.constants import MODELS, SEQUENCES
from depthdash.report import markdown_text

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def test_table_shape_and_keys():
    t = pd.read_parquet(f"{DATA}/table.parquet")
    fj = json.load(open(f"{DATA}/frames.json"))
    assert len(fj["frames"]) == len(SEQUENCES) * fj["n_per_seq"]
    assert set(t.model) == set(MODELS) and set(t.seq) == set(SEQUENCES)
    assert t.frame.max() == len(fj["frames"]) - 1
    assert (t.groupby(["frame", "model", "family", "variant", "condition", "control"]).size() == 1).all()
    for f in fj["frames"]:
        assert {"dataset", "sequence", "file", "index"} <= set(f["source"])


def test_answer_text_uses_table_values():
    t = pd.read_parquet(f"{DATA}/table.parquet")
    o = t[(t.family == "oracle") & (t.variant.isin(["affine_ls", "median_scale"])) & (t.control == 0)]
    v = o[(o.seq == "tg_supermarket") & (o.model == "mapanything_apache")].AbsRel.mean()
    md = markdown_text(DATA)
    assert f"{v:.3f}".replace(".", ",") in md
    assert "1. kérdés" in md and "6. kérdés" in md


def test_examples_cover_every_tenth_position():
    ex = np.load(f"{DATA}/examples.npz")
    fj = json.load(open(f"{DATA}/frames.json"))
    idx = sorted({int(k.split("/")[0]) for k in ex.files})
    assert all(fj["frames"][i]["pos"] % 10 == 0 for i in idx)
    assert len(idx) == len(fj["frames"]) // 10
