"""Unit tests of the pure-math modules on synthetic data (CPU, seconds)."""
import pytest

torch = pytest.importorskip("torch")

from depthdash.align import (apply_disp, fit_depth_huber_scale, fit_depth_median, fit_disp_affine_ls, fit_disp_huber,
                             fit_disp_scale_only)
from depthdash.constants import CONDITIONS
from depthdash.metrics import FrameEvaluator, pixel_rays
from depthdash.planes import extract_planes
from depthdash.sensors import make_sensor

H, W = 336, 448
K = torch.tensor([[224.0, 0, 224.0], [0, 224.0, 168.0], [0, 0, 1]])


def ground_plane_depth(height=1.0):
    """Depth of a horizontal floor `height` m below the camera (OpenCV axes, y down); rows above the horizon -> 0."""
    v = torch.arange(H, dtype=torch.float64)[:, None].expand(H, W)
    y = (v - 168.0) / 224.0
    return torch.where(y > 0.02, height / y.clamp_min(1e-9), torch.zeros_like(y))


def test_affine_and_scale_fits_recover_parameters():
    g = torch.Generator().manual_seed(0)
    d = torch.rand(5000, generator=g, dtype=torch.float64) + 0.1
    t = 2.5 * d + 0.3
    a, b = fit_disp_affine_ls(d, t)
    assert abs(a - 2.5) < 1e-9 and abs(b - 0.3) < 1e-9
    t_out = t.clone()
    t_out[:250] += 5.0                       # 5 % gross outliers
    a, b = fit_disp_huber(d, t_out)
    a_ls, _ = fit_disp_affine_ls(d, t_out)
    assert abs(a - 2.5) < abs(a_ls - 2.5)
    s, _ = fit_disp_scale_only(d, 2.0 * d)
    assert abs(s - 2.0) < 1e-9
    z = torch.rand(5000, generator=g, dtype=torch.float64) * 10 + 0.5
    s, _ = fit_depth_median(z, 1.7 * z)
    assert abs(s - 1.7) < 1e-9
    s, _ = fit_depth_huber_scale(z, 1.7 * z)
    assert abs(s - 1.7) < 1e-9


def test_disparity_floor():
    z, floored = apply_disp(torch.tensor([0.0, 1.0]), (torch.tensor(1.0), torch.tensor(0.0)))
    assert z[0] == 100.0 and bool(floored[0]) and not bool(floored[1])


def test_metrics_perfect_and_scaled_prediction():
    gt = ground_plane_depth()
    valid = gt > 0
    ev = FrameEvaluator(gt, valid, K, None, "cpu")
    vec, hist = ev.evaluate(gt.clone())
    assert vec[0] < 1e-12 and vec[1] == 1.0
    vec, _ = ev.evaluate(gt * 1.1)
    assert abs(vec[0] - 0.1) < 1e-9 and vec[1] == 1.0
    assert int(hist.sum()) == int(ev.E.sum())


def test_rays_back_project_a_known_point():
    r = pixel_rays(K, H, W).reshape(H, W, 3)
    assert torch.allclose(r[168, 224], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    assert torch.allclose(r[168, 448 - 1, 0], torch.tensor((447 - 224) / 224, dtype=torch.float64))


def test_planes_find_the_floor_and_plane_deviation():
    gt = ground_plane_depth()
    valid = (gt > 0) & (gt <= 10)
    planes = extract_planes(gt, valid, K, seed=0)
    assert len(planes) >= 1
    mask, c, n = planes[0]
    assert abs(abs(n[1]) - 1.0) < 1e-6 and abs(c[1] - 1.0) < 1e-6        # normal ~ y axis, plane y = 1 m
    ev = FrameEvaluator(gt, valid, K, planes, "cpu")
    vec, _ = ev.evaluate(gt.clone())
    assert vec[2] < 1e-9


def test_sensors_are_deterministic_and_sparse():
    gt = ground_plane_depth().float()
    valid = (gt > 0) & (gt <= 40)
    for name, spec in CONDITIONS.items():
        if spec is None:
            continue
        S1, D1 = make_sensor(spec, gt, valid, 7)
        S2, D2 = make_sensor(spec, gt, valid, 7)
        assert torch.equal(S1, S2) and torch.equal(D1, D2)
        assert bool((S1 <= valid).all())
        assert 0 < int(S1.sum()) < int(valid.sum())
    S, _ = make_sensor(CONDITIONS["random10"], gt, valid, 7)
    assert abs(S.sum().item() / valid.sum().item() - 0.10) < 0.01
    S, D = make_sensor(CONDITIONS["tof8"], gt, valid, 7)
    assert float(D[S].max()) <= 4.0 * 1.5
