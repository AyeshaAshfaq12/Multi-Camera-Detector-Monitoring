"""Unit tests on synthetic cameras; no dataset needed."""

import numpy as np
import pandas as pd

from mcdm import estimator, geometry, stats
from mcdm.data import Camera, position_to_ground
from mcdm.truth import iou, match_count


def down_camera(name: str, cx: float, cy: float, h: float = 1000.0) -> Camera:
    """Camera at (cx, cy, h) cm looking straight down; sees about ±9.6 m × ±5.4 m."""
    R = np.diag([1.0, -1.0, -1.0])
    return Camera(name, np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]]), np.zeros(5),
                  np.array([np.pi, 0.0, 0.0]), -R @ np.array([cx, cy, h]))


CAMS = [down_camera(f"S{i}", 300 + 20 * i, 0 + 10 * i) for i in range(7)]
PEOPLE = np.array([[100.0, -100], [300, 0], [500, 200], [200, 300], [400, -300]])


def boxes_for(cam: Camera, xy: np.ndarray) -> np.ndarray:
    """Boxes whose bottom-centre is exactly the projected foot point."""
    uv, _ = geometry.ground_to_image(cam, xy)
    return np.column_stack([uv[:, 0] - 20, uv[:, 1] - 80, uv[:, 0] + 20, uv[:, 1]])


def dets(per_cam: dict[int, np.ndarray]) -> pd.DataFrame:
    rows = [(0, c, *b, 0.9) for c, xy in per_cam.items() for b in boxes_for(CAMS[c], xy)]
    return pd.DataFrame(rows, columns=["frame", "cam", "x1", "y1", "x2", "y2", "conf"])


def test_position_grid():
    assert np.allclose(position_to_ground(0), [-300, -900])
    assert np.allclose(position_to_ground(481), [-297.5, -897.5])


def test_homography_roundtrip():
    cam = CAMS[0]
    uv, front = geometry.ground_to_image(cam, PEOPLE)
    assert front.all()
    assert np.allclose(geometry.image_to_ground(cam, uv), PEOPLE, atol=1e-6)
    assert np.allclose(geometry.image_to_ground(cam, geometry.foot_points(boxes_for(cam, PEOPLE))), PEOPLE, atol=1e-6)


def test_visibility_and_roi():
    assert geometry.visible(CAMS[0], np.array([[300.0, 0], [5000, 0]])).tolist() == [True, False]
    assert geometry.in_roi(np.array([[0.0, 0], [-400, 0]])).tolist() == [True, False]


def test_perfect_agreement():
    prep = estimator.prepare(dets({c: PEOPLE for c in range(7)}), CAMS, 0.5)
    est = estimator.estimate(prep, [0], list(range(7)), CAMS, r=50, k=2)
    assert np.allclose(est.rec_hat, 1) and np.allclose(est.prec_hat, 1)


def test_missed_and_false_detections():
    per_cam = {c: PEOPLE for c in range(7)}
    per_cam[3] = np.vstack([PEOPLE[:2], [[700.0, 2000]]])  # misses 3 people, adds one far false positive
    prep = estimator.prepare(dets(per_cam), CAMS, 0.5)
    est = estimator.estimate(prep, [0], list(range(7)), CAMS, r=50, k=2).set_index("cam")
    assert np.isclose(est.loc[3, "rec_hat"], 2 / 5)
    # The false positive at y = 20 m is outside every other camera's view, so it is not checkable.
    assert np.isclose(est.loc[3, "prec_hat"], 1.0)
    assert np.allclose(est.drop(3).rec_hat, 1)


def test_health_fallback():
    assert np.allclose(estimator.health([1.0, np.nan, 0.5], [0.5, 0.8, np.nan]), [2 / 3, 0.8, 0.5])


def test_truth_matching():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    assert np.isclose(iou(a, a).diagonal(), 1).all()
    assert match_count(a, a + 1, 0.5) == 2
    assert match_count(a, a + 8, 0.5) == 0


def test_stats():
    assert stats.auroc(np.array([2.0, 3]), np.array([0.0, 1])) == 1.0
    assert stats.auroc(np.array([1.0]), np.array([1.0])) == 0.5
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x, y = z + rng.normal(size=500) * 0.1, z + rng.normal(size=500) * 0.1
    assert stats.spearman(x, y) > 0.9
    assert abs(stats.partial_spearman(x, y, z)) < 0.2
