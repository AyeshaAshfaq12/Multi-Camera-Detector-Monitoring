"""True per-camera, per-frame precision and recall against WILDTRACK annotations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .data import N_CAMS, Wildtrack


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (N, 4) and (M, 4) x1, y1, x2, y2 boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match_count(dets: np.ndarray, gts: np.ndarray, thr: float) -> int:
    if len(dets) == 0 or len(gts) == 0:
        return 0
    M = iou(dets, gts)
    rows, cols = linear_sum_assignment(-M)
    return int((M[rows, cols] >= thr).sum())


def gt_boxes(ds: Wildtrack, frames: Sequence[int]) -> dict[tuple[int, int], np.ndarray]:
    """(frame, cam) -> annotated boxes visible in that view."""
    out = {}
    for t in frames:
        persons = ds.persons(t)
        for c in range(N_CAMS):
            b = np.array([p.boxes[c] for p in persons]).reshape(-1, 4)
            out[(t, c)] = b[b[:, 0] >= 0]
    return out


def truth(prepared: pd.DataFrame, gts: dict[tuple[int, int], np.ndarray], frames: Sequence[int], cams: Sequence[int], thr: float) -> pd.DataFrame:
    """Per (frame, cam): n_det, n_gt, tp, true precision, true recall."""
    groups = {key: g[["x1", "y1", "x2", "y2"]].to_numpy() for key, g in prepared.groupby(["frame", "cam"])}
    rows = []
    for t in frames:
        for c in cams:
            d = groups.get((t, c), np.empty((0, 4)))
            g = gts[(t, c)]
            tp = match_count(d, g, thr)
            rows.append((t, c, len(d), len(g), tp, tp / len(d) if len(d) else np.nan, tp / len(g) if len(g) else np.nan))
    return pd.DataFrame(rows, columns=["frame", "cam", "n_det", "n_gt", "tp", "prec_true", "rec_true"])
