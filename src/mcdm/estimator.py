"""Multi-view consensus estimator of per-camera precision and recall (no labels)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from . import geometry
from .data import N_CAMS, Camera


def prepare(dets: pd.DataFrame, cameras: Sequence[Camera], tau: float) -> pd.DataFrame:
    """Keep detections >= tau, add ground point (gx, gy) and per-camera visibility (v0..v6), drop those outside the ROI."""
    d = dets[dets.conf >= tau].copy()
    g = np.full((len(d), 2), np.nan)
    for c, cam in enumerate(cameras):
        m = (d.cam == c).to_numpy()
        if m.any():
            g[m] = geometry.image_to_ground(cam, geometry.foot_points(d.loc[m, ["x1", "y1", "x2", "y2"]].to_numpy()))
    d["gx"], d["gy"] = g[:, 0], g[:, 1]
    d = d[geometry.in_roi(g)].reset_index(drop=True)
    xy = d[["gx", "gy"]].to_numpy()
    for c, cam in enumerate(cameras):
        d[f"v{c}"] = geometry.visible(cam, xy)
    return d


@dataclass
class FramePoints:
    xy: dict[int, np.ndarray]   # cam -> (n, 2) ground points
    vis: dict[int, np.ndarray]  # cam -> (n, N_CAMS) visibility of those points


def frame_points(prepared: pd.DataFrame) -> dict[int, FramePoints]:
    vcols = [f"v{c}" for c in range(N_CAMS)]
    out = {}
    for frame, g in prepared.groupby("frame", sort=False):
        by = {c: gc for c, gc in g.groupby("cam")}
        out[frame] = FramePoints(
            {c: gc[["gx", "gy"]].to_numpy() for c, gc in by.items()},
            {c: gc[vcols].to_numpy() for c, gc in by.items()},
        )
    return out


def _clusters(P: np.ndarray, labels: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Complete-linkage clusters cut at r. Returns centroids and the number of distinct cameras supporting each."""
    if len(P) == 0:
        return np.empty((0, 2)), np.empty(0, dtype=int)
    cl = np.ones(1, dtype=int) if len(P) == 1 else fcluster(linkage(P, "complete"), r, "distance")
    ids = np.unique(cl)
    cents = np.array([P[cl == i].mean(0) for i in ids])
    support = np.array([len(np.unique(labels[cl == i])) for i in ids])
    return cents, support


def _matched(a: np.ndarray, b: np.ndarray, r: float) -> int:
    """One-to-one matches between point sets a and b within distance r."""
    if len(a) == 0 or len(b) == 0:
        return 0
    D = cdist(a, b)
    rows, cols = linear_sum_assignment(np.where(D <= r, D, 1e9))
    return int((D[rows, cols] <= r).sum())


def estimate_frame(
    fp: FramePoints, cams: Sequence[int], cameras: Sequence[Camera], r: float, k: int
) -> dict[int, tuple[float, float, int, int]]:
    """For each camera in `cams`: (recall_hat, precision_hat, n_pseudo_visible, n_checkable), leave-one-out."""
    empty2, emptyv = np.empty((0, 2)), np.empty((0, N_CAMS), dtype=bool)
    out = {}
    for c in cams:
        others = [o for o in cams if o != c]
        if not others:
            out[c] = (np.nan, np.nan, 0, 0)
            continue
        P = np.concatenate([fp.xy.get(o, empty2) for o in others])
        L = np.concatenate([np.full(len(fp.xy.get(o, empty2)), o) for o in others])
        own = fp.xy.get(c, empty2)
        own_vis = fp.vis.get(c, emptyv)

        cents, support = _clusters(P, L, r)
        pseudo = cents[support >= min(k, len(others))]
        pseudo = pseudo[geometry.visible(cameras[c], pseudo)] if len(pseudo) else pseudo
        rec = _matched(pseudo, own, r) / len(pseudo) if len(pseudo) else np.nan

        checkable = own_vis[:, others].any(1) if len(own) else np.zeros(0, dtype=bool)
        if checkable.any() and len(P):
            supported = cdist(own[checkable], P).min(1) <= r
            prec = supported.mean()
        elif checkable.any():
            prec = 0.0
        else:
            prec = np.nan
        out[c] = (rec, prec, len(pseudo), int(checkable.sum()))
    return out


def health(rec: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """Estimated F1; falls back to whichever of the two is defined."""
    rec, prec = np.asarray(rec, float), np.asarray(prec, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(rec + prec > 0, 2 * rec * prec / (rec + prec), 0.0)
    f1 = np.where(np.isnan(rec), prec, np.where(np.isnan(prec), rec, f1))
    return f1


def estimate(
    prepared: pd.DataFrame, frames: Sequence[int], cams: Sequence[int], cameras: Sequence[Camera], r: float, k: int
) -> pd.DataFrame:
    """Per (frame, cam) estimates for the given camera subset."""
    fps = frame_points(prepared[prepared.cam.isin(cams)])
    empty = FramePoints({}, {})
    rows = []
    for t in frames:
        for c, (rec, prec, npv, nck) in estimate_frame(fps.get(t, empty), cams, cameras, r, k).items():
            rows.append((t, c, rec, prec, npv, nck))
    df = pd.DataFrame(rows, columns=["frame", "cam", "rec_hat", "prec_hat", "n_pseudo", "n_checkable"])
    df["health"] = health(df.rec_hat, df.prec_hat)
    return df
