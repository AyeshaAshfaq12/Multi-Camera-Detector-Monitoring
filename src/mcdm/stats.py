"""Statistics: Spearman with frame-bootstrap intervals, AUROC, partial Spearman."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m]).statistic)


def mae(x: np.ndarray, y: np.ndarray) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    return float(np.abs(x[m] - y[m]).mean()) if m.any() else np.nan


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability a positive scores above a negative (ties count half)."""
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y with z partialled out (on ranks)."""
    m = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    if m.sum() < 4:
        return np.nan
    rx, ry, rz = (rankdata(v[m]) for v in (x, y, z))
    A = np.column_stack([np.ones(m.sum()), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def bootstrap(df: pd.DataFrame, fn, n: int, ci: float, seed: int) -> tuple[float, float, float]:
    """Point estimate and percentile interval of fn(df), resampling whole frames with replacement."""
    point = fn(df)
    frames = df.frame.unique()
    groups = df.groupby("frame").indices
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(frames, len(frames))
        vals.append(fn(df.iloc[np.concatenate([groups[f] for f in pick])]))
    vals = np.array(vals, float)
    lo, hi = np.nanpercentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, float(lo), float(hi)
