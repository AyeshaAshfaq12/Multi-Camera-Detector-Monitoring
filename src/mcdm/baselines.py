"""Single-view label-free baselines: mean confidence (B1) and TTA consensus (B2, CCS-style)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .truth import iou


def mean_confidence(prepared: pd.DataFrame, frames: Sequence[int], cams: Sequence[int]) -> pd.DataFrame:
    m = prepared.groupby(["frame", "cam"]).conf.mean()
    idx = pd.MultiIndex.from_product([frames, cams], names=["frame", "cam"])
    return m.reindex(idx, fill_value=0.0).rename("b1_conf").reset_index()


def tta_consensus(
    prepared: pd.DataFrame, augs: Sequence[pd.DataFrame], frames: Sequence[int], cams: Sequence[int], tau: float
) -> pd.DataFrame:
    """Mean over the camera's detections of the mean best-match IoU across augmented copies (0 if no detections)."""
    orig = {k: g[["x1", "y1", "x2", "y2"]].to_numpy() for k, g in prepared.groupby(["frame", "cam"])}
    aug_maps = [
        {k: g[["x1", "y1", "x2", "y2"]].to_numpy() for k, g in a[a.conf >= tau].groupby(["frame", "cam"])} for a in augs
    ]
    rows = []
    for t in frames:
        for c in cams:
            d = orig.get((t, c))
            if d is None or len(d) == 0:
                rows.append((t, c, 0.0))
                continue
            per_aug = []
            for am in aug_maps:
                a = am.get((t, c))
                per_aug.append(iou(d, a).max(1) if a is not None and len(a) else np.zeros(len(d)))
            rows.append((t, c, float(np.mean(per_aug))))
    return pd.DataFrame(rows, columns=["frame", "cam", "b2_tta"])
