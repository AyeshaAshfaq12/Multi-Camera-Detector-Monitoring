"""Pretrained person detectors (COCO) with a Parquet detection cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

COLS = ["frame", "cam", "x1", "y1", "x2", "y2", "conf"]


class Detector:
    """Callable: list of BGR uint8 images -> list of (N, 5) arrays [x1, y1, x2, y2, conf], persons only."""

    def __init__(self, name: str, models_dir: Path, imgsz: int, conf: float):
        self.name, self.imgsz, self.conf = name, imgsz, conf
        models_dir.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        if name.startswith("frcnn"):
            import torchvision

            torch.hub.set_dir(str(models_dir / "torch"))
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
                weights="DEFAULT", box_score_thresh=conf
            ).eval()
            self.kind = "torchvision"
        else:
            from ultralytics import RTDETR, YOLO

            cls = RTDETR if name.startswith("rtdetr") else YOLO
            self.model = cls(str(models_dir / f"{name}.pt"))
            self.kind = "ultralytics"

    @torch.inference_mode()
    def __call__(self, imgs: Sequence[np.ndarray]) -> list[np.ndarray]:
        if self.kind == "ultralytics":
            res = self.model.predict(list(imgs), imgsz=self.imgsz, conf=self.conf, classes=[0], device="cpu", verbose=False)
            return [np.column_stack([r.boxes.xyxy.numpy(), r.boxes.conf.numpy()]).reshape(-1, 5) for r in res]
        x = [torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 for im in imgs]
        out = []
        for r in self.model(x):
            keep = r["labels"] == 1  # COCO person
            out.append(np.column_stack([r["boxes"][keep].numpy(), r["scores"][keep].numpy()]).reshape(-1, 5))
        return out


# Test-time augmentations: image -> (augmented image, function mapping boxes back to the original frame).
def tta_augment(name: str, img: np.ndarray, cfg: dict) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    h, w = img.shape[:2]
    if name == "flip":
        def back(b):
            b = b.copy()
            b[:, [0, 2]] = w - b[:, [2, 0]]
            return b
        return img[:, ::-1].copy(), back
    if name == "scale":
        s = cfg["scale"]
        def back(b):
            b = b.copy()
            b[:, :4] /= s
            return b
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), back
    if name == "photo":
        out = (img.astype(np.float32) * cfg["brightness"] - 128) * cfg["contrast"] + 128
        return np.clip(out, 0, 255).astype(np.uint8), lambda b: b
    raise ValueError(name)


TTA_NAMES = ["flip", "scale", "photo"]


def run(
    detector: Detector,
    jobs: Sequence[tuple[int, int]],
    load: Callable[[int, int], np.ndarray],
    out_path: Path,
    aug: str | None = None,
    tta_cfg: dict | None = None,
    batch: int = 4,
) -> pd.DataFrame:
    """Detect on (cam, frame) jobs and cache to Parquet. Re-running with an existing cache is a no-op."""
    if out_path.exists():
        return pd.read_parquet(out_path)
    rows = []
    for i in tqdm(range(0, len(jobs), batch), desc=out_path.stem, leave=False):
        chunk = jobs[i : i + batch]
        imgs, backs = [], []
        for cam, frame in chunk:
            img = load(cam, frame)
            if aug:
                img, back = tta_augment(aug, img, tta_cfg)
            else:
                back = lambda b: b  # noqa: E731
            imgs.append(img)
            backs.append(back)
        for (cam, frame), dets, back in zip(chunk, detector(imgs), backs):
            for d in back(dets):
                rows.append((frame, cam, *d[:5]))
    df = pd.DataFrame(rows, columns=COLS).astype({"frame": int, "cam": int})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return df
