"""WILDTRACK download and loading: calibration, annotations and frames."""

from __future__ import annotations

import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

N_CAMS = 7
IMG_W, IMG_H = 1920, 1080
CALIB_NAMES = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]

# Ground grid: 480 x 1440 cells of 2.5 cm, origin (-300, -900) cm.
GRID_W, GRID_H, CELL_CM = 480, 1440, 2.5
ORIGIN_CM = (-300.0, -900.0)
ROI_CM = (ORIGIN_CM[0], ORIGIN_CM[0] + GRID_W * CELL_CM, ORIGIN_CM[1], ORIGIN_CM[1] + GRID_H * CELL_CM)


@dataclass(frozen=True)
class Camera:
    name: str
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]


@dataclass(frozen=True)
class Person:
    person_id: int
    position_id: int
    boxes: np.ndarray  # (N_CAMS, 4) xmin, ymin, xmax, ymax; rows of -1 when not in view


def position_to_ground(position_id: int | np.ndarray) -> np.ndarray:
    """WILDTRACK positionID -> ground (x, y) in cm."""
    p = np.asarray(position_id)
    return np.stack([ORIGIN_CM[0] + CELL_CM * (p % GRID_W), ORIGIN_CM[1] + CELL_CM * (p // GRID_W)], axis=-1)


def download(url: str, size_bytes: int, data_dir: Path) -> Path:
    """Download (resumable) and extract WILDTRACK; return the dataset root."""
    data_dir.mkdir(parents=True, exist_ok=True)
    root = _find_root(data_dir)
    if root is not None:
        return root
    zpath = data_dir / "raw" / "Wildtrack_dataset_full.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    have = zpath.stat().st_size if zpath.exists() else 0
    if have < size_bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        with urllib.request.urlopen(req) as r, open(zpath, "ab") as f, tqdm(
            total=size_bytes, initial=have, unit="B", unit_scale=True, desc="WILDTRACK"
        ) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    if zpath.stat().st_size != size_bytes:
        raise RuntimeError(f"{zpath} is {zpath.stat().st_size} bytes, expected {size_bytes}; delete it and retry")
    _extract(zpath, data_dir)
    root = _find_root(data_dir)
    if root is None:
        raise RuntimeError(f"Image_subsets not found under {data_dir} after extraction")
    return root


def _extract(zpath: Path, data_dir: Path) -> None:
    """Extract, repairing member offsets.

    The WILDTRACK zip (> 4 GB, made on macOS) stores 32-bit header offsets without ZIP64 records, so standard
    readers look in the wrong place. The true offset is the stored one modulo 2**32 plus a multiple of 2**32;
    pick the candidate whose local header carries the right name. zipfile still checks each member's CRC.
    """
    with zipfile.ZipFile(zpath) as z, open(zpath, "rb") as f:
        size = zpath.stat().st_size
        for m in tqdm(z.infolist(), desc="extract"):
            if m.filename.startswith("__MACOSX") or m.filename.endswith(".DS_Store"):
                continue
            name = m.filename.encode("utf-8" if m.flag_bits & 0x800 else "cp437")
            for off in range(m.header_offset % 2**32, size, 2**32):
                f.seek(off)
                head = f.read(30 + len(name))
                if head[:4] == b"PK\x03\x04" and head[30:] == name:
                    m.header_offset = off
                    m._end_offset = None  # derived from the broken offsets; CRC still verifies the data
                    break
            else:
                raise RuntimeError(f"cannot locate {m.filename} in {zpath}")
            z.extract(m, data_dir)


def _find_root(data_dir: Path) -> Path | None:
    for p in [data_dir, *data_dir.glob("*"), *data_dir.glob("*/*")]:
        if (p / "Image_subsets").is_dir() and (p / "annotations_positions").is_dir():
            return p
    return None


class Wildtrack:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.cameras = [self._load_camera(n) for n in CALIB_NAMES]
        ann = sorted((self.root / "annotations_positions").glob("*.json"))
        self.frames = [int(p.stem) for p in ann]
        self._ann_paths = dict(zip(self.frames, ann))

    def _load_camera(self, name: str) -> Camera:
        fs = cv2.FileStorage(str(self.root / "calibrations" / "intrinsic_zero" / f"intr_{name}.xml"), cv2.FILE_STORAGE_READ)
        K = fs.getNode("camera_matrix").mat()
        dist = fs.getNode("distortion_coefficients").mat()
        fs.release()
        ext = ET.parse(self.root / "calibrations" / "extrinsic" / f"extr_{name}.xml").getroot()
        rvec = np.array(ext.find("rvec").text.split(), dtype=float)
        tvec = np.array(ext.find("tvec").text.split(), dtype=float)
        dist = np.zeros(5) if dist is None else dist.ravel().astype(float)
        return Camera(name, K.astype(float), dist, rvec, tvec)

    def persons(self, frame: int) -> list[Person]:
        out = []
        for e in json.loads(self._ann_paths[frame].read_text()):
            boxes = -np.ones((N_CAMS, 4))
            for v in e["views"]:
                boxes[v["viewNum"]] = [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]
            out.append(Person(int(e["personID"]), int(e["positionID"]), boxes))
        return out

    def image_path(self, cam: int, frame: int) -> Path:
        return self.root / "Image_subsets" / f"C{cam + 1}" / f"{frame:08d}.png"

    def image(self, cam: int, frame: int) -> np.ndarray:
        img = cv2.imread(str(self.image_path(cam, frame)))
        if img is None:
            raise FileNotFoundError(self.image_path(cam, frame))
        return img
