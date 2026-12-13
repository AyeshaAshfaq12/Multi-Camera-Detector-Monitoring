# Can Overlapping Cameras Grade Each Other's Detectors?

A CCTV network has no labels, so nobody knows when a camera's person detector starts failing. This project
uses overlapping cameras as each other's check. It maps every detection onto the shared ground plane and
estimates each camera's precision and recall frame by frame from cross-camera agreement, with no labels.
It then tests those estimates against WILDTRACK ground truth and against synthetic camera faults.

Independent, self-directed work. For a plain-language walkthrough of the whole project, read
[docs/project-overview.md](docs/project-overview.md).

## Results

YOLO26-s on WILDTRACK: 7 cameras × 400 frames.

- **Estimation.** Agreement tracks each camera's true accuracy better than two single-camera baselines, which
  meets the pre-registered criterion. With crowd size held fixed, the recall advantage disappears and a small
  precision advantage remains.
- **Fault detection.** The score flags a degraded camera only when its recall has collapsed (low light and JPEG
  at the worst severity), the same as mean detector confidence. TTA consensus catches low light and noise
  earlier.
- **Camera count.** Precision estimates improve with every camera added, from ρ 0.15 with 2 cameras to 0.40 with 7.

| Spearman ρ with truth [95 % CI] | Agreement (ours) | Mean confidence | TTA consensus |
|---|---|---|---|
| Recall | **0.56** [0.54, 0.59] | 0.47 [0.45, 0.50] | 0.24 [0.21, 0.27] |
| Precision | **0.40** [0.37, 0.43] | 0.13 [0.10, 0.16] | 0.19 [0.15, 0.22] |
| Recall, crowd size controlled | 0.33 | 0.33 | 0.15 |
| Precision, crowd size controlled | **0.47** | 0.43 | 0.35 |

![Ground plane and camera health](results/figures/signature_ground_plane.png)

*Left: one frame seen from above, with each camera's detections, the cross-camera consensus and the ground
truth. Camera C6 is blurred. Right: per-camera health estimated without labels (top) and true F1 (bottom) as
C6's blur increases.*

All tables and figures are in [`results/`](results).

## Pre-Registration

The questions, metrics, parameters and success criterion were fixed before any result was computed. They live
in [`configs/default.yaml`](configs/default.yaml): confidence threshold 0.5, matching radius 50 cm, consensus
from 2 other cameras, 1,000-resample bootstrap over frames. Success meant beating both baselines' Spearman ρ
with non-overlapping 95 % intervals.

Three changes were made after inspecting the data and measuring compute, and before any result:

- Truth matching uses IoU ≥ 0.3 instead of 0.5. WILDTRACK boxes are narrower than detector boxes, so at 0.5
  only 63 % of correct pairs matched. The 0.5 results are in `results/rq1_estimation.csv` and give the same ranking.
- YOLO26-s replaces YOLO26-m plus two extra detectors, because the original set would have taken about 11 hours on CPU.
- The fault test uses 50 frames instead of 100, also for compute.

## Reproduce

**Requirements:** Python 3.11 or newer and about 20 GB of free disk space. No GPU is needed; the full run took
about 4 hours on a 22-thread CPU.

**1. Set up the environment**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**2. Run the unit tests** (no dataset needed)

```bash
python -m pytest -q
```

**3. Run the full study**

```bash
python -m mcdm all
```

This downloads WILDTRACK (6.8 GB) and the model weights, then runs five stages in order. Each stage can also
run on its own with `python -m mcdm <stage>`:

| Stage | What it does |
|---|---|
| `download` | Fetches and extracts WILDTRACK into `data/` |
| `geometry` | Checks the camera calibration and stops the run if it fails |
| `detect` | Runs the detector on clean and corrupted frames and caches the boxes in `cache/` |
| `evaluate` | Computes the four research questions and writes tables to `results/` |
| `figures` | Draws the figures into `results/figures/` |

Detections are cached, so re-running `evaluate` or `figures` takes minutes.

## Layout

```
├── configs/
│   └── default.yaml       Pre-registered parameters
├── src/mcdm/
│   ├── data.py            WILDTRACK download, calibration and annotations
│   ├── geometry.py        Image-to-ground mapping and camera visibility
│   ├── detectors.py       Detector wrapper, test-time augmentation, detection cache
│   ├── corruptions.py     Blur, low light, JPEG and noise faults
│   ├── estimator.py       Cross-camera precision and recall estimates
│   ├── baselines.py       Mean confidence and TTA consensus
│   ├── truth.py           True precision and recall from the annotations
│   ├── stats.py           Spearman, bootstrap, AUROC, partial correlation
│   ├── experiments.py     Geometry check, detection runs, research questions 1–4
│   ├── figures.py         Figures
│   └── __main__.py        Command-line entry point
├── tests/                 Unit tests on synthetic cameras
├── results/               Generated tables and figures
└── docs/                  Plain-language project overview
```

## Data

[WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) (Chavdarova et al., CVPR 2018), EPFL CVLab.
It is not redistributed here; `python -m mcdm download` fetches it from EPFL.
