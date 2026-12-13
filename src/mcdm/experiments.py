"""Pipeline stages: geometry gate, detection runs and the four research questions."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from . import baselines, estimator, geometry, stats
from .corruptions import CORRUPTIONS
from .data import N_CAMS, Wildtrack, _find_root, position_to_ground
from .detectors import TTA_NAMES, Detector, run
from .truth import gt_boxes, truth

CAMS = list(range(N_CAMS))
METHODS = {"ours": ("rec_hat", "prec_hat", "health"), "b1_conf": ("b1_conf",) * 3, "b2_tta": ("b2_tta",) * 3}


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Ctx:
    cfg: dict
    root: Path = field(default_factory=Path.cwd)

    def path(self, key: str) -> Path:
        return self.root / self.cfg["paths"][key]

    @cached_property
    def ds(self) -> Wildtrack:
        root = _find_root(self.path("data"))
        if root is None:
            raise SystemExit("WILDTRACK not found; run `python -m mcdm download` first")
        return Wildtrack(root)

    @property
    def cameras(self):
        return self.ds.cameras

    @property
    def frames(self) -> list[int]:
        return self.ds.frames

    @cached_property
    def gts(self):
        return gt_boxes(self.ds, self.frames)

    def split(self, name: str) -> list[int]:
        f = self.cfg["faults"]
        a, b = f[f"{name}_frames"]
        return self.frames[a:b : f.get(f"{name}_step", 1)]

    def cache(self, det: str, cond: str, aug: str | None = None) -> Path:
        return self.path("cache") / det / (f"{cond}_{aug}.parquet" if aug else f"{cond}.parquet")

    def results(self, name: str) -> Path:
        p = self.path("results") / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def fault_conditions(cfg: dict):
    for ctype, sevs in cfg["faults"]["severities"].items():
        for s, val in enumerate(sevs, 1):
            for fc in CAMS:
                yield ctype, s, val, fc, f"{ctype}-s{s}-c{fc}"


# ---------------------------------------------------------------- geometry gate


def geometry_check(ctx: Ctx) -> dict:
    gate = ctx.cfg["geometry_gate"]
    rt, foot_err, inside = [], [], []
    xs, ys = np.meshgrid(np.arange(-300, 900, 50.0), np.arange(-900, 2700, 50.0))
    grid = np.column_stack([xs.ravel(), ys.ravel()])
    for cam in ctx.cameras:
        g = grid[geometry.visible(cam, grid)]
        uv, _ = geometry.ground_to_image(cam, g)
        rt.append(np.linalg.norm(geometry.image_to_ground(cam, uv) - g, axis=1))
    for t in ctx.frames:
        for p in ctx.ds.persons(t):
            gpos = position_to_ground(p.position_id)
            for c, cam in enumerate(ctx.cameras):
                b = p.boxes[c]
                if b[0] < 0:
                    continue
                foot_err.append(np.linalg.norm(geometry.image_to_ground(cam, geometry.foot_points(b))[0] - gpos))
                u = geometry.ground_to_image(cam, gpos[None])[0][0, 0]
                inside.append(b[0] <= u <= b[2])
    rt, foot_err = np.concatenate(rt), np.array(foot_err)
    out = {
        "roundtrip_max_cm": float(rt.max()),
        "foot_error_median_cm": float(np.median(foot_err)),
        "foot_error_p90_cm": float(np.percentile(foot_err, 90)),
        "position_inside_box_rate": float(np.mean(inside)),
        "n_boxes": int(len(foot_err)),
    }
    out["passed"] = bool(
        out["roundtrip_max_cm"] <= gate["roundtrip_cm"]
        and out["foot_error_median_cm"] <= gate["median_cm"]
        and out["position_inside_box_rate"] >= gate["inside_box_rate"]
    )
    ctx.results("geometry_check.json").write_text(json.dumps(out, indent=2))
    return out


def require_geometry(ctx: Ctx) -> None:
    p = ctx.path("results") / "geometry_check.json"
    res = json.loads(p.read_text()) if p.exists() else geometry_check(ctx)
    if not res["passed"]:
        raise SystemExit(f"Geometry gate failed: {res}")


# ---------------------------------------------------------------- detection


def loader(ctx: Ctx, ctype: str | None = None, val: float | None = None):
    seed = ctx.cfg["seed"]

    def load(cam: int, frame: int) -> np.ndarray:
        img = ctx.ds.image(cam, frame)
        if ctype:
            img = CORRUPTIONS[ctype](img, val, np.random.default_rng([seed, cam, frame]))
        return img

    # A fault condition covers 100 frames of one camera (~600 MB), reused by the original and 3 TTA passes.
    return lru_cache(maxsize=None)(load) if ctype else load


def detect(ctx: Ctx, detectors: list[str] | None = None) -> None:
    require_geometry(ctx)
    cfg = ctx.cfg
    dc = cfg["detectors"]
    all_jobs = [(c, t) for t in ctx.frames for c in CAMS]
    test = ctx.split("test")
    for name in detectors or dc["all"]:
        det = Detector(name, ctx.path("models"), dc["imgsz"], dc["cache_conf"])
        primary = name == dc["primary"]
        print(f"[detect] {name}: clean")
        run(det, all_jobs, loader(ctx), ctx.cache(name, "clean"))
        if not primary:
            continue
        for aug in TTA_NAMES:
            print(f"[detect] {name}: clean, TTA {aug}")
            run(det, all_jobs, loader(ctx), ctx.cache(name, "clean", aug), aug, cfg["tta"])
        conds = list(fault_conditions(cfg))
        for i, (ctype, _, val, fc, cond) in enumerate(conds, 1):
            print(f"[detect] {name}: fault {cond} ({i}/{len(conds)})")
            jobs = [(fc, t) for t in test]
            load = loader(ctx, ctype, val)  # one cached loader: each frame is corrupted once for all 4 passes
            run(det, jobs, load, ctx.cache(name, cond))
            for aug in TTA_NAMES:
                run(det, jobs, load, ctx.cache(name, cond, aug), aug, cfg["tta"])


# ---------------------------------------------------------------- per camera-frame tables


def table(ctx: Ctx, dets: pd.DataFrame, frames, cams, r=None, k=None, augs=None, with_truth=True) -> pd.DataFrame:
    """Per (frame, cam): truth, multi-view estimates and baselines."""
    cfg = ctx.cfg
    r = cfg["radius_cm"] if r is None else r
    k = cfg["k"] if k is None else k
    prep = estimator.prepare(dets[dets.frame.isin(frames)], ctx.cameras, cfg["tau"])
    out = estimator.estimate(prep, frames, cams, ctx.cameras, r, k)
    out = out.merge(baselines.mean_confidence(prep, frames, cams), on=["frame", "cam"])
    if augs is not None:
        out = out.merge(baselines.tta_consensus(prep, augs, frames, cams, cfg["tau"]), on=["frame", "cam"])
    if with_truth:
        tr = truth(prep, ctx.gts, frames, cams, cfg["truth_iou"])
        tr["f1_true"] = estimator.health(tr.rec_true, tr.prec_true)
        for thr in cfg.get("truth_iou_sensitivity", []):
            s = truth(prep, ctx.gts, frames, cams, thr)
            tr[f"rec_true_iou{round(thr * 100)}"], tr[f"prec_true_iou{round(thr * 100)}"] = s.rec_true, s.prec_true
        out = out.merge(tr, on=["frame", "cam"])
    return out


def load_dets(ctx: Ctx, det: str, cond: str = "clean", aug: str | None = None) -> pd.DataFrame | None:
    p = ctx.cache(det, cond, aug)
    return pd.read_parquet(p) if p.exists() else None


def clean_table(ctx: Ctx, det: str) -> pd.DataFrame | None:
    p = ctx.path("cache") / "tables" / f"{det}_clean.parquet"
    if p.exists():
        return pd.read_parquet(p)
    dets = load_dets(ctx, det)
    if dets is None:
        return None
    augs = [load_dets(ctx, det, "clean", a) for a in TTA_NAMES]
    tab = table(ctx, dets, ctx.frames, CAMS, augs=None if any(a is None for a in augs) else augs)
    p.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(p, index=False)
    return tab


# ---------------------------------------------------------------- RQ1


def rq1(ctx: Ctx) -> pd.DataFrame:
    b = ctx.cfg["bootstrap"]
    rows = []
    for det in ctx.cfg["detectors"]["all"]:
        tab = clean_table(ctx, det)
        if tab is None:
            print(f"[rq1] skipping {det}: no detections cached")
            continue
        truths = [(ctx.cfg["truth_iou"], "")] + [(t, f"_iou{round(t * 100)}") for t in ctx.cfg.get("truth_iou_sensitivity", [])]
        for (truth_iou, sfx), target in itertools.product(truths, ["recall", "precision"]):
            true_col = ("rec_true" if target == "recall" else "prec_true") + sfx
            for method, cols in METHODS.items():
                col = cols[0] if target == "recall" else cols[1]
                if col not in tab:
                    continue
                x, y = tab[col].to_numpy(float), tab[true_col].to_numpy(float)
                n = int((~(np.isnan(x) | np.isnan(y))).sum())
                rho = stats.bootstrap(tab, lambda d: stats.spearman(d[col].to_numpy(float), d[true_col].to_numpy(float)), b["n"], b["ci"], ctx.cfg["seed"])
                err = stats.bootstrap(tab, lambda d: stats.mae(d[col].to_numpy(float), d[true_col].to_numpy(float)), b["n"], b["ci"], ctx.cfg["seed"])
                per_cam = [stats.spearman(g[col].to_numpy(float), g[true_col].to_numpy(float)) for _, g in tab.groupby("cam")]
                rows.append({
                    "detector": det, "truth_iou": truth_iou, "target": target, "method": method,
                    "rho": rho[0], "rho_lo": rho[1], "rho_hi": rho[2],
                    "mae": err[0], "mae_lo": err[1], "mae_hi": err[2],
                    "rho_within_cam_mean": float(np.nanmean(per_cam)), "n": n,
                })
        summary = {
            "detector": det,
            "true_precision_mean": float(tab.prec_true.mean()), "true_recall_mean": float(tab.rec_true.mean()),
            "undefined_rec_hat": int(tab.rec_hat.isna().sum()), "undefined_prec_hat": int(tab.prec_hat.isna().sum()),
            "camera_frames": len(tab),
        }
        ctx.results(f"rq1_{det}_summary.json").write_text(json.dumps(summary, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(ctx.results("rq1_estimation.csv"), index=False)
    return df


# ---------------------------------------------------------------- RQ2


def fault_rows(ctx: Ctx, det: str) -> pd.DataFrame:
    """Per (fault condition, test frame, camera): fault scores of every method and true metrics."""
    p = ctx.path("cache") / "tables" / f"{det}_faults.parquet"
    if p.exists():
        return pd.read_parquet(p)
    cfg = ctx.cfg
    test, ref = ctx.split("test"), ctx.split("reference")
    clean = clean_table(ctx, det)
    ref_med = clean[clean.frame.isin(ref)].groupby("cam")[["health", "b1_conf", "b2_tta"]].median()
    clean_dets = load_dets(ctx, det)
    clean_augs = [load_dets(ctx, det, "clean", a) for a in TTA_NAMES]
    parts = []
    for ctype, s, _, fc, cond in tqdm(list(fault_conditions(cfg)), desc="faults"):
        fd = load_dets(ctx, det, cond)
        fa = [load_dets(ctx, det, cond, a) for a in TTA_NAMES]
        if fd is None or any(a is None for a in fa):
            continue
        swap = lambda base, new: pd.concat([base[(base.cam != fc) & base.frame.isin(test)], new])  # noqa: E731
        tab = table(ctx, swap(clean_dets, fd), test, CAMS, augs=[swap(a, b) for a, b in zip(clean_augs, fa)])
        for m in ["health", "b1_conf", "b2_tta"]:
            tab[f"fs_{m}"] = tab.cam.map(ref_med[m]) - tab[m]
        tab = tab.assign(ctype=ctype, severity=s, fault_cam=fc, is_faulty=tab.cam == fc)
        parts.append(tab)
    df = pd.concat(parts, ignore_index=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return df


def rq2(ctx: Ctx) -> pd.DataFrame:
    cfg, b = ctx.cfg, ctx.cfg["bootstrap"]
    det = cfg["detectors"]["primary"]
    df = fault_rows(ctx, det)
    clean = clean_table(ctx, det)
    test = ctx.split("test")
    clean_test = clean[clean.frame.isin(test)].groupby("cam")[["rec_true", "prec_true", "f1_true"]].mean()
    rows = []
    for (ctype, s), g in df.groupby(["ctype", "severity"]):
        faulty = g[g.is_faulty]
        row = {
            "ctype": ctype, "severity": s, "value": cfg["faults"]["severities"][ctype][s - 1],
            "true_recall_faulty": float(faulty.rec_true.mean()),
            "true_recall_clean": float(clean_test.rec_true.mean()),
            "true_f1_faulty": float(faulty.f1_true.mean()),
            "true_f1_clean": float(clean_test.f1_true.mean()),
        }
        for m, name in [("health", "ours"), ("b1_conf", "b1_conf"), ("b2_tta", "b2_tta")]:
            col = f"fs_{m}"
            fn = lambda d: stats.auroc(d.loc[d.is_faulty, col].to_numpy(float), d.loc[~d.is_faulty, col].to_numpy(float))  # noqa: E731
            a = stats.bootstrap(g, fn, b["n"], b["ci"], cfg["seed"])
            top = g.assign(v=g[col].fillna(-np.inf)).sort_values("v").groupby(["fault_cam", "frame"]).tail(1)
            row |= {f"auroc_{name}": a[0], f"auroc_{name}_lo": a[1], f"auroc_{name}_hi": a[2],
                    f"top1_{name}": float((top.cam == top.fault_cam).mean())}
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["ctype", "severity"])
    out.to_csv(ctx.results("rq2_faults.csv"), index=False)
    thr = cfg["faults"]["flag_auroc"]
    flagged = []
    for ctype, g in out.groupby("ctype"):
        r = {"ctype": ctype}
        for name in ["ours", "b1_conf", "b2_tta"]:
            hit = g[g[f"auroc_{name}"] >= thr].severity
            r[f"first_flagged_{name}"] = int(hit.min()) if len(hit) else None
        flagged.append(r)
    pd.DataFrame(flagged).to_csv(ctx.results("rq2_first_flagged.csv"), index=False)
    return out


# ---------------------------------------------------------------- RQ3


def _rhos(tab: pd.DataFrame) -> dict:
    return {
        "rho_recall": stats.spearman(tab.rec_hat.to_numpy(float), tab.rec_true.to_numpy(float)),
        "rho_precision": stats.spearman(tab.prec_hat.to_numpy(float), tab.prec_true.to_numpy(float)),
        "mae_recall": stats.mae(tab.rec_hat.to_numpy(float), tab.rec_true.to_numpy(float)),
        "mae_precision": stats.mae(tab.prec_hat.to_numpy(float), tab.prec_true.to_numpy(float)),
    }


def rq3(ctx: Ctx) -> None:
    cfg = ctx.cfg
    det = cfg["detectors"]["primary"]
    dets = load_dets(ctx, det)
    clean = clean_table(ctx, det)[["frame", "cam", "rec_true", "prec_true"]]
    prep = estimator.prepare(dets, ctx.cameras, cfg["tau"])

    def est(cams, r, k):
        e = estimator.estimate(prep, ctx.frames, cams, ctx.cameras, r, k)
        return _rhos(e.merge(clean, on=["frame", "cam"]))

    rows = []
    for m in tqdm(range(2, N_CAMS + 1), desc="camera count"):
        for sub in itertools.combinations(CAMS, m):
            rows.append({"n_cams": m, "cams": "".join(str(c + 1) for c in sub), **est(list(sub), cfg["radius_cm"], cfg["k"])})
    pd.DataFrame(rows).to_csv(ctx.results("rq3_camera_subsets.csv"), index=False)
    agg = pd.DataFrame(rows).groupby("n_cams").agg(
        rho_recall_mean=("rho_recall", "mean"), rho_recall_min=("rho_recall", "min"), rho_recall_max=("rho_recall", "max"),
        rho_precision_mean=("rho_precision", "mean"), rho_precision_min=("rho_precision", "min"), rho_precision_max=("rho_precision", "max"),
        n_subsets=("cams", "count"),
    )
    agg.reset_index().to_csv(ctx.results("rq3_camera_count.csv"), index=False)

    sweep = [{"param": "radius_cm", "value": r, **est(CAMS, r, cfg["k"])} for r in cfg["radius_sweep_cm"]]
    sweep += [{"param": "k", "value": k, **est(CAMS, cfg["radius_cm"], k)} for k in cfg["k_sweep"]]
    pd.DataFrame(sweep).to_csv(ctx.results("rq3_sweeps.csv"), index=False)


# ---------------------------------------------------------------- RQ4


def rq4(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for det in ctx.cfg["detectors"]["all"]:
        tab = clean_table(ctx, det)
        if tab is None:
            continue
        tab = tab.assign(crowd=tab.n_gt.astype(float), bin=pd.qcut(tab.n_gt, 3, labels=["low", "mid", "high"], duplicates="drop"))
        crowd = tab.crowd.to_numpy()
        for target, true_col in [("recall", "rec_true"), ("precision", "prec_true")]:
            y = tab[true_col].to_numpy(float)
            for method, cols in METHODS.items():
                col = cols[0] if target == "recall" else cols[1]
                if col not in tab:
                    continue
                x = tab[col].to_numpy(float)
                row = {
                    "detector": det, "target": target, "method": method,
                    "rho": stats.spearman(x, y),
                    "rho_score_crowd": stats.spearman(x, crowd), "rho_truth_crowd": stats.spearman(y, crowd),
                    "partial_rho_given_crowd": stats.partial_spearman(x, y, crowd),
                }
                for name, g in tab.groupby("bin", observed=True):
                    row[f"rho_{name}_crowd"] = stats.spearman(g[col].to_numpy(float), g[true_col].to_numpy(float))
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ctx.results("rq4_density.csv"), index=False)
    return df


def evaluate(ctx: Ctx) -> None:
    require_geometry(ctx)
    print("[evaluate] RQ1"); rq1(ctx)
    print("[evaluate] RQ2"); rq2(ctx)
    print("[evaluate] RQ3"); rq3(ctx)
    print("[evaluate] RQ4"); rq4(ctx)
