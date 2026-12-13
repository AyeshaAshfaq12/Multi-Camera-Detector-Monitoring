"""Figures for the report and README."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import estimator  # noqa: E402
from .data import ROI_CM, position_to_ground  # noqa: E402
from .experiments import CAMS, Ctx, clean_table, load_dets, table  # noqa: E402

METHOD_LABEL = {"ours": "Multi-view agreement (ours)", "b1_conf": "B1 mean confidence", "b2_tta": "B2 TTA consensus"}
METHOD_COLOR = {"ours": "#1b6ca8", "b1_conf": "#d08c2b", "b2_tta": "#6a9a3a"}
CAM_COLORS = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 3]  # red is reserved for the faulty camera


def _save(fig, ctx: Ctx, name: str) -> None:
    fig.savefig(ctx.results(f"figures/{name}.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def ramp(ctx: Ctx, ctype: str = "blur") -> tuple[pd.DataFrame, int, list[list[int]], pd.DataFrame]:
    """Test frames in four quarters: clean, then severity 1, 2, 3 on one camera."""
    det = ctx.cfg["detectors"]["primary"]
    clean = clean_table(ctx, det)
    fc = int(clean.groupby("cam").n_pseudo.mean().idxmax())  # best-overlapped camera
    test = ctx.split("test")
    quarters = [list(q) for q in np.array_split(test, 4)]
    clean_dets = load_dets(ctx, det)
    parts = [clean_dets[clean_dets.frame.isin(quarters[0])]]
    for s in (1, 2, 3):
        fd = load_dets(ctx, det, f"{ctype}-s{s}-c{fc}")
        q = quarters[s]
        parts.append(pd.concat([clean_dets[clean_dets.frame.isin(q) & (clean_dets.cam != fc)], fd[fd.frame.isin(q)]]))
    dets = pd.concat(parts)
    tab = table(ctx, dets, test, CAMS)
    tab["severity"] = tab.frame.map({f: s for s, q in enumerate(quarters) for f in q})
    return tab, fc, quarters, dets


def signature(ctx: Ctx) -> None:
    tab, fc, quarters, dets = ramp(ctx)
    frame = quarters[3][len(quarters[3]) // 2]
    cfg = ctx.cfg
    prep = estimator.prepare(dets[dets.frame == frame], ctx.cameras, cfg["tau"])
    fp = estimator.frame_points(prep).get(frame)

    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.28, 0.86])
    x0, x1, y0, y1 = ROI_CM
    ax.add_patch(plt.Rectangle((x0 / 100, y0 / 100), (x1 - x0) / 100, (y1 - y0) / 100, fill=False, ls="--", lw=0.8, color="0.5"))
    gt = position_to_ground(np.array([p.position_id for p in ctx.ds.persons(frame)]))
    ax.scatter(gt[:, 0] / 100, gt[:, 1] / 100, marker="x", s=28, c="k", lw=1, label="Ground truth", zorder=4)
    for c in CAMS:
        pts = fp.xy.get(c, np.empty((0, 2))) / 100
        faulty = c == fc
        ax.scatter(pts[:, 0], pts[:, 1], s=40 if faulty else 14, color="#d62728" if faulty else CAM_COLORS[c % len(CAM_COLORS)],
                   marker="s" if faulty else "o", alpha=1 if faulty else 0.7, zorder=5 if faulty else 3,
                   edgecolor="k" if faulty else "none", lw=0.5, label=f"C{c + 1}" + (" (blurred)" if faulty else ""))
    allp = np.concatenate([fp.xy[c] for c in fp.xy])
    labels = np.concatenate([np.full(len(fp.xy[c]), c) for c in fp.xy])
    cents, support = estimator._clusters(allp, labels, cfg["radius_cm"])
    pseudo = cents[support >= cfg["k"]] / 100
    ax.scatter(pseudo[:, 0], pseudo[:, 1], s=180, facecolor="none", edgecolor="#555", lw=1, label=f"Consensus (≥{cfg['k']} cams)", zorder=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Ground plane, frame {frame}\nC{fc + 1} at blur severity 3", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    ax2 = fig.add_axes([0.47, 0.56, 0.51, 0.38])
    ax3 = fig.add_axes([0.47, 0.08, 0.51, 0.38], sharex=ax2)
    order = {f: i for i, f in enumerate(ctx.split("test"))}
    for c in CAMS:
        g = tab[tab.cam == c].sort_values("frame")
        xi = g.frame.map(order)
        sm = lambda s: s.rolling(5, min_periods=1, center=True).mean()  # noqa: E731
        kw = dict(color="#d62728", lw=2.2, zorder=5) if c == fc else dict(color=CAM_COLORS[c % len(CAM_COLORS)], lw=0.9, alpha=0.6)
        ax2.plot(xi, sm(g.health), **kw, label=f"C{c + 1}")
        ax3.plot(xi, sm(g.f1_true), **kw)
    for ax_ in (ax2, ax3):
        for s, q in enumerate(quarters):
            ax_.axvspan(order[q[0]] - 0.5, order[q[-1]] + 0.5, color="#d62728", alpha=0.05 * s, lw=0)
        ax_.set_ylim(0, 1.02)
    for s, q in enumerate(quarters):
        ax2.text((order[q[0]] + order[q[-1]]) / 2, 1.04, "clean" if s == 0 else f"severity {s}", ha="center", fontsize=8, transform=ax2.get_xaxis_transform())
    ax2.set_ylabel("Estimated health\n(no labels)")
    ax3.set_ylabel("True F1\n(ground truth)")
    ax3.set_xlabel("Test frame (one every 2 s)")
    ax2.legend(fontsize=7, ncol=7, loc="lower left", frameon=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    _save(fig, ctx, "signature_ground_plane")


def scatter(ctx: Ctx) -> None:
    det = ctx.cfg["detectors"]["primary"]
    tab = clean_table(ctx, det)
    methods = [m for m in ["ours", "b1_conf", "b2_tta"] if m in tab or m == "ours"]
    fig, axes = plt.subplots(2, len(methods), figsize=(3.4 * len(methods), 6.4), squeeze=False)
    rq1 = pd.read_csv(ctx.path("results") / "rq1_estimation.csv")
    for i, (target, true_col) in enumerate([("recall", "rec_true"), ("precision", "prec_true")]):
        for j, m in enumerate(methods):
            col = {"ours": "rec_hat" if target == "recall" else "prec_hat"}.get(m, m)
            ax = axes[i, j]
            rng = np.random.default_rng(0)
            jit = rng.uniform(-0.01, 0.01, len(tab))
            ax.scatter(tab[col] + jit, tab[true_col] - jit, s=4, alpha=0.25, color=METHOD_COLOR[m], lw=0)
            r = rq1[(rq1.detector == det) & (rq1.truth_iou == ctx.cfg["truth_iou"]) & (rq1.target == target) & (rq1.method == m)].iloc[0]
            ax.set_title(f"{METHOD_LABEL[m]}\nρ = {r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]", fontsize=9)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel(f"Estimated {target}" if m == "ours" else "Score")
            if j == 0:
                ax.set_ylabel(f"True {target}")
            if m == "ours":
                ax.plot([0, 1], [0, 1], ls=":", color="0.4", lw=0.8)
    fig.suptitle(f"Per camera-frame estimates against ground truth ({det}, 7 × 400 camera-frames)", fontsize=10)
    fig.tight_layout()
    _save(fig, ctx, "rq1_scatter")


def faults(ctx: Ctx) -> None:
    df = pd.read_csv(ctx.path("results") / "rq2_faults.csv")
    types = list(ctx.cfg["faults"]["severities"])
    fig, axes = plt.subplots(1, len(types), figsize=(3.2 * len(types), 3.2), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), types):
        g = df[df.ctype == t].sort_values("severity")
        for m in ["ours", "b1_conf", "b2_tta"]:
            ax.plot(g.severity, g[f"auroc_{m}"], marker="o", color=METHOD_COLOR[m], label=METHOD_LABEL[m])
            ax.fill_between(g.severity, g[f"auroc_{m}_lo"], g[f"auroc_{m}_hi"], color=METHOD_COLOR[m], alpha=0.15, lw=0)
        ax.axhline(ctx.cfg["faults"]["flag_auroc"], ls="--", color="0.5", lw=0.8)
        ax.axhline(0.5, ls=":", color="0.7", lw=0.8)
        ax.set_title(t, fontsize=10)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Severity")
        ax.set_ylim(0.3, 1.01)
    np.atleast_1d(axes)[0].set_ylabel("AUROC, flagging the degraded camera")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    _save(fig, ctx, "rq2_fault_auroc")


def sweeps(ctx: Ctx) -> None:
    cc = pd.read_csv(ctx.path("results") / "rq3_camera_count.csv")
    sw = pd.read_csv(ctx.path("results") / "rq3_sweeps.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for target, color in [("recall", "#1b6ca8"), ("precision", "#a83a1b")]:
        ax = axes[0]
        ax.plot(cc.n_cams, cc[f"rho_{target}_mean"], marker="o", color=color, label=target)
        ax.fill_between(cc.n_cams, cc[f"rho_{target}_min"], cc[f"rho_{target}_max"], color=color, alpha=0.15, lw=0)
        for ax, p in zip(axes[1:], ["radius_cm", "k"]):
            g = sw[sw.param == p]
            ax.plot(g.value, g[f"rho_{target}"], marker="o", color=color, label=target)
    axes[0].set_xlabel("Number of cameras (mean, min-max over subsets)")
    axes[1].set_xlabel("Matching radius r (cm)")
    axes[2].set_xlabel("Consensus threshold k (other cameras)")
    axes[0].set_ylabel("Spearman ρ with truth")
    axes[2].set_xticks(sorted(sw[sw.param == "k"].value.unique()))
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, ctx, "rq3_sweeps")


def make_all(ctx: Ctx) -> None:
    for fn in (scatter, faults, sweeps, signature):
        print(f"[figures] {fn.__name__}")
        fn(ctx)
