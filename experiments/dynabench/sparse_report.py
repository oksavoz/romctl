"""
Figures and table for the sparsity study (run_sparse.py, run_trapping.py, sparsity.py).

    uv run python experiments/dynabench/sparse_report.py --L 22 --n-train 100

figures/sparse_pareto_L22.png      validation mean VPT vs active terms, per rank, every
                                   method's threshold scan; POD dashed, Fourier solid
figures/sparse_coefs_L22.png       fitted vs exact Galerkin coefficients of the
                                   selection-rule (masked) model at the largest rank
results/sparse_summary_L22.md      test-set table of the selected models next to the
                                   earlier references
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from . import data as D
except ImportError:
    import data as D

RESULTS = D.HERE / "results"
FIGURES = D.HERE / "figures"

# Reference categorical palette (dataviz skill, light mode), fixed order per method.
COLORS = {
    "stlsq": "#257de0",
    "stlsq_rel": "#f47230",
    "sr3_l0": "#00b894",
    "sr3_l1": "#f2a600",
    "ens_sr3": "#ee7fac",
    "masked_stlsq": "#008a17",
    "masked": "#6a4ce2",
    "dense": "#191919",
}
LABELS = {
    "stlsq": "STLSQ (abs. threshold)",
    "stlsq_rel": "STLSQ (rel. threshold)",
    "sr3_l0": "SR3-L0",
    "sr3_l1": "SR3-L1",
    "ens_sr3": "E-SINDy (SR3-L0 bags)",
    "masked_stlsq": "symmetry support + STLSQ",
    "masked": "symmetry support",
    "dense": "dense least squares",
}
TEXT2 = "#666666"


def load_scans(L: float, n: int) -> dict:
    scans = {}
    for path in glob.glob(str(RESULTS / f"sparse_*_r*_L{L:g}_dt1_n{n}.json")):
        d = json.loads(pathlib.Path(path).read_text())
        scans[(d["basis"], d["rank"])] = d
    return scans


def pareto(scans: dict, L: float, persistence_vpt: float | None):
    ranks = sorted({r for _, r in scans})
    fig, axes = plt.subplots(1, len(ranks), figsize=(4.6 * len(ranks), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, ranks):
        for basis, ls in (("pod", "--"), ("fourier", "-")):
            d = scans.get((basis, r))
            if not d:
                continue
            by = {}
            for row in d["scan"]:
                by.setdefault(row["method"], []).append(row)
            for m, rows in by.items():
                rows = sorted(rows, key=lambda s: s["n_active"])
                x = [max(s["n_active"], 1) for s in rows]
                y = [s["val_vpt_mean"] for s in rows]
                single = len(rows) == 1
                ax.plot(
                    x,
                    y,
                    ls="none" if single else ls,
                    lw=2,
                    marker="D" if m in ("dense", "masked") else "o",
                    ms=8 if single else 4.5,
                    mfc=COLORS[m] if basis == "fourier" else "white",
                    mec=COLORS[m],
                    color=COLORS[m],
                    label=f"{LABELS[m]}, {basis.upper() if basis == 'pod' else 'Fourier'}",
                )
        ax.set_xscale("log")
        ax.set_title(f"rank {r}", fontsize=11)
        ax.set_xlabel("active terms")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if persistence_vpt is not None:
            ax.axhline(persistence_vpt, color=TEXT2, lw=1, ls=":")
            ax.text(
                ax.get_xlim()[0],
                persistence_vpt,
                " persistence",
                color=TEXT2,
                va="bottom",
                fontsize=8,
            )
        if (("fourier", r)) in scans and scans[("fourier", r)].get("mask_terms"):
            ax.axvline(scans[("fourier", r)]["mask_terms"], color="#c8c8c8", lw=1)
    axes[0].set_ylabel("validation mean VPT (frames)")
    h, lab = axes[-1].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        f"KS L = {L:g}: forecast skill vs sparsity (filled / solid: Fourier basis; "
        "open / dashed: POD; grey line: size of the symmetry support)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f"sparse_pareto_L{L:g}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


def coef_figure(L: float, n: int):
    """Fitted masked-model coefficients against the exact Galerkin ones, same basis."""
    from bases import quadratic_coefficients
    from galerkin import KSRHS, GalerkinRHS
    from run_sindy import POD

    paths = sorted(
        glob.glob(str(D.HERE / "checkpoints" / f"sparse-fourier-masked_r*_L{L:g}_dt1_n{n}*.npz"))
    )
    if not paths:
        print("no masked checkpoint")
        return
    path = max(paths, key=lambda p: int(p.split("_r")[1].split("_")[0]))
    z = np.load(path)
    r = z["Xi"].shape[0]
    red = object.__new__(POD)
    red.U, red.scale, red.mean, red.rank = z["modes"], z["scale"], z["mean"], r
    red.shape = (int(np.sqrt(z["modes"].shape[0])),) * 2
    data = D.load(L, n_train=1)
    from run_sindy import Library

    lib = Library(r)
    Xg = quadratic_coefficients(GalerkinRHS(red, KSRHS(L, red.shape[0], data.std)), r, lib.I, lib.J)
    Xi = z["Xi"]
    act = Xi != 0
    lin = np.zeros_like(act)
    lin[:, 1 : 1 + r] = True
    # modes are energy-ranked: "edge" terms involve a mode in the last quarter of the basis
    edge_mode = np.arange(r) >= 3 * r // 4
    col_edge = np.concatenate([[False], edge_mode, edge_mode[lib.I] | edge_mode[lib.J]])
    edge = col_edge[None, :] | edge_mode[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, sel, title in ((axes[0], lin, "linear terms"), (axes[1], ~lin, "quadratic terms")):
        for e, c, lab in (
            (False, "#257de0", "modes 1 to 3r/4 only"),
            (True, "#f47230", "involves a mode beyond 3r/4"),
        ):
            m = act & sel & (edge == e)
            ax.scatter(Xg[m], Xi[m], s=6, color=c, alpha=0.6, lw=0, label=f"{lab} ({m.sum()})")
        lim = np.abs(np.concatenate([Xg[act & sel], Xi[act & sel]])).max() * 1.05
        ax.plot([-lim, lim], [-lim, lim], color=TEXT2, lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("exact POD-Galerkin coefficient")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("fitted coefficient (symmetry-support SINDy)")
    fig.suptitle(
        f"KS L = {L:g}, Fourier basis rank {r}, n_train = {n}: fitted vs exact", fontsize=10
    )
    fig.tight_layout()
    out = FIGURES / f"sparse_coefs_L{L:g}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)
    q = act & ~lin
    rel = np.linalg.norm(Xi[q] - Xg[q]) / np.linalg.norm(Xg[q])
    inner = q & ~edge
    rel_in = np.linalg.norm(Xi[inner] - Xg[inner]) / np.linalg.norm(Xg[inner])
    ln = act & lin
    rel_lin = np.linalg.norm(Xi[ln] - Xg[ln]) / np.linalg.norm(Xg[ln])
    return {
        "rank": r,
        "rel_err_quadratic": rel,
        "rel_err_quadratic_inner": rel_in,
        "rel_err_linear": rel_lin,
        "checkpoint": pathlib.Path(path).name,
    }


def table(L: float) -> str:
    rows = []
    pats = ["sparse-*", "sindy-cont_r110_*", "resnet_*_stab", "persistence_*", "podfloor_*"]
    for pat in pats:
        for path in sorted(glob.glob(str(RESULTS / f"{pat}.json"))):
            d = json.loads(pathlib.Path(path).read_text())
            if "smoke" in d["name"] or d.get("data", {}).get("L", L) != L:
                continue
            rows.append(d)
    lines = [
        "| result | n_train | rank | step-1 median | step-16 median | VPT median (mean) "
        "| diverged | active terms | fit s | rollout ms/window |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in sorted(rows, key=lambda d: -d.get("vpt_mean", 0)):
        lines.append(
            f"| {d['name']} | {d.get('n_train', '')} | {d.get('rank', '')} | "
            f"{d['mse_step1_median']:.2g} | {d['mse_stepR_median']:.3g} | "
            f"{d['vpt_median']:g} ({d['vpt_mean']:.2f}) | {d['n_diverged']} | "
            f"{d.get('n_active_terms', d.get('n_params', ''))} | "
            f"{d.get('fit_seconds', 0):.0f} | {1000 * d.get('rollout_seconds_per_window', 0):.2g} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=100)
    args = p.parse_args()
    scans = load_scans(args.L, args.n_train)
    pers = RESULTS / f"persistence_L{args.L:g}_dt1.json"
    pv = json.loads(pers.read_text())["vpt_mean"] if pers.exists() else None
    if scans:
        pareto(scans, args.L, pv)
    info = coef_figure(args.L, args.n_train)
    md = table(args.L)
    if info:
        md += "\n\nCoefficients of the masked model vs exact Galerkin: " + json.dumps(info)
    (RESULTS / f"sparse_summary_L{args.L:g}.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
