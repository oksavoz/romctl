"""
Collect results/*.json into a summary table and the MSE-vs-rollout-step figure.

    uv run python experiments/dynabench/compare.py --L 22
    uv run python experiments/dynabench/compare.py --L 22 --include smoke short  # + smoke, sweeps

Writes results/summary_L<L>.md and figures/mse_vs_step_L<L>.png. Curves are medians over
test windows with an IQR band (means are dominated by the few diverging rollouts; they are
in the table). Reference lines: MSE = 1 (predicting zero) and 2 (decorrelated fields).
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"


def load(name: str, frame_dt: float, include: list[str]) -> list[dict]:
    recs = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name.startswith(("solver_checks", "summary")):
            continue
        r = json.loads(p.read_text())
        d = r.get("data", {})
        # results from before dataset names existed are all periodic KS
        if d.get("dataset", f"ks_L{d.get('L', 0):g}") != name:
            continue
        if d.get("frame_dt", frame_dt) != frame_dt:
            continue
        tagged = [t for t in ("smoke", "short") if t in r["name"]]
        if any(t not in include for t in tagged):
            continue
        recs.append(r)
    return recs


def stabilized(r: dict) -> bool:
    hp = r.get("hyperparameters", {})
    return bool(hp.get("noise", 0) or hp.get("zero_mean", False))


def label(r: dict) -> str:
    m = r["model"]
    if m in ("cnn", "resnet"):
        base = f"{m.upper() if m == 'cnn' else 'ResNet'} H={r['H']}"
        if stabilized(r):
            hp = r["hyperparameters"]
            base += f" σ={hp['noise']:g}" + (" zm" if hp.get("zero_mean") else "")
        return base
    if m.startswith("sindy") or m in ("galerkin", "pod-floor"):
        return f"{m} r={r['rank']}"
    return m


def fmt(x, nd=3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def table(recs: list[dict]) -> str:
    cols = [
        "model",
        "n_train",
        "1-step MSE",
        "16-step MSE (median / mean)",
        "VPT median",
        "# diverged",
        "fit s",
        "rollout ms/window",
        "params / terms",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rank = lambda r: (-r.get("vpt_median", 0), r.get("mse_step1_median", np.inf))  # noqa: E731
    for r in sorted(recs, key=rank):
        if r["model"] == "pod-floor":
            continue
        rollout = r.get("rollout_seconds_per_window")
        lines.append(
            "| "
            + " | ".join(
                [
                    label(r),
                    fmt(r.get("n_train")),
                    fmt(r.get("mse_step1_median")),
                    f"{fmt(r.get('mse_stepR_median'))} / {fmt(r.get('mse_stepR_mean'))}",
                    fmt(r.get("vpt_median")),
                    f"{r.get('n_diverged')}/{r.get('n_windows')}",
                    fmt(r.get("fit_seconds"), 4),
                    fmt(None if rollout is None else 1e3 * rollout),
                    fmt(r.get("n_params")),
                ]
            )
            + " |"
        )
    # one floor per rank (the bases at different n_train agree to ~2%): the largest n_train
    by_rank = {}
    for r in recs:
        if r["model"] == "pod-floor":
            if r["rank"] not in by_rank or r["n_train"] > by_rank[r["rank"]]["n_train"]:
                by_rank[r["rank"]] = r
    floors = list(by_rank.values())
    if floors:
        lines += [
            "",
            "POD projection floor (median MSE per frame): "
            + ", ".join(
                f"r={r['rank']} ({100 * r['energy_fraction']:.1f}%): {r['mse_median'][0]:.3g}"
                for r in sorted(floors, key=lambda r: r["rank"])
            ),
        ]
    return "\n".join(lines)


def figure(recs: list[dict], name: str, path: pathlib.Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Left: rollouts whose median stays bounded; right: the ones that blow up.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    steps = np.arange(1, 17)
    baselines = ("persistence", "climatology")
    for r in sorted(recs, key=lambda r: (r["model"] not in baselines, label(r))):
        if r["model"] == "pod-floor":
            continue
        med = np.array(r["mse_median"], float)
        bounded = bool(np.all(np.isfinite(med)) and med.max() < 10)
        panels = [axes[0], axes[1]] if r["model"] in baselines else [axes[0 if bounded else 1]]
        ls = "--" if r.get("H") == 1 and r["model"] in ("cnn", "resnet") else "-"
        if r["model"] in baselines:
            ls = ":"
        for ax in panels:
            (line,) = ax.plot(steps, med, ls, label=f"{label(r)} (n={r.get('n_train')})")
            if bounded:
                q25, q75 = np.array(r["mse_q25"], float), np.array(r["mse_q75"], float)
                ax.fill_between(steps, q25, q75, color=line.get_color(), alpha=0.12)
    for ax, ylim, title in (
        (axes[0], (1e-5, 20), "bounded rollouts"),
        (axes[1], (1e-5, 1e45), "rollouts that diverge"),
    ):
        for y, name in ((1, "predict 0"), (2, "decorrelated")):
            ax.axhline(y, color="0.5", lw=0.8, ls="-.")
            ax.text(16.2, y, name, va="center", fontsize=8, color="0.4")
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlabel("rollout step (frames, Δt = 1)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("MSE (normalized), median over test windows")
    titles = {"ks": "2D Kuramoto–Sivashinsky", "hks": "2D KS, instability confined to an ellipse"}
    system, _, rest = name.partition("_")
    fig.suptitle(f"{titles.get(system, system)}, {rest}")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument("--include", nargs="*", default=[], help="tags to include, e.g. smoke")
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    args = p.parse_args()

    name = args.data or f"ks_L{args.L:g}"
    tag = f"L{args.L:g}" if args.data is None else args.data
    recs = load(name, args.frame_dt, args.include)
    md = table(recs)
    print(md)
    (RESULTS / f"summary_{tag}.md").write_text(md + "\n")
    figure(recs, name, FIGURES / f"mse_vs_step_{tag}.png")


if __name__ == "__main__":
    main()
