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


def load(L: float, frame_dt: float, include: list[str]) -> list[dict]:
    recs = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name.startswith(("solver_checks", "summary")):
            continue
        r = json.loads(p.read_text())
        d = r.get("data", {})
        if d.get("L") != L or d.get("frame_dt", frame_dt) != frame_dt:
            continue
        tagged = [t for t in ("smoke", "short") if t in r["name"]]
        if any(t not in include for t in tagged):
            continue
        recs.append(r)
    return recs


def label(r: dict) -> str:
    m = r["model"]
    if m in ("cnn", "resnet"):
        return f"{m.upper() if m == 'cnn' else 'ResNet'} H={r['H']}"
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
    for r in sorted(recs, key=lambda r: r.get("mse_stepR_median", np.inf)):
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
    floors = [r for r in recs if r["model"] == "pod-floor"]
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


def figure(recs: list[dict], L: float, path: pathlib.Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    steps = np.arange(1, 17)
    for r in sorted(recs, key=lambda r: label(r)):
        if r["model"] == "pod-floor":
            continue
        med = np.array(r["mse_median"], float)
        ls = "--" if r.get("H") == 1 and r["model"] in ("cnn", "resnet") else "-"
        if r["model"] == "persistence":
            ls = ":"
        (line,) = ax.plot(steps, med, ls, label=f"{label(r)} (n={r.get('n_train')})")
        ax.fill_between(steps, r["mse_q25"], r["mse_q75"], color=line.get_color(), alpha=0.12)
    for y, name in ((1, "predict 0"), (2, "decorrelated")):
        ax.axhline(y, color="0.5", lw=0.8, ls="-.")
        ax.text(16.2, y, name, va="center", fontsize=8, color="0.4")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 20)
    ax.set_xlabel("rollout step (frames, Δt = 1)")
    ax.set_ylabel("MSE (normalized), median over test windows")
    ax.set_title(f"2D Kuramoto–Sivashinsky, L = {L:g}")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument("--include", nargs="*", default=[], help="tags to include, e.g. smoke")
    args = p.parse_args()

    recs = load(args.L, args.frame_dt, args.include)
    md = table(recs)
    print(md)
    (RESULTS / f"summary_L{args.L:g}.md").write_text(md + "\n")
    figure(recs, args.L, FIGURES / f"mse_vs_step_L{args.L:g}.png")


if __name__ == "__main__":
    main()
