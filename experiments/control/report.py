"""
Markdown tables from results/*.json, written to results/summary.md and printed.

    uv run python experiments/control/report.py
"""

from __future__ import annotations

import json

import numpy as np
from common import LABELS, RESULTS


def _load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _g(x, fmt=".3g"):
    if x is None:
        return "—"
    if isinstance(x, float) and not np.isfinite(x):
        return "diverged"
    return format(x, fmt)


def identification(systems):
    lines = ["## Identification", ""]
    rows = []
    for s in systems:
        r = _load(f"identify_{s}.json")
        if r is None:
            continue
        fs, fm = r["forecast_steps"], r["forecast_multisine"]
        rows.append(
            [
                s,
                f"{r['n_train']} × {r['n_samples'] // r['n_train']}",
                _g(r["coef_rel_error"], ".1e"),
                f"{r['spurious']} / {r['missed']} (of {r['n_true']})",
                f"{_g(fs['sindy']['median_nrmse'])} / {_g(fs['dmdc']['median_nrmse'])}",
                f"{_g(fm['sindy']['median_nrmse'])} / {_g(fm['dmdc']['median_nrmse'])}",
                f"{_g(fs['sindy']['median_vpt'])} / {_g(fs['dmdc']['median_vpt'])}"
                f" (of {fs['sindy']['window']:g})",
            ]
        )
    lines.append(
        _table(
            [
                "system",
                "train trajectories × samples",
                "coef. rel. error",
                "spurious / missed",
                "NRMSE steps (SINDYc / DMDc)",
                "NRMSE multisine (SINDYc / DMDc)",
                "VPT steps (SINDYc / DMDc)",
            ],
            rows,
        )
    )
    for key, xname, xkey in (
        ("noise_sweep", "noise", "noise"),
        ("length_sweep", "one trajectory of length", "train_length"),
        ("count_sweep", "trajectories (length 20)", "n_train"),
    ):
        lines += ["", f"### SINDYc vs {xname}", ""]
        rows = []
        for s in systems:
            r = _load(f"identify_{s}.json")
            if r is None:
                continue
            for row in r[key]:
                rows.append(
                    [
                        s,
                        _g(row[xkey], "g"),
                        _g(row["coef_rel_error"], ".1e"),
                        f"{row['spurious']} / {row['missed']}",
                        _g(row["forecast_steps"]["median_nrmse"]),
                        _g(row["forecast_steps"]["median_vpt"]),
                    ]
                )
        lines.append(
            _table(["system", xname, "coef. rel. error", "spurious / missed", "NRMSE", "VPT"], rows)
        )
    return lines


def control(systems):
    lines = ["## Control", ""]
    for s in systems:
        r = _load(f"control_{s}.json")
        if r is None:
            continue
        for task, spec in r["tasks"].items():
            lines += [
                f"### {s}, {task} task (|u| <= {spec['u_max']:g}, t_end = {spec['t_end']:g})",
                "",
            ]
            rows = []
            for label, run in spec["runs"].items():
                if label == "none":
                    kind, model = "none", "none"
                else:
                    kind, model = label.split("_", 1)
                if run.get("design_failed"):
                    rows.append([kind.upper(), LABELS[model], "design failed", "", "", "", ""])
                    continue
                rows.append(
                    [
                        kind.upper() if kind != "none" else "—",
                        LABELS[model],
                        _g(run["settle_time"]) if run["settled"] else "not settled",
                        _g(run["final_error"], ".1e"),
                        _g(run["cost"]),
                        _g(run.get("rho_true")),
                        _g(1e3 * run["mpc_mean_solve_s"], ".0f")
                        if "mpc_mean_solve_s" in run
                        else "",
                    ]
                )
            lines.append(
                _table(
                    [
                        "controller",
                        "model",
                        "settling time",
                        "final ‖x − x_ref‖",
                        "cost J",
                        "rho(A - BK), true lin.",
                        "MPC solve [ms]",
                    ],
                    rows,
                )
            )
            lines.append("")
        if "sweep" in r:
            lines += [f"### {s}, large task: settling time vs actuator bound", ""]
            bounds = sorted({row["u_max"] for row in r["sweep"]})
            ctrls = list(dict.fromkeys(row["controller"] for row in r["sweep"]))
            rows = []
            for c in ctrls:
                kind, model = c.split("_", 1)
                cells = []
                for b in bounds:
                    row = next(x for x in r["sweep"] if x["controller"] == c and x["u_max"] == b)
                    cells.append(_g(row["settle_time"]) if row.get("settled") else "✗")
                rows.append([f"{kind.upper()} {LABELS[model]}"] + cells)
            lines.append(_table(["controller"] + [f"{b:g}" for b in bounds], rows))
            lines.append("")
    return lines


def horizon():
    r = _load("control_duffing_horizon.json")
    if r is None:
        return []
    lines = ["### duffing, large task: MPC (true model) settling time vs horizon and bound", ""]
    bounds = sorted({row["u_max"] for row in r["rows"]})
    rows = []
    for N in sorted({row["horizon"] for row in r["rows"]}):
        cells = []
        for b in bounds:
            row = next(x for x in r["rows"] if x["horizon"] == N and x["u_max"] == b)
            cells.append(_g(row["settle_time"]) if row.get("settled") else "✗")
        rows.append([f"N = {N} ({N * 0.1:g} time units)"] + cells)
    lines.append(_table(["horizon"] + [f"u_max {b:g}" for b in bounds], rows))
    return lines + [""]


def power_balance():
    r = _load("power_balance.json")
    if r is None:
        return []
    lines = [
        "## Power-balance constrained SINDYc (exploratory)",
        "",
        "Exact checks on the true triad: "
        + ", ".join(f"{k} = {v:.2g}" for k, v in r["checks"].items()),
        "",
        "Median over noise seeds, except: max eig L_s is the largest over seeds, bounded the",
        "smallest (fraction of 10 long random-input rollouts of the model that stay bounded).",
        "",
    ]
    groups = {}
    for row in r["rows"]:
        groups.setdefault((row["n_train"], row["noise"], row["method"]), []).append(row)
    rows = []
    for (n, noise, method), g in groups.items():

        def med(k):
            return float(np.median([x[k] for x in g]))

        rows.append(
            [
                n,
                _g(noise, "g"),
                method,
                len(g),
                _g(med("coef_rel_error"), ".1e"),
                _g(med("spurious"), "g"),
                _g(med("energy_violation"), ".1e"),
                _g(max(x["max_eig_Ls"] for x in g), "+.2f"),
                _g(med("median_forecast_nrmse")),
                _g(med("injected_power_rel_error"), ".1e"),
                _g(min(x["bounded_fraction"] for x in g), ".1f"),
            ]
        )
    lines.append(
        _table(
            [
                "train traj.",
                "noise",
                "method",
                "seeds",
                "coef. rel. error",
                "spurious",
                "max abs(a·Q(a,a))",
                "max eig L_s",
                "NRMSE",
                "P_in rel. error",
                "bounded",
            ],
            rows,
        )
    )
    return lines


def main():
    systems = ["duffing", "triad"]
    lines = ["# Results summary (generated by report.py)", ""]
    lines += identification(systems) + [""] + control(systems) + horizon() + power_balance()
    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
