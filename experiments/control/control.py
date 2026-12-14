"""
Closed-loop control of the true plants, with LQR and SINDy-MPC built from the true
model (known answer), the identified SINDYc model and DMDc.

Every controller is built the same way from a discrete-time model on the control
interval DT_CONTROL (romctl.control): LQR from the model linearized at the target,
saturated to the actuator bound; MPC on the model, with the same weights, the
bound as a constraint and the LQR terminal weight. The plant is always the true
system, advanced with zero-order hold by simulate_closed_loop.

Tasks (the target is an unstable equilibrium in both systems):

- small: start from a small perturbation of the target. Linear regime.
- large: start from the state the instability saturates in, i.e. the controller
  is switched on late. Duffing: the bottom of a well, with the actuator bound below
  the static force needed to push over the barrier, so the controller must pump
  energy. Triad: the saturated island state.
- sweep: the large task over a range of actuator bounds.

    uv run python experiments/control/control.py [--systems duffing triad] [--no-sweep]
    uv run python experiments/control/control.py --horizon-study   # Duffing MPC diagnostic

Writes results/control_<system>.json and figures.
"""

from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
from common import (
    COLORS,
    DT_CONTROL,
    INK2,
    LABELS,
    RESULTS,
    config,
    dataset,
    fit_dmdc_model,
    fit_sindyc,
    plot_style,
    save_json,
)

from romctl.control.closed_loop import simulate_closed_loop, zero_controller
from romctl.control.discrete import RK4Discretization
from romctl.control.lqr import LQRController
from romctl.control.mpc import MPCController
from romctl.systems.inputs import random_steps

N_SUB = 2  # RK4 substeps per control interval in the prediction models
SETTLE_TOL = 1e-2  # |x - x_ref| below this for the rest of the run counts as settled
MODELS = ("true", "sindy", "dmdc", "dmdc_local")

# Local identification data for the linear baseline: short runs from small
# perturbations of the target with small random steps held one control interval,
# so the data stays in the linear regime of the (unstable) target.
LOCAL = {"n": 20, "length": 1.0, "perturbation": 0.02, "amplitude": 0.05}

TASKS = {
    "duffing": {
        "Q": np.eye(2),
        "R": 0.1 * np.eye(1),
        "horizon": 40,  # 4 time units, about one oscillation period in a well
        "small": {"perturbation": 0.1, "u_max": 0.5, "t_end": 15.0},
        "large": {"u_max": 0.25, "t_end": 40.0},
        "sweep": [0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
    },
    "triad": {
        "Q": np.eye(6),
        "R": 0.1 * np.eye(1),
        "horizon": 20,  # 2 time units, ~4 e-folding times of the instability
        "small": {"perturbation": 0.05, "u_max": 1.0, "t_end": 15.0},
        "large": {"u_max": 0.3, "t_end": 25.0},
        "sweep": [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0],
    },
}


def target(system) -> np.ndarray:
    return system.laminar_equilibrium() if hasattr(system, "laminar_equilibrium") else np.zeros(2)


def local_data(system, x_ref: np.ndarray, dt: float) -> list:
    """Short trajectories near `x_ref`, sampled every `dt` (see LOCAL)."""
    rng = np.random.default_rng(2)
    t = np.arange(0.0, LOCAL["length"] + dt / 2, dt)
    trajs = []
    for _ in range(LOCAL["n"]):
        x0 = x_ref + LOCAL["perturbation"] * rng.standard_normal(x_ref.shape)
        u = random_steps(rng, 0.0, t[-1], system.n_control, LOCAL["amplitude"], DT_CONTROL)
        trajs.append(simulate_closed_loop(system, x0, lambda tk, x, u=u: u(tk), t))
    return trajs


def saturated_state(system, x_ref: np.ndarray) -> np.ndarray:
    """Where the instability ends up without control: a free run from x_ref nudged off it."""
    nudge = 1e-3 * np.random.default_rng(0).standard_normal(x_ref.shape)
    t = np.arange(0.0, 200.0 + DT_CONTROL / 2, DT_CONTROL)
    traj = simulate_closed_loop(system, x_ref + nudge, zero_controller(system.n_control), t)
    return traj.states[-1]


def metrics(traj, x_ref, Q, R, u_ref):
    e = traj.states - x_ref
    err = np.linalg.norm(e, axis=1)
    outside = np.nonzero(err >= SETTLE_TOL)[0]
    settled = bool(err[-1] < SETTLE_TOL)
    settle_time = None
    if settled:
        settle_time = float(traj.t[outside[-1] + 1] - traj.t[0]) if outside.size else 0.0
    du = traj.u - u_ref
    cost = float(
        np.sum(np.einsum("ki,ij,kj->k", e, Q, e) + np.einsum("ki,ij,kj->k", du, R, du)) * DT_CONTROL
    )
    return {
        "settled": settled,
        "settle_time": settle_time,
        "final_error": float(err[-1]),
        "cost": cost,
        "max_abs_u": float(np.abs(traj.u).max()),
    }


def make_controller(kind, model, x_ref, task, u_max, true_lin):
    """LQR or MPC on `model`: (controller, design info), or (None, info) if the design fails."""
    Q, R = task["Q"], task["R"]
    info = {}
    try:
        lqr = LQRController(model, x_ref, Q, R, -u_max, u_max)
    except (np.linalg.LinAlgError, ValueError) as e:
        lqr = None
        info["lqr_design_error"] = str(e)
    if lqr is not None:
        A, B = true_lin
        info.update(
            {
                "u_ref": lqr.u_ref,
                "operating_point_residual": lqr.residual,
                "rho_model": float(np.abs(lqr.eigs).max()),
                # The same gain on the true plant's linearization at the target.
                "rho_true": float(np.abs(np.linalg.eigvals(A - B @ lqr.K)).max()),
            }
        )
    if kind == "lqr":
        return lqr, info
    mpc = MPCController(
        model,
        x_ref,
        Q,
        R,
        horizon=task["horizon"],
        u_min=-u_max,
        u_max=u_max,
        terminal="lqr" if lqr is not None else "Q",
    )
    return mpc, info


def run_case(system, models, kind, name, x0, x_ref, task, u_max, t_end, true_lin, u_ref_true):
    t = np.arange(0.0, t_end + DT_CONTROL / 2, DT_CONTROL)
    if name == "none":
        ctrl, info = zero_controller(system.n_control), {}
    else:
        ctrl, info = make_controller(kind, models[name], x_ref, task, u_max, true_lin)
    if ctrl is None:
        return {"design_failed": True, **info}, None
    start = time.perf_counter()
    traj = simulate_closed_loop(system, x0, ctrl, t)
    out = {
        **metrics(traj, x_ref, task["Q"], task["R"], u_ref_true),
        **info,
        "wall_s": time.perf_counter() - start,
    }
    if isinstance(ctrl, MPCController):
        st = ctrl.stats
        out.update(
            {
                "mpc_mean_solve_s": float(np.mean([s["solve_time_s"] for s in st])),
                "mpc_max_solve_s": float(np.max([s["solve_time_s"] for s in st])),
                "mpc_mean_iter": float(np.mean([s["n_iter"] for s in st])),
                "mpc_failures": int(sum(not s["success"] for s in st)),
            }
        )
    return out, traj


def run(system_name: str, sweep: bool) -> dict:
    cfg = config(system_name)
    data = dataset(cfg)
    system = data.system
    task = TASKS[system_name]
    sindy, _ = fit_sindyc(data.train, cfg)
    models = {
        "true": RK4Discretization(system.true_model(), DT_CONTROL, N_SUB),
        "sindy": RK4Discretization(sindy, DT_CONTROL, N_SUB),
        "dmdc": fit_dmdc_model(data.train),
    }
    x_ref = target(system)
    models["dmdc_local"] = fit_dmdc_model(local_data(system, x_ref, DT_CONTROL))
    true_lqr = LQRController(models["true"], x_ref, task["Q"], task["R"])
    true_lin, u_ref_true = (true_lqr.A, true_lqr.B), true_lqr.u_ref

    rng = np.random.default_rng(1)
    starts = {
        "small": x_ref + task["small"]["perturbation"] * rng.standard_normal(x_ref.shape),
        "large": saturated_state(system, x_ref),
    }
    result = {
        "system": system_name,
        "x_ref": x_ref,
        "starts": starts,
        "dt_control": DT_CONTROL,
        "horizon": task["horizon"],
        "Q": task["Q"],
        "R": task["R"],
        "open_loop_eigs_true": np.linalg.eigvals(true_lin[0]),
        "tasks": {},
    }
    trajs = {}
    for task_name in ("small", "large"):
        spec = task[task_name]
        rows = {}
        for kind in ("lqr", "mpc"):
            for name in MODELS:
                label = f"{kind}_{name}"
                rows[label], trajs[(task_name, label)] = run_case(
                    system,
                    models,
                    kind,
                    name,
                    starts[task_name],
                    x_ref,
                    task,
                    spec["u_max"],
                    spec["t_end"],
                    true_lin,
                    u_ref_true,
                )
                print(f"{system_name} {task_name} {label}: {_fmt(rows[label])}", flush=True)
        rows["none"], trajs[(task_name, "none")] = run_case(
            system,
            models,
            "lqr",
            "none",
            starts[task_name],
            x_ref,
            task,
            spec["u_max"],
            spec["t_end"],
            true_lin,
            u_ref_true,
        )
        result["tasks"][task_name] = {"u_max": spec["u_max"], "t_end": spec["t_end"], "runs": rows}

    if sweep:
        rows = []
        for u_max in task["sweep"]:
            for kind in ("lqr", "mpc"):
                for name in MODELS:
                    r, _ = run_case(
                        system,
                        models,
                        kind,
                        name,
                        starts["large"],
                        x_ref,
                        task,
                        u_max,
                        task["large"]["t_end"],
                        true_lin,
                        u_ref_true,
                    )
                    rows.append({"u_max": u_max, "controller": f"{kind}_{name}", **r})
                    print(f"{system_name} sweep u_max={u_max} {kind}_{name}: {_fmt(r)}", flush=True)
        result["sweep"] = rows
    else:
        # Keep the sweep of an earlier run, so the tasks can be redone on their own.
        previous = RESULTS / f"control_{system_name}.json"
        if previous.exists():
            old = json.loads(previous.read_text())
            if "sweep" in old:
                result["sweep"] = old["sweep"]

    save_json(result, f"control_{system_name}.json")
    np.savez_compressed(
        RESULTS / f"control_{system_name}_trajectories.npz",
        **{
            f"{task_name}__{label}__{field}": getattr(tr, field)
            for (task_name, label), tr in trajs.items()
            if tr is not None
            for field in ("t", "states", "u")
        },
    )
    plot_results(system_name, result, trajs)
    return result


def plot_results(system_name, result, trajs):
    plot_tasks(system_name, result, trajs, np.asarray(result["x_ref"]))
    if system_name == "duffing":
        plot_phase(result, trajs)


def load_trajectories(system_name):
    """The task trajectories saved by `run`, keyed (task, controller)."""
    data = np.load(RESULTS / f"control_{system_name}_trajectories.npz")
    trajs = {}
    for key in data.files:
        task_name, label, field = key.split("__")
        trajs.setdefault((task_name, label), SimpleNamespace())
        setattr(trajs[(task_name, label)], field, data[key])
    return trajs


def _fmt(r):
    if r.get("design_failed"):
        return "design failed"
    s = f"settled={r['settled']} t_s={r['settle_time']} err={r['final_error']:.1e}"
    s += f" J={r['cost']:.3g}"
    if "rho_true" in r:
        s += f" rho_true={r['rho_true']:.3f}"
    if "mpc_mean_solve_s" in r:
        s += f" solve={1e3 * r['mpc_mean_solve_s']:.0f}ms"
    return s


# -------------------------------------------------------------------- figures


def plot_tasks(system_name, result, trajs, x_ref):
    plt = plot_style()
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), sharex="row")
    for row, task_name in enumerate(("small", "large")):
        spec = result["tasks"][task_name]
        none = trajs[(task_name, "none")]
        for col, kind in enumerate(("lqr", "mpc")):
            ax_e, ax_u = axes[row, col], axes[row, col + 2]
            ax_e.semilogy(
                none.t,
                np.linalg.norm(none.states - x_ref, axis=1),
                color=COLORS["none"],
                label=LABELS["none"],
            )
            for name in MODELS:
                tr = trajs.get((task_name, f"{kind}_{name}"))
                if tr is None:
                    continue
                ax_e.semilogy(
                    tr.t,
                    np.linalg.norm(tr.states - x_ref, axis=1),
                    color=COLORS[name],
                    label=LABELS[name],
                )
                ax_u.step(tr.t, tr.u[:, 0], where="post", color=COLORS[name], label=LABELS[name])
            ax_e.axhline(SETTLE_TOL, color=INK2, lw=1, ls=(0, (6, 4)))
            ax_e.set(title=f"{task_name}: {kind.upper()}, |x - x_ref|", ylim=(1e-6, 10))
            ax_u.axhline(spec["u_max"], color=INK2, lw=1, ls=(0, (6, 4)))
            ax_u.axhline(-spec["u_max"], color=INK2, lw=1, ls=(0, (6, 4)))
            ax_u.set(title=f"{task_name}: {kind.upper()}, input u (bound {spec['u_max']:g})")
        for ax in axes[row]:
            ax.set_xlabel("t")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=5)
    fig.suptitle(
        f"{system_name}: closed loop on the true plant (dashed: settling tolerance, input bounds)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(RESULTS / f"control_{system_name}.png")
    plt.close(fig)


def plot_phase(result, trajs):
    plt = plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    u_max = result["tasks"]["large"]["u_max"]
    for ax, kind in zip(axes, ("lqr", "mpc")):
        for name in MODELS:
            tr = trajs.get(("large", f"{kind}_{name}"))
            if tr is not None:
                ax.plot(
                    tr.states[:, 0], tr.states[:, 1], color=COLORS[name], lw=1.2, label=LABELS[name]
                )
        ax.plot(*result["starts"]["large"], "o", color=INK2, ms=7, mec="white", mew=1.5)
        ax.annotate(
            "start (well bottom)",
            result["starts"]["large"],
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=8,
            color=INK2,
        )
        ax.plot(0, 0, "o", color="#191919", ms=7, mec="white", mew=1.5)
        ax.annotate(
            "target (saddle)",
            (0, 0),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            color=INK2,
        )
        ax.set(xlabel="x", title=f"{kind.upper()}, |u| <= {u_max:g}")
    axes[0].set_ylabel("v")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper right", ncol=4)
    fig.suptitle("Duffing, large task: phase portrait", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "control_duffing_phase.png")
    plt.close(fig)


def plot_sweeps(results):
    """Settling time vs bound; points dodged sideways per model so ties stay visible."""
    plt = plot_style()
    from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

    markers = {"true": "o", "sindy": "s", "dmdc": "^", "dmdc_local": "D"}
    fig, axes = plt.subplots(len(results), 2, figsize=(10, 3.3 * len(results) + 0.4), squeeze=False)
    for row, res in enumerate(results):
        t_end = res["tasks"]["large"]["t_end"]
        fail_y = t_end * 1.12
        bounds = sorted({r["u_max"] for r in res["sweep"]})
        for col, kind in enumerate(("lqr", "mpc")):
            ax = axes[row, col]
            for i, name in enumerate(MODELS):
                pts = [r for r in res["sweep"] if r["controller"] == f"{kind}_{name}"]
                u = np.array([p["u_max"] for p in pts]) * 1.035 ** (i - 1.5)
                ts = np.array(
                    [p["settle_time"] if p.get("settled") else np.nan for p in pts], dtype=float
                )
                style = dict(color=COLORS[name], marker=markers[name], ms=5, mec="white", mew=1)
                ax.plot(u, ts, "-", label=LABELS[name], **style)
                failed = np.isnan(ts)
                ax.plot(u[failed], np.full(failed.sum(), fail_y), ls="none", **style)
            ax.axhline(t_end, color=INK2, lw=1, ls=(0, (6, 4)))
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(bounds))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{b:g}" for b in bounds])
            ticks = [t for t in MaxNLocator(5).tick_values(0, t_end) if 0 <= t < t_end * 0.95]
            ax.set_yticks(ticks + [fail_y], [f"{t:g}" for t in ticks] + ["not settled"])
            ax.set(
                xlabel="actuator bound u_max",
                ylabel="settling time",
                title=f"{res['system']}, large task: {kind.upper()} (dashed: t_end)",
                ylim=(0, t_end * 1.2),
            )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(RESULTS / "control_bound_sweep.png")
    plt.close(fig)


def horizon_study(system_name: str, horizons=(20, 40, 60), bounds=(0.2, 0.25, 0.3)) -> dict:
    """
    Diagnostic: MPC on the true model, large task, over horizon x actuator bound.
    Separates a too-short horizon from a local minimum of the non-convex MPC problem.
    """
    cfg = config(system_name)
    system = dataset(cfg).system
    task = TASKS[system_name]
    x_ref = target(system)
    model = RK4Discretization(system.true_model(), DT_CONTROL, N_SUB)
    lin = LQRController(model, x_ref, task["Q"], task["R"])
    x0 = saturated_state(system, x_ref)
    rows = []
    for N in horizons:
        for u_max in bounds:
            r, _ = run_case(
                system,
                {"true": model},
                "mpc",
                "true",
                x0,
                x_ref,
                {**task, "horizon": N},
                u_max,
                task["large"]["t_end"],
                (lin.A, lin.B),
                lin.u_ref,
            )
            rows.append({"horizon": N, "u_max": u_max, **r})
            print(f"{system_name} horizon study N={N} u_max={u_max}: {_fmt(r)}", flush=True)
    result = {"system": system_name, "rows": rows}
    save_json(result, f"control_{system_name}_horizon.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--systems", nargs="+", default=["duffing", "triad"])
    parser.add_argument("--no-sweep", action="store_true")
    parser.add_argument(
        "--horizon-study", action="store_true", help="only the Duffing MPC horizon diagnostic"
    )
    parser.add_argument("--replot", action="store_true", help="figures from saved results only")
    args = parser.parse_args()
    if args.replot:
        results = [json.loads((RESULTS / f"control_{s}.json").read_text()) for s in args.systems]
        for res in results:
            plot_results(res["system"], res, load_trajectories(res["system"]))
        plot_sweeps([r for r in results if "sweep" in r])
        return
    if args.horizon_study:
        horizon_study("duffing")
        return
    results = [run(s, sweep=not args.no_sweep) for s in args.systems]
    plot_sweeps([r for r in results if "sweep" in r])


if __name__ == "__main__":
    main()
