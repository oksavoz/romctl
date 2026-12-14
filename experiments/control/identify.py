"""
SINDYc identification of forced Duffing and the forced, dissipative, actuated triad.

For each system: fit SINDYc (romctl.sindy.fit_model) and DMDc on the training
trajectories of its config (random-step inputs), compare the identified
coefficients with the true ones, and forecast held-out trajectories under (a) new
random-step inputs and (b) multisine inputs, a kind not seen in training. Then two
sweeps of the coefficient and forecast error: measurement noise on the training
states, and the amount of training data (one trajectory of increasing length).

    uv run python experiments/control/identify.py [--systems duffing triad]

Writes results/identify_<system>.json and results/identify_<system>.png.
"""

from __future__ import annotations

import argparse

import numpy as np
from common import (
    COLORS,
    DT_CONTROL,
    INK2,
    LABELS,
    MULTISINE,
    RESULTS,
    config,
    dataset,
    fit_dmdc_model,
    fit_sindyc,
    forecast,
    plot_style,
    relative_error,
    save_json,
    support_errors,
)

from romctl.control.discrete import rollout
from romctl.polynomial import feature_names

NOISE_LEVELS = [0.0, 1e-4, 1e-3, 1e-2]
TRAIN_LENGTHS = [1.0, 2.0, 5.0, 10.0, 20.0]  # one trajectory
N_TRAJECTORIES = [1, 2, 4, 8, 16]  # each of length 20
VPT_THRESHOLD = 0.1  # valid prediction time: normalized error below this


def forecast_errors(model, dmdc, test, scale):
    """
    Per test trajectory: normalized RMSE over the window and valid prediction time,
    for SINDYc (continuous, exact input) and DMDc (on the control grid, with the
    input sampled there).
    """
    out = {"sindy": [], "dmdc": []}
    preds = []
    for tr in test:
        pred = forecast(model, tr.states[0], tr.t, tr.u_fn)
        stride = int(round(DT_CONTROL / (tr.t[1] - tr.t[0])))
        xd = rollout(dmdc, tr.states[0], tr.u[::stride][:-1])
        preds.append((pred, xd))
        for name, p, truth, t in (
            ("sindy", pred, tr.states, tr.t),
            ("dmdc", xd, tr.states[::stride], tr.t[::stride]),
        ):
            err = np.linalg.norm(p - truth, axis=1) / scale
            err = np.where(np.isfinite(err), err, np.inf)
            bad = np.nonzero(err > VPT_THRESHOLD)[0]
            out[name].append(
                {
                    "nrmse": float(np.sqrt(np.mean(err**2))),
                    "vpt": float((t[bad[0]] if bad.size else t[-1]) - t[0]),
                    "window": float(t[-1] - t[0]),
                }
            )
    return out, preds


def _data_point(system, n_train, T, true, test, scale):
    """SINDYc from `n_train` training trajectories of length `T`, scored on `test`."""
    c = config(system, [f"data.n_train={n_train}", f"data.train.end={T}"])
    d = dataset(c)
    m, _ = fit_sindyc(d.train, c)
    Xt = true.coefficients_on(m.powers)
    errs = forecast_errors(m, fit_dmdc_model(d.train), test, scale)[0]
    return {
        "n_train": n_train,
        "train_length": T,
        "n_samples": int(sum(tr.n_time for tr in d.train)),
        "coef_rel_error": relative_error(m.coefficients, Xt),
        **support_errors(m.coefficients, Xt),
        "forecast_steps": summarize(errs)["sindy"],
    }


def summarize(per_traj):
    return {
        name: {
            "median_nrmse": float(np.median([r["nrmse"] for r in rows])),
            "max_nrmse": float(np.max([r["nrmse"] for r in rows])),
            "median_vpt": float(np.median([r["vpt"] for r in rows])),
            "window": rows[0]["window"],
        }
        for name, rows in per_traj.items()
    }


def run(system: str) -> dict:
    cfg = config(system)
    data = dataset(cfg)
    true = data.system.true_model()
    model, fit_time = fit_sindyc(data.train, cfg)
    Xi_true = true.coefficients_on(model.powers)
    dmdc = fit_dmdc_model(data.train)
    state_names = data.train[0].state_names
    names = feature_names(model.powers, state_names, [f"u{j}" for j in range(model.n_u)])
    # One scale for all normalized errors: RMS of the training states.
    scale = float(np.sqrt(np.mean(np.vstack([tr.states for tr in data.train]) ** 2) * model.n_x))

    test_ms = dataset(config(system, [MULTISINE])).test
    steps, steps_preds = forecast_errors(model, dmdc, data.test, scale)
    sines, sines_preds = forecast_errors(model, dmdc, test_ms, scale)

    noise = []
    for level in NOISE_LEVELS:
        m, _ = fit_sindyc(data.train, cfg, noise=level)
        Xt = true.coefficients_on(m.powers)
        noise.append(
            {
                "noise": level,
                "coef_rel_error": relative_error(m.coefficients, Xt),
                **support_errors(m.coefficients, Xt),
                "forecast_steps": summarize(forecast_errors(m, dmdc, data.test, scale)[0])["sindy"],
            }
        )

    lengths = [_data_point(system, 1, T, true, data.test, scale) for T in TRAIN_LENGTHS]
    counts = [_data_point(system, n, 20.0, true, data.test, scale) for n in N_TRAJECTORIES]

    result = {
        "system": system,
        "true_equations": str(data.system),
        "n_train": len(data.train),
        "n_samples": int(sum(tr.n_time for tr in data.train)),
        "fit_time_s": fit_time,
        "feature_names": names,
        "coefficients": model.coefficients,
        "coefficients_true": Xi_true,
        "coef_rel_error": relative_error(model.coefficients, Xi_true),
        "coef_max_abs_error": float(np.abs(model.coefficients - Xi_true).max()),
        **support_errors(model.coefficients, Xi_true),
        "dmdc": {"A": dmdc.A, "B": dmdc.B, "c": dmdc.c, "eigs": np.linalg.eigvals(dmdc.A)},
        "scale": scale,
        "forecast_steps": summarize(steps),
        "forecast_multisine": summarize(sines),
        "forecast_per_trajectory": {"steps": steps, "multisine": sines},
        "noise_sweep": noise,
        "length_sweep": lengths,
        "count_sweep": counts,
    }
    save_json(result, f"identify_{system}.json")
    plot(system, result, test_ms[0], sines_preds[0], state_names)
    return result


def plot(system, result, traj, preds, state_names):
    plt = plot_style()
    Xi, Xt = np.asarray(result["coefficients"]), np.asarray(result["coefficients_true"])
    pred, xd = preds
    stride = int(round(DT_CONTROL / (traj.t[1] - traj.t[0])))
    shown = [0, 1] if system == "duffing" else [state_names.index(s) for s in ("B1", "B2")]

    fig, axes = plt.subplots(
        1, 4, figsize=(13, 3.0), gridspec_kw={"width_ratios": [1, 1.4, 1.4, 1.4]}
    )
    ax = axes[0]
    lim = 1.1 * np.abs(Xt).max()
    ax.plot([-lim, lim], [-lim, lim], color="#c2c2c2", lw=1)
    nz = (Xt != 0) | (Xi != 0)
    ax.scatter(
        Xt[nz], Xi[nz], s=22, color=COLORS["sindy"], edgecolor="white", linewidth=1, zorder=3
    )
    ax.set(xlabel="true coefficient", ylabel="SINDYc coefficient", title="Coefficients")
    ax.text(
        0.04,
        0.96,
        f"rel. error {result['coef_rel_error']:.1e}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color=INK2,
    )

    for ax, i in zip(axes[1:3], shown):
        ax.plot(traj.t, pred[:, i], color=COLORS["sindy"], lw=2.2, label=LABELS["sindy"])
        ax.plot(traj.t[::stride], xd[:, i], color=COLORS["dmdc"], label=LABELS["dmdc"])
        # Truth on top, thin, so it stays visible where SINDYc lies on it.
        ax.plot(traj.t, traj.states[:, i], color="#191919", lw=0.9, label="truth", zorder=3)
        ax.set(xlabel="t", title=f"{state_names[i]}, held-out multisine input")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper right", ncol=3)
    ax = axes[3]
    ax.plot(traj.t, traj.u[:, 0], color=INK2, lw=1.2)
    ax.set(xlabel="t", title="input u")
    fig.suptitle(f"{system}: SINDYc identification", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / f"identify_{system}.png")
    plt.close(fig)


SYSTEM_COLORS = {"duffing": "#6a4ce2", "triad": "#008a17"}  # not the model colors


def plot_sweeps(results):
    """Coefficient error against noise, single-trajectory length and trajectory count."""
    plt = plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    panels = [
        ("noise_sweep", "noise", "noise (fraction of state std)", "Measurement noise"),
        ("length_sweep", "train_length", "length of the one training trajectory", "Data length"),
        ("count_sweep", "n_train", "training trajectories (length 20 each)", "Trajectory count"),
    ]
    for ax, (key, xkey, xlabel, title) in zip(axes, panels):
        for res in results:
            rows = res[key]
            x = np.array([r[xkey] for r in rows], dtype=float)
            if key == "noise_sweep":
                x = np.where(x == 0, 1e-5, x)  # clean data drawn at the left edge
            y = np.array([r["coef_rel_error"] for r in rows])
            exact = np.array([r["spurious"] == 0 and r["missed"] == 0 for r in rows])
            c = SYSTEM_COLORS[res["system"]]
            ax.plot(x, y, color=c, label=res["system"])
            ax.plot(x[exact], y[exact], "o", color=c, ms=6, mec="white", mew=1)
            ax.plot(x[~exact], y[~exact], "o", color="white", ms=6, mec=c, mew=1.5)
        ax.set(xscale="log", yscale="log", xlabel=xlabel, title=title)
    axes[0].set_ylabel("coefficient error ||Xi - Xi_true|| / ||Xi_true||")
    axes[0].set_xticks([1e-5, 1e-4, 1e-3, 1e-2], ["0", "1e-4", "1e-3", "1e-2"])
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "SINDYc coefficient error (filled: exact support; open: spurious or missed terms)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "identify_sweeps.png")
    plt.close(fig)


def _forecast_str(f):
    return f"NRMSE {f['median_nrmse']:.3g} VPT {f['median_vpt']:.3g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--systems", nargs="+", default=["duffing", "triad"])
    args = parser.parse_args()
    results = []
    for system in args.systems:
        r = run(system)
        results.append(r)
        print(f"\n== {system} ==\n{r['true_equations']}")
        print(
            f"coef rel error {r['coef_rel_error']:.2e} (max abs {r['coef_max_abs_error']:.2e}); "
            f"spurious {r['spurious']}, missed {r['missed']} of {r['n_true']}"
        )
        for kind in ("forecast_steps", "forecast_multisine"):
            print(kind, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in r[kind].items()})
        for row in r["noise_sweep"]:
            print(
                f"noise {row['noise']:.0e}: coef err {row['coef_rel_error']:.2e} "
                f"spurious {row['spurious']} missed {row['missed']} "
                f"{_forecast_str(row['forecast_steps'])}"
            )
        for row in r["length_sweep"] + r["count_sweep"]:
            print(
                f"n={row['n_train']} T={row['train_length']:g}: "
                f"coef err {row['coef_rel_error']:.2e} "
                f"spurious {row['spurious']} missed {row['missed']} "
                f"{_forecast_str(row['forecast_steps'])}"
            )
    plot_sweeps(results)


if __name__ == "__main__":
    main()
