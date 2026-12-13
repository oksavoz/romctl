"""
Sanity checks on the 2D Kuramoto-Sivashinsky solver (romctl/systems/kuramoto_sivashinsky.py),
run before any dataset is generated: every result downstream inherits a solver bug.

    uv run python experiments/dynabench/check_solver.py            # all checks, L = 16 and 22
    uv run python experiments/dynabench/check_solver.py --only dynamics --L 16

Checks
------
linear     A single small Fourier mode grows at exactly kappa^2 - kappa^4.
dt         Halving dt_sim shrinks the error ~16x (ETDRK4 is 4th order) over a short horizon.
mean       The spatial mean of the field stays at round-off.
dynamics   Is the system actually chaotic at this L, or does it settle (steady cells,
           travelling waves)? Reports std(u) over time, the late-time rate of change, and the
           persistence MSE vs lag in std-normalized units (2 = fully decorrelated).
lyapunov   Leading Lyapunov exponent from twin trajectories (Benettin renormalization). Sets
           the time unit for the forecast horizon.
lyap1d     Same, restricted to y-independent fields (1D KS), as a check against the literature
           value at L = 22 (Cvitanovic, Davidchack & Siminos 2010).

Writes a JSON summary to experiments/dynabench/results/solver_checks_L<L>.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from romctl.systems import KuramotoSivashinsky2D

HERE = pathlib.Path(__file__).resolve().parent


def make(L: float, **kw) -> KuramotoSivashinsky2D:
    return KuramotoSivashinsky2D(L=L, **kw)


def ic(sys: KuramotoSivashinsky2D, seed: int) -> np.ndarray:
    # Same seeding scheme as experiments/dynabench/generate.py, but a separate stream (9)
    return sys.sample_initial_state(np.random.default_rng([seed, 9, 0]))


def advance(sys, v, n_steps, project=None):
    for _ in range(n_steps):
        v = sys._step(v)
        if project is not None:
            v = project(v)
    return v


# -- checks ------------------------------------------------------------------------------


def check_linear(L: float) -> dict:
    """Single mode exp(i kappa x) with amplitude 1e-8: compare growth with kappa^2 - kappa^4."""
    sys = make(L)
    n = sys.n_grid
    out = []
    for m in (1, 2, 3, 4):
        kappa = 2 * np.pi * m / L
        x = np.arange(n) * L / n
        u0 = 1e-8 * np.cos(kappa * x)[None, :] * np.ones((n, 1))
        v = np.fft.rfft2(u0)
        T = 10.0
        v = advance(sys, v, int(round(T / sys.dt_sim)))
        amp = np.abs(v[0, m]) / np.abs(np.fft.rfft2(u0)[0, m])
        rate = np.log(amp) / T
        exact = kappa**2 - kappa**4
        out.append({"m": m, "kappa": kappa, "rate": rate, "exact": exact, "abs_err": rate - exact})
    return {"modes": out, "max_abs_err": max(abs(o["abs_err"]) for o in out)}


def check_dt(L: float, T: float = 20.0) -> dict:
    """Error vs a dt_sim = 0.003125 reference, from the same smooth initial condition."""
    ref_dt = 0.003125
    dts = [0.1, 0.05, 0.025, 0.0125]
    sys_ref = make(L, dt_sim=ref_dt, dt=0.1)
    u0 = ic(sys_ref, 0) * 10  # amplitude 1, so the nonlinear term matters within T
    v_ref = advance(sys_ref, np.fft.rfft2(u0), int(round(T / ref_dt)))
    u_ref = np.fft.irfft2(v_ref, s=u0.shape)
    errs = []
    for dt in dts:
        s = make(L, dt_sim=dt, dt=0.1 if dt <= 0.1 else dt)
        u = np.fft.irfft2(advance(s, np.fft.rfft2(u0), int(round(T / dt))), s=u0.shape)
        errs.append(float(np.max(np.abs(u - u_ref)) / np.max(np.abs(u_ref))))
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    return {"T": T, "dt_sim": dts, "rel_max_err": errs, "ratios": ratios}


def trajectory(L: float, seed: int, t_end: float, dt: float = 0.5):
    sys = make(L, dt=dt, t_end=t_end)
    return sys.generate(ic(sys, seed))


def check_mean_and_dynamics(L: float, n_traj: int = 4, t_end: float = 400.0) -> tuple[dict, dict]:
    trajs = [trajectory(L, s, t_end) for s in range(n_traj)]
    t = trajs[0].t
    U = np.stack([tr.states[:, 0] for tr in trajs])  # (n, T, ny, nx)

    mean = {"max_abs_spatial_mean": float(np.max(np.abs(U.mean(axis=(2, 3)))))}

    std_t = U.std(axis=(2, 3))  # (n, T)
    # Coarse time series of std(u), averaged over trajectories, every 20 time units
    every = int(round(20 / 0.5))
    std_series = {f"{t[i]:g}": float(std_t[:, i].mean()) for i in range(0, len(t), every)}

    # Rate of change late in the run, relative to the field size: ~0 means a steady state
    late = t >= t_end - 50
    du = np.sqrt(np.mean(np.diff(U[:, late], axis=1) ** 2, axis=(2, 3))) / 0.5
    rel_rate = du.mean(axis=1) / std_t[:, late].mean(axis=1)

    # Persistence MSE vs lag over t >= 100, in units of the (global) std
    sel = t >= 100
    Us = U[:, sel] / U[:, sel].std()
    lags = [1, 2, 4, 8, 16, 32]  # in samples of 0.5
    pers = {}
    for lag in lags:
        pers[f"{lag * 0.5:g}"] = float(np.mean((Us[:, lag:] - Us[:, :-lag]) ** 2))

    dyn = {
        "n_traj": n_traj,
        "std_u_vs_t": std_series,
        "late_rel_rate_of_change_per_traj": [float(x) for x in rel_rate],
        "persistence_mse_vs_lag_time": pers,
        "std_u_after_100": float(U[:, sel].std()),
    }
    return mean, dyn


def _lyapunov(L: float, seed: int, t_spin: float, t_meas: float, project=None, u0=None) -> float:
    sys = make(L)
    tau = 1.0  # renormalization interval
    n_tau = int(round(tau / sys.dt_sim))
    if u0 is None:
        u0 = ic(sys, seed)
    v = np.fft.rfft2(u0)
    if project is not None:
        v = project(v)
    v = advance(sys, v, int(round(t_spin / sys.dt_sim)), project)
    rng = np.random.default_rng(seed + 1000)
    d0 = 1e-8
    pert = np.fft.rfft2(rng.standard_normal(u0.shape))
    if project is not None:
        pert = project(pert)
    pert[0, 0] = 0
    pert *= d0 / np.linalg.norm(pert)
    w = v + pert
    logs = []
    for _ in range(int(round(t_meas / tau))):
        v = advance(sys, v, n_tau, project)
        w = advance(sys, w, n_tau, project)
        d = np.linalg.norm(w - v)
        logs.append(np.log(d / d0))
        w = v + (w - v) * (d0 / d)
    logs = np.array(logs)
    return float(logs.mean() / tau), logs


def check_lyapunov(L: float, seeds=(0, 1, 2), t_spin=100.0, t_meas=300.0) -> dict:
    lams = []
    for s in seeds:
        lam, _ = _lyapunov(L, s, t_spin, t_meas)
        lams.append(lam)
    lam = float(np.mean(lams))
    return {
        "per_seed": lams,
        "mean": lam,
        "lyapunov_time": 1 / lam if lam > 0 else None,
        "t_meas": t_meas,
    }


def check_lyapunov_1d(L: float = 22.0, t_spin=200.0, t_meas=2000.0) -> dict:
    """y-independent fields only: zero every k_y != 0 mode after each step."""

    def project(v):
        v = v.copy()
        v[1:, :] = 0
        return v

    sys = make(L)
    n = sys.n_grid
    x = np.arange(n) * L / n
    rng = np.random.default_rng(0)
    u1 = sum(
        0.1 * rng.standard_normal() * np.cos(2 * np.pi * m * x / L + rng.uniform(0, 6.3))
        for m in range(1, 5)
    )
    u0 = np.ones((n, 1)) * u1[None, :]
    lam, _ = _lyapunov(L, 0, t_spin, t_meas, project=project, u0=u0)
    return {
        "L": L,
        "lambda_1d": lam,
        "t_meas": t_meas,
        "note": "compare with Cvitanovic, Davidchack & Siminos (2010) for L = 22",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, nargs="+", default=[16.0, 22.0])
    p.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=["linear", "dt", "mean", "dynamics", "lyapunov", "lyap1d"],
    )
    args = p.parse_args()
    which = set(args.only or ["linear", "dt", "mean", "dynamics", "lyapunov", "lyap1d"])

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    for L in args.L:
        res = {"L": L}
        t0 = time.time()
        if "linear" in which:
            res["linear"] = check_linear(L)
            err = res["linear"]["max_abs_err"]
            print(f"[L={L:g}] linear growth: max |rate - exact| = {err:.2e}")
        if "dt" in which:
            res["dt"] = check_dt(L)
            print(
                f"[L={L:g}] dt convergence: errors {np.array(res['dt']['rel_max_err'])}, "
                f"ratios {np.round(res['dt']['ratios'], 1)} (expect ~16)"
            )
        if which & {"mean", "dynamics"}:
            mean, dyn = check_mean_and_dynamics(L)
            res["mean"], res["dynamics"] = mean, dyn
            print(f"[L={L:g}] max |spatial mean| = {mean['max_abs_spatial_mean']:.2e}")
            print(f"[L={L:g}] std(u) vs t: {dyn['std_u_vs_t']}")
            print(
                f"[L={L:g}] late relative rate of change: "
                f"{np.round(dyn['late_rel_rate_of_change_per_traj'], 3)}"
            )
            print(f"[L={L:g}] persistence MSE vs lag: {dyn['persistence_mse_vs_lag_time']}")
        if "lyapunov" in which:
            res["lyapunov"] = check_lyapunov(L)
            ly = res["lyapunov"]
            print(
                f"[L={L:g}] lambda_1 = {ly['mean']:.4f} per seed {np.round(ly['per_seed'], 4)}"
                f" -> Lyapunov time {ly['lyapunov_time']}"
            )
        if "lyap1d" in which and L == 22.0:
            res["lyap1d"] = check_lyapunov_1d(22.0)
            print(f"[L=22, 1D] lambda_1 = {res['lyap1d']['lambda_1d']:.4f}")
        res["seconds"] = time.time() - t0
        path = out_dir / f"solver_checks_L{L:g}.json"
        if path.exists():  # merge, so partial (--only) runs accumulate
            res = {**json.loads(path.read_text()), **res}
        path.write_text(json.dumps(res, indent=1))
        print(f"[L={L:g}] wrote {path} ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
