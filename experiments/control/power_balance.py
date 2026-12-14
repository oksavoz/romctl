"""
EXPLORATORY. Power-balance constrained SINDYc on the forced, dissipative, actuated
triad (MHD Plan, item B).

With forcing, dissipation and an input, energy is not conserved; the physical
statement is the power balance

    dE/dt = a . a' = [a . (c + input terms)] + a^T L_s a + a . Q(a, a),
                      injected                 <= 0        = 0

so the fit is constrained to (i) an energy-preserving quadratic part in the state,
a . Q(a, a) = 0 for all a (linear equalities on the coefficients, one per cubic
monomial), and (ii) a dissipative linear part, L_s = (L + L^T) / 2 negative
semidefinite (a semidefinite constraint). The constant term and every term with an
input (u, a u, u^2) are left free: they are injection. Solved as sequentially
thresholded least squares (STLSQ) with the constraints in every solve (cvxpy,
Clarabel). Zeroing a coefficient keeps the problem feasible, since the constraints
are homogeneous.

Checks, all against the true triad:

1. The true coefficients satisfy the constraints (exactly; L_s = L here).
2. On clean data the constrained fit recovers them.
3. Noisy, smaller data sets: constrained vs the same STLSQ without constraints (and
   pysindy's STLSQ via romctl.sindy.fit_model, for reference): coefficient error,
   constraint violation of the result, held-out forecast error, and whether long
   rollouts stay bounded.
4. Injected power: the identified a . (c + input terms) against the true
   a . (c + B u) along held-out trajectories.

    uv run python experiments/control/power_balance.py

Writes results/power_balance.json.
"""

from __future__ import annotations

from dataclasses import replace

import cvxpy as cp
import numpy as np
import pysindy as ps
from common import DT_CONTROL, config, dataset, fit_sindyc, forecast, relative_error, save_json

from romctl.polynomial import PolynomialModel, monomial_powers
from romctl.systems.inputs import random_steps

THRESHOLD = 0.05  # same as the pysindy STLSQ threshold in conf/config.yaml
CASES = [  # (training trajectories, noise as a fraction of each state's std)
    (8, 0.0),
    (8, 0.01),
    (8, 0.03),
    (2, 0.0),
    (2, 0.01),
    (2, 0.03),
]
N_SEEDS = 3  # noise realizations per noisy case


def energy_rows(powers: np.ndarray, n_x: int) -> np.ndarray:
    """
    Rows C with C vec(Xi) = 0 (Xi row-major, shape (n_x, n_features)) iff the
    state-only quadratic part f_2 satisfies x . f_2(x) = 0 for every x: the
    coefficient of each cubic monomial of x . f_2(x) must vanish.
    """
    n_f = len(powers)
    groups: dict[tuple, list[int]] = {}
    for f, p in enumerate(powers):
        if p[n_x:].any() or p[:n_x].sum() != 2:
            continue
        for i in range(n_x):
            m = p[:n_x].copy()
            m[i] += 1
            groups.setdefault(tuple(m), []).append(i * n_f + f)
    C = np.zeros((len(groups), n_x * n_f))
    for r, idx in enumerate(groups.values()):
        C[r, idx] = 1.0
    return C


def linear_columns(powers: np.ndarray, n_x: int) -> list[int]:
    eye = np.eye(powers.shape[1], dtype=int)
    return [int(np.nonzero((powers == eye[j]).all(axis=1))[0][0]) for j in range(n_x)]


def stlsq(Theta, Xdot, powers, n_x, constrained, threshold=THRESHOLD, max_iter=20):
    """STLSQ with (optionally) the power-balance constraints in every least-squares solve."""
    n_f = Theta.shape[1]
    scale = np.linalg.norm(Theta, axis=0)
    scale[scale == 0] = 1.0
    A = Theta / scale  # unit columns: better conditioned, same minimizer
    C = energy_rows(powers, n_x)
    lin = linear_columns(powers, n_x)

    def solve(support):
        W = cp.Variable((n_f, n_x))
        XiT = cp.multiply(W, (1 / scale)[:, None])
        cons = []
        if (~support).any():
            cons.append(W[~support.T] == 0)
        if constrained:
            cons.append(C @ cp.vec(XiT.T, order="C") == 0)
            L = XiT[lin, :].T
            cons.append((L + L.T) / 2 << 0)
        cp.Problem(cp.Minimize(cp.sum_squares(A @ W - Xdot)), cons).solve(solver=cp.CLARABEL)
        Xi = (W.value / scale[:, None]).T
        Xi[~support] = 0.0  # exact zeros (the solver returns ~1e-12)
        return Xi

    support = np.ones((n_x, n_f), dtype=bool)
    Xi = solve(support)
    for _ in range(max_iter):
        new = support & (np.abs(Xi) >= threshold)
        if (new == support).all():
            break
        support = new
        Xi = solve(support)  # every returned Xi solves the constrained problem on its support
    return Xi


def violation(Xi, powers, n_x, n_probe=2000, seed=0):
    """max |a . f_2(a)| over unit vectors a, and max eigenvalue of the symmetric linear part."""
    model = PolynomialModel(Xi, powers, n_x)
    quad = np.array([p[n_x:].sum() == 0 and p[:n_x].sum() == 2 for p in powers])
    q_only = PolynomialModel(np.where(quad, Xi, 0.0), powers, n_x)
    a = np.random.default_rng(seed).standard_normal((n_probe, n_x))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    u0 = np.zeros((n_probe, model.n_u))
    L = Xi[:, linear_columns(powers, n_x)]
    return {
        "energy_violation": float(np.abs(np.sum(a * q_only.rhs(a, u0), axis=1)).max()),
        "max_eig_Ls": float(np.linalg.eigvalsh((L + L.T) / 2).max()),
    }


def injected_power(Xi, powers, n_x, states, u):
    """a . (constant + input terms of the model) along `states` (T, n_x) and `u` (T, n_u)."""
    injection = np.array([p[:n_x].sum() == 0 or p[n_x:].any() for p in powers])
    model = PolynomialModel(np.where(injection, Xi, 0.0), powers, n_x)
    return np.sum(states * model.rhs(states, u), axis=1)


def long_rollouts_bounded(Xi, powers, n_x, system, n=10, t_end=100.0, bound=1e3):
    """Fraction of long random-input rollouts of the model that stay below `bound`."""
    model = PolynomialModel(Xi, powers, n_x)
    rng = np.random.default_rng(7)
    t = np.arange(0.0, t_end + DT_CONTROL / 2, DT_CONTROL)
    ok = 0
    for _ in range(n):
        u = random_steps(rng, 0.0, t_end, model.n_u, 1.0, 0.5)
        x = forecast(model, system.sample_initial_state(rng), t, u)
        ok += bool(np.all(np.isfinite(x)) and np.abs(x).max() < bound)
    return ok / n


def run():
    cfg = config("triad", ["data.n_train=8"])
    data = dataset(cfg)
    system = data.system
    n_x = 6
    powers = monomial_powers(n_x + system.n_control, 2)
    Xi_true = system.true_model().coefficients_on(powers)
    fd = ps.FiniteDifference(order=2)

    C = energy_rows(powers, n_x)
    checks = {
        "true_energy_residual": float(np.abs(C @ Xi_true.ravel()).max()),
        **{f"true_{k}": v for k, v in violation(Xi_true, powers, n_x).items()},
    }
    print("exact checks on the true model:", checks)

    scale = float(np.sqrt(np.mean(np.vstack([tr.states for tr in data.train]) ** 2) * n_x))
    P_true = [system.power_balance(tr.states, tr.u)["injected"] for tr in data.test]

    rows = []
    for n_train, noise in CASES:
        for seed in range(N_SEEDS if noise > 0 else 1):
            train = data.train[:n_train]
            rng = np.random.default_rng(100 + seed)
            sd = noise * np.vstack([tr.states for tr in train]).std(axis=0)
            X = [tr.states + sd * rng.standard_normal(tr.states.shape) for tr in train]
            Theta = np.vstack(
                [PolynomialModel(Xi_true, powers, n_x).features(x, tr.u) for x, tr in zip(X, train)]
            )
            Xdot = np.vstack([fd(x, t=tr.t) for x, tr in zip(X, train)])
            fits = {
                "stlsq": stlsq(Theta, Xdot, powers, n_x, constrained=False),
                "constrained": stlsq(Theta, Xdot, powers, n_x, constrained=True),
            }
            noisy = [replace(tr, states=x) for tr, x in zip(train, X)]
            fits["pysindy"] = fit_sindyc(noisy, cfg)[0].coefficients_on(powers)
            for name, Xi in fits.items():
                errs = []
                for tr in data.test:
                    pred = forecast(PolynomialModel(Xi, powers, n_x), tr.states[0], tr.t, tr.u_fn)
                    e = np.linalg.norm(pred - tr.states, axis=1) / scale
                    errs.append(float(np.sqrt(np.mean(e**2))) if np.all(np.isfinite(e)) else np.inf)
                P_fit = [injected_power(Xi, powers, n_x, tr.states, tr.u) for tr in data.test]
                p_err = np.linalg.norm(
                    np.concatenate(P_fit) - np.concatenate(P_true)
                ) / np.linalg.norm(np.concatenate(P_true))
                row = {
                    "n_train": n_train,
                    "noise": noise,
                    "seed": seed,
                    "method": name,
                    "coef_rel_error": relative_error(Xi, Xi_true),
                    "spurious": int(np.sum((Xi != 0) & (Xi_true == 0))),
                    "missed": int(np.sum((Xi == 0) & (Xi_true != 0))),
                    **violation(Xi, powers, n_x),
                    "median_forecast_nrmse": float(np.median(errs)),
                    "injected_power_rel_error": float(p_err),
                    "bounded_fraction": long_rollouts_bounded(Xi, powers, n_x, system),
                }
                rows.append(row)
                print(
                    f"n={n_train} noise={noise} seed={seed} {name:11s} "
                    f"coef {row['coef_rel_error']:.2e} spur {row['spurious']:3d} "
                    f"E-viol {row['energy_violation']:.1e} maxeig {row['max_eig_Ls']:+.2e} "
                    f"NRMSE {row['median_forecast_nrmse']:.3g} P_in err {p_err:.2e} "
                    f"bounded {row['bounded_fraction']:.1f}",
                    flush=True,
                )
    save_json({"checks": checks, "threshold": THRESHOLD, "rows": rows}, "power_balance.json")


if __name__ == "__main__":
    run()
