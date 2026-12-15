"""
Is the actuated tearing plant low-rank enough for SINDYc in POD coordinates?

An ensemble of open-loop runs (random initial states, random-step current drive),
POD in the MHD energy inner product, and a quick SINDYc fit per rank, scored on
held-out runs. Exploratory: no tuning beyond a three-value threshold sweep, no
constraints.

- Initial states alternate between small random perturbations (psi1 RMS
  log-uniform in [1e-4, 1e-2], reflection-symmetric) and the saturated island,
  scaled by U(0.2, 1) and shifted by Ly/2 with probability 1/2 (the opposite
  phase), plus a 1e-3 random perturbation: data diversity first (the triad lesson).
- Input: random steps, |u| <= U_AMP, held HOLD time units.
- POD of the energy coordinates (-lap)^(1/2) (phi, psi1), no centring (the
  equilibrium is the zero state). Also: subspace angles between the leading modes
  of two disjoint halves of the training set (are the modes reproducible?).
- SINDYc on per-mode-standardized coefficients, time in units of T_SCALE:
  quadratic in (a, u) without constant (STLSQ, thresholds swept), and the linear
  model in the same coordinates (least squares) as baseline.
- Forecast each held-out run from its first projected state with its input.
  Scores: NRMSE of the POD coefficients, of the signed island flux a1 (decoded),
  valid prediction time (error < 20% of the run's RMS), boundedness.

    uv run python experiments/tearing/ensemble.py            # ~15 min on 10 cores
"""

from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pysindy as ps  # noqa: E402
import scipy.fft as sfft  # noqa: E402
from scipy.linalg import subspace_angles  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS, plant, pmap, save_json  # noqa: E402

from romctl.polynomial import PolynomialModel  # noqa: E402
from romctl.systems.base import ODESystem, PiecewiseConstantInput  # noqa: E402
from romctl.systems.inputs import random_steps  # noqa: E402

N_TRAIN, N_TEST = 8, 4
T_END = 3000.0
U_AMP = 0.5
HOLD = 100.0
T_SCALE = 100.0
RANKS = [2, 3, 4, 6, 8, 12]
THRESHOLDS = [0.01, 0.03, 0.1]
VPT_TOL = 0.2


# -- data -----------------------------------------------------------------


def initial_state(s, i: int, rng: np.random.Generator) -> np.ndarray:
    if i % 2 == 0:
        lo, hi = np.log10(1e-4), np.log10(1e-2)
        s.ic_amplitude = 10 ** rng.uniform(lo, hi)
        return s.sample_initial_state(rng)
    sat = np.load(CACHE / "saturated_state.npy")
    x0 = sat * rng.uniform(0.2, 1.0)
    if rng.random() < 0.5:
        x0 = np.roll(x0, s.ny_obs // 2, axis=1)
    s.ic_amplitude = 1e-3
    return x0 + s.sample_initial_state(rng)


def run(i: int) -> str:
    path = CACHE / f"ensemble_{i:02d}.npz"
    if path.exists():
        return str(path)
    rng = np.random.default_rng([2026, i])
    s = plant(t_end=T_END)
    x0 = initial_state(s, i, rng)
    u_fn = random_steps(rng, 0.0, T_END, 1, U_AMP, HOLD)
    tr = s.generate(x0, u_fn=u_fn)
    np.savez_compressed(
        path,
        t=tr.t,
        states=tr.states.astype(np.float32),
        u=tr.u,
        u_times=u_fn.times,
        u_values=u_fn.values,
    )
    return str(path)


def load(i: int) -> dict:
    d = np.load(CACHE / f"ensemble_{i:02d}.npz")
    return {k: d[k] for k in d.files}


# -- POD ------------------------------------------------------------------


def energy_coords(s, states):
    return s.energy_coordinates(states.astype(float)).reshape(len(states), -1)


def from_energy_coords(s, q):
    """Inverse of `energy_coordinates` (k = 0 dropped): back to (phi, psi1)."""
    f = q.reshape(-1, *s.state_shape)
    KX, KY = s._obs_wavenumbers()
    k = np.sqrt(KX**2 + KY**2)
    inv = np.where(k > 0, 1.0 / np.where(k > 0, k, 1.0), 0.0)
    hat = sfft.rfft2(f, axes=(-2, -1))
    return sfft.irfft2(hat * inv, s=f.shape[-2:], axes=(-2, -1))


def pod(Q: np.ndarray):
    _, sv, Vt = np.linalg.svd(Q, full_matrices=False)
    return sv, Vt


# -- SINDYc ---------------------------------------------------------------


class ModelPlant(ODESystem):
    def __init__(self, model: PolynomialModel):
        self.model, self.n_control = model, model.n_u
        self.method, self.rtol, self.atol = "LSODA", 1e-7, 1e-9

    def rhs(self, t, x, u):
        return self.model.rhs(x, u)

    def generate(self, x0=None):
        raise NotImplementedError


def forecast(model, z0, tau, u_fn):
    try:
        with np.errstate(all="ignore"):
            z = ModelPlant(model).integrate(z0, tau, u_fn)
        bad = ~np.all(np.isfinite(z), axis=1) | (np.abs(z).max(axis=1) > 1e3)
        if bad.any():
            z[np.argmax(bad) :] = np.nan
        return z
    except (RuntimeError, ValueError):
        z = np.full((len(tau), len(z0)), np.nan)
        z[0] = z0
        return z


def fit(Z, tau, U, degree, threshold):
    opt = (
        ps.STLSQ(threshold=threshold, alpha=1e-3)
        if threshold > 0
        else ps.STLSQ(threshold=0.0, alpha=0.0)
    )
    model = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=degree, include_bias=False),
        optimizer=opt,
        differentiation_method=ps.FiniteDifference(order=2),
    )
    model.fit(Z, t=tau, u=U)
    return PolynomialModel.from_sindy(model)


def score(s, model, Vr, sig, test, r):
    """Forecast every test run; NRMSE of coefficients and of a1, VPT, boundedness."""
    out = []
    for d in test:
        tau = d["t"] / T_SCALE
        u_fn = PiecewiseConstantInput(d["u_times"] / T_SCALE, d["u_values"])
        a_true = d["A"][:, :r]
        z = forecast(model, a_true[0] / sig, tau, u_fn)
        a_pred = z * sig
        err = np.linalg.norm(a_pred - a_true, axis=1)
        rms = np.sqrt(np.mean(np.sum(a_true**2, axis=1)))
        ok = np.isfinite(err)
        bounded = bool(ok.all())
        e = np.where(ok, err, np.inf)
        vpt = float(
            d["t"][np.argmax(e > VPT_TOL * rms)] if (e > VPT_TOL * rms).any() else d["t"][-1]
        )
        a1_pred = np.full(len(tau), np.nan)
        if ok.any():
            fields = from_energy_coords(s, a_pred[ok] @ Vr)
            a1_pred[ok] = s.mode_amplitude(fields)
        a1_true = d["a1"]
        out.append(
            dict(
                nrmse=float(np.sqrt(np.mean(err**2)) / rms) if bounded else None,
                nrmse_a1=float(np.sqrt(np.nanmean((a1_pred - a1_true) ** 2) / np.mean(a1_true**2)))
                if bounded
                else None,
                vpt=vpt,
                bounded=bounded,
                a1_pred=a1_pred,
            )
        )
    return out


def main():
    t0 = time.time()
    pmap(run, range(N_TRAIN + N_TEST))
    print(f"ensemble generated / loaded in {time.time() - t0:.0f} s")
    s = plant(t_end=T_END)
    runs = [load(i) for i in range(N_TRAIN + N_TEST)]
    for d in runs:
        d["Q"] = energy_coords(s, d["states"])
        d["a1"] = s.mode_amplitude(d["states"].astype(float))
    train, test = runs[:N_TRAIN], runs[N_TRAIN:]

    # POD
    Q = np.vstack([d["Q"] for d in train])
    sv, Vt = pod(Q)
    frac = np.cumsum(sv**2) / np.sum(sv**2)
    r_for = {p: int(np.argmax(frac >= p)) + 1 for p in (0.99, 0.999, 0.9999)}
    Qt = np.vstack([d["Q"] for d in test])
    held = {
        r: float(np.sum((Qt - (Qt @ Vt[:r].T) @ Vt[:r]) ** 2) / np.sum(Qt**2)) for r in range(1, 31)
    }
    # reproducibility: two disjoint halves of the training set
    _, VA = pod(np.vstack([d["Q"] for d in train[0::2]]))
    _, VB = pod(np.vstack([d["Q"] for d in train[1::2]]))
    angles = {
        r: float(np.degrees(subspace_angles(VA[:r].T, VB[:r].T)).max()) for r in (2, 4, 6, 8, 12)
    }
    print("POD energy fraction:", {r: round(float(frac[r - 1]), 6) for r in (1, 2, 3, 4, 6, 8, 12)})
    print("ranks for 99 / 99.9 / 99.99 %:", r_for)
    print("held-out unexplained:", {r: f"{held[r]:.2e}" for r in (2, 4, 6, 8, 12, 20)})
    print("largest subspace angle between halves (deg):", angles)

    for d in runs:
        d["A"] = d["Q"] @ Vt[: max(RANKS)].T

    # SINDYc per rank
    results = []
    preds = {}
    for r in RANKS:
        Vr = Vt[:r]
        sig = np.vstack([d["A"][:, :r] for d in train]).std(axis=0)
        Z = [d["A"][:, :r] / sig for d in train]
        tau = [d["t"] / T_SCALE for d in train]
        U = [d["u"] for d in train]
        variants = [("linear", 1, 0.0)] + [(f"quad th={th}", 2, th) for th in THRESHOLDS]
        for name, deg, th in variants:
            tf = time.time()
            model = fit(Z, tau, U, deg, th)
            tf = time.time() - tf
            sc = score(s, model, Vr, sig, test, r)
            preds[(r, name)] = [x.pop("a1_pred") for x in sc]
            row = dict(
                r=r,
                model=name,
                n_terms=int(np.count_nonzero(model.coefficients)),
                fit_s=tf,
                bounded=sum(x["bounded"] for x in sc),
                nrmse=_med([x["nrmse"] for x in sc]),
                nrmse_a1=_med([x["nrmse_a1"] for x in sc]),
                vpt=float(np.median([x["vpt"] for x in sc])),
                per_run=sc,
            )
            results.append(row)
            print(
                f"r={r:2d} {name:13s} terms={row['n_terms']:4d} bounded={row['bounded']}/4 "
                f"nrmse={_fmt(row['nrmse'])} nrmse_a1={_fmt(row['nrmse_a1'])} "
                f"vpt={row['vpt']:.0f}"
            )

    save_json(
        "ensemble",
        dict(
            setup=dict(
                n_train=N_TRAIN,
                n_test=N_TEST,
                t_end=T_END,
                u_amp=U_AMP,
                hold=HOLD,
                t_scale=T_SCALE,
                dt=s.dt,
                grid_obs=[s.ny_obs, s.nx_obs],
            ),
            pod=dict(
                energy_fraction=frac[:40],
                ranks=r_for,
                heldout_unexplained=held,
                half_split_max_angle_deg=angles,
            ),
            sindy=results,
        ),
    )
    figures(s, runs, train, test, sv, frac, held, Vt, results, preds)
    print(f"done in {time.time() - t0:.0f} s")


def _med(v):
    """Median over the bounded runs (None if none stayed bounded)."""
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _fmt(x):
    return "  —  " if x is None else f"{x:.3f}"


def figures(s, runs, train, test, sv, frac, held, Vt, results, preds):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(np.arange(1, 41), 1 - frac[:40], "o-", ms=3, label="training (1 - captured)")
    ax[0].semilogy(list(held), list(held.values()), "s-", ms=3, label="held-out unexplained")
    ax[0].set_xlabel("rank r")
    ax[0].set_title("POD in the energy norm")
    ax[0].legend()
    for d in train:
        ax[1].plot(d["t"], d["a1"], lw=0.8)
    ax[1].set_title("training runs: signed island flux a1")
    ax[1].set_xlabel("t")
    ax2 = ax[2]
    for name in ["linear"] + [f"quad th={th}" for th in THRESHOLDS]:
        rs = [x for x in results if x["model"] == name]
        ax2.plot(
            [x["r"] for x in rs],
            [x["nrmse_a1"] if x["nrmse_a1"] is not None else np.nan for x in rs],
            "o-",
            label=name,
        )
    ax2.set_yscale("log")
    ax2.set_xlabel("rank r")
    ax2.set_title("held-out forecast NRMSE of a1 (median of 4)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "ensemble_pod.png", dpi=100)

    # leading modes, psi1 and phi parts (energy coordinates)
    fig, ax = plt.subplots(2, 6, figsize=(18, 5))
    for j in range(6):
        m = Vt[j].reshape(s.state_shape)
        for c, name in ((1, "psi1"), (0, "phi")):
            a = ax[1 - c, j]
            v = np.abs(m[c]).max()
            a.imshow(m[c], origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
            a.set_title(f"mode {j + 1} {name}", fontsize=8)
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(RESULTS / "ensemble_modes.png", dpi=80)

    # forecasts of a1, best quadratic vs linear at the best rank
    best = min(
        (x for x in results if x["nrmse_a1"] is not None and x["model"] != "linear"),
        key=lambda x: x["nrmse_a1"],
        default=None,
    )
    if best is None:
        return
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for a, d, k in zip(ax.flat, test, range(4)):
        a.plot(d["t"], d["a1"], "k", lw=1.5, label="truth")
        a.plot(
            d["t"],
            preds[(best["r"], best["model"])][k],
            "C1",
            label=f"SINDYc r={best['r']} {best['model']}",
        )
        a.plot(d["t"], preds[(best["r"], "linear")][k], "C0--", label="linear, same r")
        a2 = a.twinx()
        a2.step(d["t"], d["u"][:, 0], "gray", lw=0.5, where="post")
        a2.set_ylim(-4 * U_AMP, 4 * U_AMP)
        a.set_title(f"held-out run {k + 1}", fontsize=9)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "ensemble_forecast.png", dpi=100)


if __name__ == "__main__":
    main()
