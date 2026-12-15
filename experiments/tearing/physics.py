"""
Does the plant behave like tearing? Linear growth rate against resistivity and
wavenumber (vs the constant-psi FKR rate), and the nonlinear evolution from a small
seed: exponential growth, algebraic (Rutherford) island growth, saturation; plus a
resolution check of the nonlinear phase. Writes results/physics.json and figures;
caches the saturated reference state for actuator.py.

    uv run python experiments/tearing/physics.py        # ~1 h on 10 cores, mostly the
                                                        # double-resolution checks
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (  # noqa: E402
    CACHE,
    K_REF,
    RESULTS,
    island_series,
    m1_seed,
    plant,
    pmap,
    save_json,
)

from romctl.systems.reduced_mhd import fkr_growth_rate, tearing_delta_prime  # noqa: E402

ETAS = [1e-2, 3e-3, 1e-3, 3e-4]
KS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.1]


def nx_for(eta: float) -> int:
    """Resolve the resistive layer, delta ~ eta^(2/5): about 4 points across it."""
    return {1e-2: 64, 3e-3: 64, 1e-3: 128, 3e-4: 256}[eta]


def linear_rate(job) -> dict:
    """
    Growth rate of an m = 1 seed of amplitude 1e-8, fitted while the mode amplitude
    stays below 1e-5 (linear): over the last 30% of those samples, and over the 20%
    before them as a convergence check. Cached per job.
    """
    k, eta, nu, t_end, dt = job
    path = CACHE / f"linear_{k}_{eta}_{nu}_{t_end}_{dt}.json"
    if path.exists():
        return json.loads(path.read_text())
    nx = nx_for(eta)
    s = plant(
        k, eta=eta, nu=nu, nx=nx, ny=16, nx_obs=nx, ny_obs=16, dt=dt, dt_sim=3.2 / nx, t_end=t_end
    )
    tr = s.generate(m1_seed(s, 1e-8))
    E = s.harmonic_energy(tr.states)[:, 1]
    lin = np.sqrt(E / E[0]) * 1e-8 < 1e-5
    n = int(np.argmin(lin)) if not lin.all() else len(E)
    t, E = tr.t[:n], E[:n]
    i0 = int(0.7 * n)
    rate = 0.5 * np.polyfit(t[i0:], np.log(E[i0:]), 1)[0]
    rate_prev = 0.5 * np.polyfit(t[i0 - n // 5 : i0], np.log(E[i0 - n // 5 : i0]), 1)[0]
    out = dict(
        k=k,
        eta=eta,
        nu=nu,
        nx=nx,
        gamma=rate,
        gamma_prev=rate_prev,
        t_fit_end=float(t[-1]),
        fkr=fkr_growth_rate(k, eta) if k < 1 else None,
    )
    path.write_text(json.dumps(out))
    return out


def nonlinear(job) -> dict:
    """From an m = 1 seed 1e-4 to t_end; island series every sample, states every 10th."""
    k, scale, t_end = job
    path = CACHE / f"nonlinear_k{k}_x{scale}.npz"
    if path.exists():
        d = np.load(path)
        return dict(k=k, scale=scale, **{f: d[f] for f in d.files if f != "states"})
    s = plant(k, nx=128 * scale, ny=64 * scale, dt_sim=0.05 / scale, t_end=t_end)
    tr = s.generate(m1_seed(s, 1e-4))
    ser = island_series(s, tr.states)
    np.savez_compressed(CACHE / f"nonlinear_k{k}_x{scale}.npz", t=tr.t, states=tr.states, **ser)
    return dict(k=k, scale=scale, t=tr.t, **ser)


def main():
    lin_jobs = []
    for k in (0.8, 0.9):
        for pm in (1.0, 0.01):
            for eta in ETAS:
                g = fkr_growth_rate(k, eta) * (0.4 if pm == 1 else 0.8)
                lin_jobs.append((k, eta, pm * eta, float(np.ceil(12 / g / 10) * 10), 10.0))
    for k in KS:
        if k not in (0.8, 0.9):
            lin_jobs.append((k, 3e-3, 3e-3, 4000.0, 2.0 if k < 0.9 else 10.0))
    nl_jobs = [(0.9, 1, 6000.0), (0.9, 2, 6000.0), (0.8, 1, 3000.0), (0.8, 2, 3000.0)]

    # the long jobs first, so they overlap with everything else
    out = pmap(lambda_job, [("nl", j) for j in nl_jobs] + [("lin", j) for j in lin_jobs])
    nl = out[: len(nl_jobs)]
    lin = out[len(nl_jobs) :]

    # saturated reference state for actuator.py
    d = np.load(CACHE / f"nonlinear_k{K_REF}_x1.npz")
    np.save(CACHE / "saturated_state.npy", d["states"][-1])

    summary = summarize(lin, nl)
    save_json("physics", dict(linear=lin, nonlinear=summary))
    figures(lin, nl)
    print_tables(lin, summary)


def lambda_job(job):
    kind, args = job
    return nonlinear(args) if kind == "nl" else linear_rate(args)


def summarize(lin, nl) -> list[dict]:
    out = []
    for r in nl:
        t, W, a1 = r["t"], r["width"], r["a1"]
        # algebraic phase: max dW/dt after the linear phase (W > 0.3)
        dW = np.gradient(W, t)
        late = W > 0.3
        out.append(
            dict(
                k=r["k"],
                scale=r["scale"],
                t_end=float(t[-1]),
                W_end=float(W[-1]) if np.isfinite(W[-1]) else None,
                dpsi_end=float(r["dpsi"][-1]),
                dWdt_max=float(np.nanmax(dW[late])) if late.any() else None,
                rutherford_1_22_eta_dprime=1.22 * 3e-3 * tearing_delta_prime(r["k"]),
                W_sat_small_dprime=2.44 * tearing_delta_prime(r["k"]),
                a1_end=float(a1[-1]),
                dWdt_end=float(dW[-1]),
            )
        )
    return out


def print_tables(lin, summary):
    print("\nlinear growth rate (fitted over the last 30% of the run; previous 20% in brackets)")
    print("| k | eta | Pm | grid x | gamma | (prev) | FKR | gamma / FKR |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(lin, key=lambda r: (r["k"], r["nu"] / r["eta"], -r["eta"])):
        f = r["fkr"]
        ratio = f"{f:.4g} | {r['gamma'] / f:.2f}" if f else "— | —"
        print(
            f"| {r['k']} | {r['eta']:g} | {r['nu'] / r['eta']:g} | {r['nx']} | {r['gamma']:.4g} "
            f"| ({r['gamma_prev']:.4g}) | {ratio} |"
        )
    print("\nnonlinear")
    for r in summary:
        print(r)


def figures(lin, nl):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, c in ((0.8, "C0"), (0.9, "C1")):
        for pm, mk in ((1.0, "o"), (0.01, "s")):
            rs = sorted(
                [r for r in lin if r["k"] == k and np.isclose(r["nu"] / r["eta"], pm)],
                key=lambda r: r["eta"],
            )
            if rs:
                ax[0].loglog(
                    [r["eta"] for r in rs],
                    [r["gamma"] for r in rs],
                    mk,
                    color=c,
                    mfc="none" if pm == 1 else c,
                    label=f"k={k}, Pm={pm:g}",
                )
        e = np.array(ETAS)
        ax[0].loglog(e, [fkr_growth_rate(k, x) for x in e], "-", color=c, lw=1, label=f"FKR k={k}")
    ax[0].set_xlabel("eta")
    ax[0].set_ylabel("gamma")
    ax[0].legend(fontsize=7)
    ax[0].set_title("linear growth rate vs resistivity")
    rs = sorted([r for r in lin if r["eta"] == 3e-3 and r["nu"] == 3e-3], key=lambda r: r["k"])
    ax[1].plot([r["k"] for r in rs], [r["gamma"] for r in rs], "o-", label="Pm=1")
    kk = np.linspace(0.2, 0.99, 80)
    ax[1].plot(kk, [fkr_growth_rate(k, 3e-3) for k in kk], "k-", lw=1, label="FKR (Pm=0)")
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_xlabel("k (along the sheet)")
    ax[1].set_title("eta = 3e-3")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "physics_linear.png", dpi=110)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for r in nl:
        ls = "-" if r["scale"] == 1 else "--"
        c = "C1" if r["k"] == 0.9 else "C0"
        lab = f"k={r['k']}, {'64x128' if r['scale'] == 1 else '128x256'}"
        ax[0].semilogy(r["t"], r["dpsi"], ls, color=c, label=lab)
        ax[1].plot(r["t"], r["width"], ls, color=c, label=lab)
        ax[2].plot(r["width"], np.gradient(r["width"], r["t"]), ls, color=c, label=lab)
    for k, c in ((0.8, "C0"), (0.9, "C1")):
        ax[2].axhline(1.22 * 3e-3 * tearing_delta_prime(k), color=c, lw=0.7, ls=":")
        ax[1].axhline(2.44 * tearing_delta_prime(k), color=c, lw=0.7, ls=":")
    ax[0].set_title("reconnected flux")
    ax[1].set_title("island width (dotted: 2.44 Delta')")
    ax[1].set_ylim(0, np.pi)
    ax[2].set_title("dW/dt vs W (dotted: 1.22 eta Delta')")
    ax[2].set_xlim(0, np.pi)
    ax[2].set_ylim(-0.001, 0.02)
    for a in ax:
        a.legend(fontsize=7)
    ax[0].set_xlabel("t")
    ax[1].set_xlabel("t")
    ax[2].set_xlabel("W")
    fig.tight_layout()
    fig.savefig(RESULTS / "physics_nonlinear.png", dpi=110)

    # flux contours at stages, reference resolution
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    for row, k in zip(ax, (0.9, 0.8)):
        d = np.load(CACHE / f"nonlinear_k{k}_x1.npz")
        s = plant(k)
        x, y = s.grid()
        W = d["width"]
        idx = [int(np.argmax(W > w)) for w in (0.1, 0.5, 1.2)] + [len(d["t"]) - 1]
        for a, i in zip(row, idx):
            # x shifted by pi/2 so both sheets (x = 0 and pi) are inside the frame
            psi = np.roll(d["states"][i, 1] + np.cos(x)[None], len(x) // 4, axis=1)
            a.contour(x - np.pi / 2, y, psi, 24, linewidths=0.7)
            a.set_title(f"k={k}, t={d['t'][i]:.0f}, W={W[i]:.2f}", fontsize=9)
            a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(RESULTS / "physics_snapshots.png", dpi=90)


if __name__ == "__main__":
    main()
