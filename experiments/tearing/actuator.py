"""
Is there a control problem here? Open-loop current drive on the tearing plant.

1. Constant drive from the saturated island: does it shrink, how much drive does it
   take, what happens when it overshoots? Also deposit width.
2. Local response along the uncontrolled island growth: at states with increasing
   island width, the input gain (change of the signed m = 1 flux a1 per unit u over
   a short horizon) and the local growth rate of a1. If both are constant, one
   linearization serves everywhere and a linear model (DMDc + LQR) is enough; if
   they change with the island, the model has to be nonlinear.
3. Proportional feedback on a1 (a few gains and bounds): can the island be removed
   and held at all, and with what peak drive? An authority check for the ensemble
   excitation and the later control stage, not a controller design.
4. Fast response to a step in u (sampled at 0.5): Alfvenic transients that set
   the usable sample spacing for identification.

Needs cache/saturated_state.npy and cache/nonlinear_k0.9_x1.npz from physics.py.

    uv run python experiments/tearing/actuator.py      # ~25 min on 10 cores
"""

from __future__ import annotations

import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, K_REF, RESULTS, island_series, plant, pmap, save_json  # noqa: E402

from romctl.control.closed_loop import simulate_closed_loop  # noqa: E402
from romctl.systems.base import PiecewiseConstantInput  # noqa: E402

T_CONST = 3000.0
U_CONST = [-0.2, 0.05, 0.1, 0.2, 0.5, 1.0]
U_WIDTH = 0.5
WIDTHS = [0.15, 0.6]  # besides the reference 0.3, at u = U_WIDTH
PROBE_W = [0.0, 0.1, 0.3, 0.6, 1.0, 1.4, 1.7]  # island widths at which to probe
PROBE_DU, PROBE_T = (0.005, 0.1, 0.5), 50.0  # input steps (gain vs size)
FEEDBACK = [(1.0, 0.3), (3.0, 0.3), (1.0, 1.0), (3.0, 1.0)]  # (gain, bound)
T_FB = 2000.0


def const(u):
    return PiecewiseConstantInput([0.0], [[u]])


def run_const(job):
    u, width = job
    s = plant(deposit_width=width, t_end=T_CONST)
    tr = s.generate(np.load(CACHE / "saturated_state.npy"), u_fn=const(u))
    return dict(u=u, width_dep=width, t=tr.t, **island_series(s, tr.states))


def probe(job):
    """Input gain and local growth rate of a1 at one state of the free run."""
    i, x0 = job
    s = plant(t_end=PROBE_T)
    a = {}
    for du in (0.0, *PROBE_DU):
        tr = s.generate(x0, u_fn=const(du))
        a[du] = s.mode_amplitude(tr.states)
    a1 = a[0.0]
    gain = {du: float((a[du][-1] - a1[-1]) / du) for du in PROBE_DU}
    # local rate of a1 itself (exponential rate over the probe horizon)
    rate = np.log(np.abs(a1[-1]) / np.abs(a1[0])) / PROBE_T
    return dict(index=i, a1=float(a1[0]), gain=gain, rate=float(rate), isl=s.island(x0))


def feedback(job):
    """u = clip(K a1 / a1_sat, +-bound): proportional on the signed m = 1 flux."""
    K, bound, a1_sat = job
    s = plant(t_end=T_FB)

    def ctrl(t, x):
        return np.array([np.clip(K * s.mode_amplitude(x) / a1_sat, -bound, bound)])

    t = np.arange(0.0, T_FB + 1e-9, s.dt)
    tr = simulate_closed_loop(s, np.load(CACHE / "saturated_state.npy"), ctrl, t)
    return dict(K=K, bound=bound, t=tr.t, u=tr.u[:, 0], **island_series(s, tr.states))


def fast_step(_):
    s = plant(dt=0.5, t_end=150.0)
    x0 = np.load(CACHE / "saturated_state.npy")
    u_fn = PiecewiseConstantInput([0.0, 20.0], [[0.0], [0.05]])
    tr = s.generate(x0, u_fn=u_fn)
    E = s.energy(tr.states)
    return dict(t=tr.t, kinetic=E[:, 0], magnetic=E[:, 1], a1=s.mode_amplitude(tr.states))


def dispatch(job):
    """Run one job, cached in cache/actuator/ (a probe is keyed by its state index)."""
    kind, args = job
    key = f"{kind}_{args[0] if kind == 'probe' else args}".replace(" ", "")
    path = CACHE / "actuator" / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = {"const": run_const, "probe": probe, "fb": feedback, "fast": fast_step}[kind](args)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def main():
    free = np.load(CACHE / f"nonlinear_k{K_REF}_x1.npz")
    W = free["width"]
    probe_idx = [0] + [int(np.argmax(W >= w)) for w in PROBE_W[1:]]
    a1_sat = float(free["a1"][-1])

    jobs = [("fb", (K, b, a1_sat)) for K, b in FEEDBACK]
    jobs += [("const", (u, 0.3)) for u in U_CONST] + [("const", (U_WIDTH, w)) for w in WIDTHS]
    jobs += [("probe", (i, free["states"][i])) for i in probe_idx] + [("fast", None)]
    out = pmap(dispatch, jobs)
    fb = out[: len(FEEDBACK)]
    cst = out[len(FEEDBACK) : len(FEEDBACK) + len(U_CONST) + len(WIDTHS)]
    prb = out[len(FEEDBACK) + len(U_CONST) + len(WIDTHS) : -1]
    fast = out[-1]

    summary = dict(
        a1_sat=a1_sat,
        W_sat=float(W[-1]),
        constant=[
            dict(
                u=r["u"],
                deposit_width=r["width_dep"],
                a1_end=float(r["a1"][-1]),
                W_end=float(r["width"][-1]),
                W_min=float(np.nanmin(r["width"])),
                t_W_min=float(r["t"][np.nanargmin(r["width"])]),
                yO_end=float(r["y_O"][-1]),
                a1_min=float(r["a1"].min()),
                t_a1_zero=_first(r["t"], r["a1"] <= 0),
            )
            for r in cst
        ],
        probes=[
            dict(
                t=float(free["t"][p["index"]]),
                W=p["isl"]["width"],
                a1=p["a1"],
                **{f"gain_du{du}": g for du, g in p["gain"].items()},
                rate=p["rate"],
            )
            for p in prb
        ],
        feedback=[
            dict(
                K=r["K"],
                bound=r["bound"],
                u_peak=float(np.abs(r["u"]).max()),
                a1_end=float(r["a1"][-1]),
                W_end=float(r["width"][-1]),
                t_W_below_0p1=_first(r["t"], r["width"] < 0.1),
                u_end=float(r["u"][-1]),
                a1_min=float(r["a1"].min()),
                t_a1_zero=_first(r["t"], r["a1"] <= 0),
            )
            for r in fb
        ],
    )
    save_json("actuator", summary)
    np.savez_compressed(
        CACHE / "actuator_runs.npz",
        **{f"const_{r['u']}_{r['width_dep']}_{k}": r[k] for r in cst for k in ("t", "a1", "width")},
    )
    figures(cst, prb, fb, fast, free, a1_sat)
    for key in ("constant", "probes", "feedback"):
        print(f"\n{key}")
        for r in summary[key]:
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def _first(t, mask):
    return float(t[np.argmax(mask)]) if mask.any() else None


def figures(cst, prb, fb, fast, free, a1_sat):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for r in cst:
        lab = f"u={r['u']}" + ("" if r["width_dep"] == 0.3 else f", sigma={r['width_dep']}")
        ls = "-" if r["width_dep"] == 0.3 else "--"
        ax[0, 0].plot(r["t"], r["a1"] / a1_sat, ls, label=lab)
        ax[0, 1].plot(r["t"], r["width"], ls, label=lab)
    ax[0, 0].axhline(0, color="gray", lw=0.5)
    ax[0, 0].set_title("constant drive from the saturated island: a1 / a1_sat")
    ax[0, 1].set_title("island width (O-point may switch phase)")
    ax[0, 0].legend(fontsize=7)
    for r in fb:
        lab = f"K={r['K']}, |u|<={r['bound']}"
        ax[1, 0].plot(r["t"], r["a1"] / a1_sat, label=lab)
        ax[1, 1].plot(r["t"], r["u"], label=lab)
    ax[1, 0].axhline(0, color="gray", lw=0.5)
    ax[1, 0].set_title("proportional feedback on a1: a1 / a1_sat")
    ax[1, 1].set_title("feedback: u")
    ax[1, 0].legend(fontsize=7)
    Wp = [p["isl"]["width"] for p in prb]
    for du in PROBE_DU:
        ax[0, 2].plot(Wp, [p["gain"][du] for p in prb], "o-", label=f"du = {du}")
    ax[0, 2].set_xlabel("island width W at the probed state")
    ax[0, 2].set_title(f"local input gain: [a1(t+{PROBE_T:g}; du) - a1(t+{PROBE_T:g}; 0)] / du")
    ax[0, 2].legend(fontsize=8)
    ax[1, 2].plot(Wp, [p["rate"] for p in prb], "o-")
    ax[1, 2].axhline(0, color="gray", lw=0.5)
    ax[1, 2].set_xlabel("island width W")
    ax[1, 2].set_title(f"local growth rate of a1 (over {PROBE_T:g})")
    fig.tight_layout()
    fig.savefig(RESULTS / "actuator.png", dpi=100)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(fast["t"], fast["kinetic"], label="kinetic")
    ax[0].set_yscale("log")
    ax[0].axvline(20, color="gray", lw=0.5)
    ax[0].set_title("step u: 0 -> 0.05 at t = 20 (saturated island)")
    ax[0].legend()
    ax[1].plot(fast["t"], fast["a1"])
    ax[1].axvline(20, color="gray", lw=0.5)
    ax[1].set_title("a1")
    fig.tight_layout()
    fig.savefig(RESULTS / "actuator_step.png", dpi=100)


if __name__ == "__main__":
    main()
