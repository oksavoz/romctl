"""
POD + SINDy arm of the Dynabench comparison, scored with evaluate.py.

    uv run python experiments/dynabench/run_sindy.py --L 16 --n-train 100 --ranks 8 16 \
        --thresholds 0.01 0.05 0.1

For each POD rank r and STLSQ threshold:
  1. POD basis from the stacked, centred training snapshots (all samples at the cache's dt).
     Computed from the (n_state x n_state) covariance, not an SVD of the snapshot matrix,
     which at n_train = 1000 has ~400k columns.
  2. Latent coordinates scaled to unit variance per mode, so one STLSQ threshold means the
     same thing for every mode.
  3. Quadratic library with bias (contains the exact Galerkin model of the truncated KS).
  4. Continuous time: x_dot by finite differences per trajectory on the fine samples
     (the networks only see frames; SINDy sees the same trajectories sampled finer — state
     it). Discrete time (--discrete): x_{k+1} = f(x_k) at the frame spacing.
  5. Validation: 16-step rollout MSE on validation windows picks the threshold per rank.
  6. Test: rollouts of the selected models, plus the POD projection floor at each rank.

Rollouts stay in latent space: encode the last history frame once, integrate R frames,
decode each (H = 1: SINDy here is Markovian in the POD state). All windows of a batch are
integrated together as one ODE system.

Reuses romctl.sindy.fit_model (library, optimizer, differentiation from a config).
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from omegaconf import OmegaConf
from scipy.integrate import solve_ivp

from romctl.sindy import fit_model

try:
    from . import data as D
    from . import evaluate as E
except ImportError:  # run as a script
    import data as D
    import evaluate as E


class POD:
    """Centred POD basis with per-mode scaling of the latent coordinates."""

    def __init__(self, snapshots: np.ndarray, rank: int):
        # snapshots: (M, ny, nx) -> X: (M, n_state)
        X = snapshots.reshape(snapshots.shape[0], -1).astype(np.float64)
        self.shape = snapshots.shape[1:]
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        C = Xc.T @ Xc  # (n_state, n_state)
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        self.energy = np.clip(evals[order], 0, None)
        self.U = evecs[:, order[:rank]]  # (n_state, r)
        self.rank = rank
        self.scale = np.sqrt(self.energy[:rank] / X.shape[0])  # std of each coordinate

    @property
    def energy_fraction(self) -> float:
        return float(self.energy[: self.rank].sum() / self.energy.sum())

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """(..., ny, nx) -> (..., r), unit-variance coordinates."""
        lead = frames.shape[: -len(self.shape)]
        X = frames.reshape(*lead, -1) - self.mean
        return (X @ self.U) / self.scale

    def decode(self, a: np.ndarray) -> np.ndarray:
        """(..., r) -> (..., ny, nx)."""
        X = (a * self.scale) @ self.U.T + self.mean
        return X.reshape(*a.shape[:-1], *self.shape)


def energy_ranks(snapshots: np.ndarray, fractions) -> tuple[list[int], np.ndarray]:
    pod = POD(snapshots, rank=1)
    cum = np.cumsum(pod.energy) / pod.energy.sum()
    return [int(np.searchsorted(cum, f) + 1) for f in fractions], cum


def sindy_cfg(threshold: float, alpha: float, discrete: bool):
    return OmegaConf.create(
        {
            "use_control": False,
            "library": {"degree": 2, "include_bias": True, "interaction_only": False},
            "optimizer": "stlsq",
            "optimizers": {"stlsq": {"threshold": threshold, "alpha": alpha}},
            "differentiation": {"order": 2, "periodic": False},
            "discrete_time": discrete,
        }
    )


def fit(latent: list[np.ndarray], dt: float, cfg, discrete: bool):
    """Fit continuous-time SINDy (via romctl.sindy) or discrete-time SINDy."""
    if not discrete:
        t = [dt * np.arange(a.shape[0]) for a in latent]
        return fit_model(latent, t=t, cfg=cfg)
    import pysindy as ps

    model = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=2, include_bias=True),
        optimizer=ps.STLSQ(**cfg.optimizers.stlsq),
        discrete_time=True,
    )
    model.fit(latent, t=dt)
    return model


def make_forecast(model, pod: POD, frame_dt: float, discrete: bool, rtol=1e-6, atol=1e-8):
    """Forecast function for evaluate.py: latent-space rollout from the last history frame."""
    stats = {"n_failed": 0, "nfev": 0}

    def forecast(hist: np.ndarray) -> np.ndarray:
        a0 = pod.encode(hist[:, -1].astype(np.float64))  # (B, r)
        B, r = a0.shape
        if discrete:
            a, out = a0, []
            with np.errstate(all="ignore"):
                for _ in range(D.R):
                    a = model.predict(a)
                    a = np.where(np.isfinite(a), a, np.nan)
                    out.append(a)
            A = np.stack(out, axis=1)
        else:

            def rhs(t, y):
                return model.predict(y.reshape(B, r)).reshape(-1)

            t_eval = frame_dt * np.arange(1, D.R + 1)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                sol = solve_ivp(
                    rhs,
                    (0, t_eval[-1]),
                    a0.reshape(-1),
                    t_eval=t_eval,
                    method="RK45",
                    rtol=rtol,
                    atol=atol,
                )
            stats["nfev"] += sol.nfev
            A = np.full((B, D.R, r), np.nan)
            if sol.success:
                A = sol.y.T.reshape(D.R, B, r).transpose(1, 0, 2)
            else:  # a blow-up in one window stalls the batch: retry windows one by one
                stats["n_failed"] += 1
                for i in range(B):
                    s = solve_ivp(
                        lambda t, y: model.predict(y[None])[0],
                        (0, t_eval[-1]),
                        a0[i],
                        t_eval=t_eval,
                        method="RK45",
                        rtol=rtol,
                        atol=atol,
                    )
                    A[i, : s.y.shape[1]] = s.y.T
        return pod.decode(A).astype(np.float32)

    return forecast, stats


def floor_mse(pod: POD, data: D.KSData, window_stride=8) -> np.ndarray:
    windows = D.window_starts(data.test.shape[0], data.test.shape[1], window_stride)
    out = np.empty((len(windows), D.R))
    for b in range(0, len(windows), 512):
        w = D.gather(data.test, windows[b : b + 512])[:, D.H_MAX :]
        rec = pod.decode(pod.encode(w.astype(np.float64)))
        out[b : b + 512] = np.mean((rec - w) ** 2, axis=(2, 3))
    return out


def val_score(forecast, data: D.KSData, n_windows=256) -> tuple[float, float]:
    """Median validation MSE at step R and at step 1 (H = 1 rollouts)."""
    windows = D.window_starts(data.val.shape[0], data.val.shape[1], stride=8)
    windows = windows[np.linspace(0, len(windows) - 1, min(n_windows, len(windows))).astype(int)]
    mse, _ = E.rollout_mse(forecast, data.val, windows, H=1)
    m = np.where(np.isfinite(mse), mse, np.inf)
    return float(np.median(m[:, -1])), float(np.median(m[:, 0]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument(
        "--ranks",
        type=int,
        nargs="*",
        default=None,
        help="POD ranks (default: 90/99/99.9%% energy)",
    )
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1, 0.3])
    p.add_argument("--alpha", type=float, default=0.05, help="STLSQ ridge weight")
    p.add_argument("--discrete", action="store_true", help="discrete-time SINDy at frame_dt")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    data = D.load(args.L, n_train=args.n_train, frame_dt=args.frame_dt, keep_fine=True)
    fine = data.fine["train"]  # (n, T, ny, nx) at the cache dt
    snaps = fine.reshape(-1, *fine.shape[2:])
    ranks, cum = energy_ranks(snaps, [0.9, 0.99, 0.999])
    print(f"POD ranks for 90/99/99.9% energy: {ranks}")
    ranks = args.ranks or ranks

    kind = "sindy-disc" if args.discrete else "sindy-cont"
    tag = f"L{args.L:g}_dt{args.frame_dt:g}_n{data.n_train}" + (f"_{args.tag}" if args.tag else "")
    for r in ranks:
        t0 = time.perf_counter()
        pod = POD(snaps, r)
        pod_seconds = time.perf_counter() - t0
        if args.discrete:
            latent = [pod.encode(tr) for tr in data.train]  # frames
            dt_fit = data.frame_dt
        else:
            latent = [pod.encode(tr) for tr in fine]
            dt_fit = data.dt

        # Floor: project the true targets
        fl = floor_mse(pod, data)
        E.save_result(
            f"podfloor_r{r}_{tag}",
            {
                "model": "pod-floor",
                "rank": r,
                "energy_fraction": pod.energy_fraction,
                "data": data.info(),
                **E.summarize(fl, data.frame_dt),
            },
            fl,
        )
        print(f"[r={r}] energy {pod.energy_fraction:.4f}, floor MSE {np.median(fl):.3g}")

        best = None
        for thr in args.thresholds:
            cfg = sindy_cfg(thr, args.alpha, args.discrete)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fit(latent, dt_fit, cfg, args.discrete)
            fit_seconds = time.perf_counter() - t0 + pod_seconds
            n_active = int(np.count_nonzero(model.coefficients()))
            forecast, stats = make_forecast(model, pod, data.frame_dt, args.discrete)
            vR, v1 = val_score(forecast, data)
            print(
                f"[r={r} thr={thr:g}] active {n_active}, fit {fit_seconds:.1f}s, "
                f"val median step1 {v1:.3g} step{D.R} {vR:.3g}",
                flush=True,
            )
            if best is None or vR < best[0]:
                best = (vR, thr, model, fit_seconds, n_active)

        vR, thr, model, fit_seconds, n_active = best
        forecast, stats = make_forecast(model, pod, data.frame_dt, args.discrete)
        record = {
            "model": kind,
            "n_train": data.n_train,
            "rank": r,
            "energy_fraction": pod.energy_fraction,
            "threshold": thr,
            "alpha": args.alpha,
            "thresholds_scanned": args.thresholds,
            "val_stepR_median": vR,
            "n_active_terms": n_active,
            "n_params": n_active,
            "fit_seconds": fit_seconds,
            "fit_device": "cpu",
            "equations": model.equations(precision=4),
            "integration_stats": stats,  # filled in during the test rollouts below
        }
        E.evaluate(f"{kind}_r{r}_{tag}", forecast, data, H=1, record=record)


if __name__ == "__main__":
    main()
