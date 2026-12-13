"""
POD + SINDy arm of the Dynabench comparison, scored with evaluate.py.

    uv run python experiments/dynabench/run_sindy.py --L 22 --n-train 100
    uv run python experiments/dynabench/run_sindy.py --L 22 --n-train 100 --ranks 33 \
        --thresholds 0 0.01 0.03 --discrete

For each POD rank r and STLSQ threshold:
  1. POD basis from the stacked, centred training snapshots (all samples at the cache's dt),
     computed once from the (n_state x n_state) covariance (an SVD of the snapshot matrix,
     ~400k columns at n_train = 1000, would not fit) and truncated per rank.
  2. Latent coordinates scaled to unit variance per mode, so one STLSQ threshold means the
     same thing for every mode.
  3. Quadratic library with bias: it contains the exact Galerkin model of the truncated KS.
  4. Continuous time: x_dot by 2nd-order finite differences per trajectory on the fine
     samples (dt = 0.5; the networks see only frames, SINDy sees the same trajectories
     sampled finer). Discrete time (--discrete): x_{k+1} = f(x_k) at the frame spacing.
     Above --max-samples, the fit uses every k-th (state, derivative) pair, so the
     library matrix stays in memory; derivatives are always taken at full resolution.
  5. Validation: the median MSE at step R on the validation windows picks the threshold.
  6. Test: rollouts of the selected model per rank, plus the POD projection floor.

Rollouts stay in latent space: encode the last history frame, integrate R frames, decode
(H = 1: the model is Markovian in the POD state). The fitted model is evaluated directly
from its coefficient matrix, vectorized over all windows at once, and integrated with
fixed-step RK4 (--int-dt). A window whose state leaves |a| < DIVERGE_BOUND (unit-variance
coordinates, so ~100 std) is set to NaN from then on and counts as diverged; the others
carry on. pysindy.SINDy.simulate integrates one window at a time through solve_ivp, which
is far too slow for thousands of windows, and a single diverging window would stall a
batched adaptive solve.
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
import pysindy as ps

try:
    from . import data as D
    from . import evaluate as E
except ImportError:  # run as a script
    import data as D
    import evaluate as E

DIVERGE_BOUND = 100.0


class PODBasis:
    """Centred POD of a snapshot set; `truncate(r)` gives a rank-r reduction."""

    def __init__(self, snapshots: np.ndarray):
        # snapshots: (M, ny, nx) float32; accumulate the covariance in chunks, in float64
        self.shape = snapshots.shape[1:]
        M = snapshots.shape[0]
        X = snapshots.reshape(M, -1)
        self.mean = X.mean(axis=0, dtype=np.float64)
        n = X.shape[1]
        C = np.zeros((n, n))
        for b in range(0, M, 20000):
            Xc = X[b : b + 20000].astype(np.float64) - self.mean
            C += Xc.T @ Xc
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        self.energy = np.clip(evals[order], 0, None)
        self.modes = evecs[:, order]
        self.n_snapshots = M

    def rank_for(self, fraction: float) -> int:
        cum = np.cumsum(self.energy) / self.energy.sum()
        return int(np.searchsorted(cum, fraction) + 1)

    def truncate(self, r: int) -> "POD":
        return POD(self, r)


class POD:
    """Rank-r centred POD with unit-variance latent coordinates."""

    def __init__(self, basis: PODBasis, r: int):
        self.shape, self.mean, self.rank = basis.shape, basis.mean, r
        self.U = basis.modes[:, :r]
        self.scale = np.sqrt(basis.energy[:r] / basis.n_snapshots)  # std of each coordinate
        self.energy_fraction = float(basis.energy[:r].sum() / basis.energy.sum())

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """(..., ny, nx) -> (..., r)."""
        lead = frames.shape[: -len(self.shape)]
        X = frames.reshape(*lead, -1).astype(np.float64) - self.mean
        return (X @ self.U) / self.scale

    def decode(self, a: np.ndarray) -> np.ndarray:
        """(..., r) -> (..., ny, nx)."""
        X = (a * self.scale) @ self.U.T + self.mean
        return X.reshape(*a.shape[:-1], *self.shape)


# -- fitting --------------------------------------------------------------------------------


def make_model(threshold: float, alpha: float, discrete: bool):
    lib = ps.PolynomialLibrary(degree=2, include_bias=True)
    opt = ps.STLSQ(threshold=threshold, alpha=alpha)
    if discrete:
        return ps.DiscreteSINDy(optimizer=opt, feature_library=lib)
    return ps.SINDy(optimizer=opt, feature_library=lib)


def training_pairs(latent: list[np.ndarray], dt: float, discrete: bool, max_samples: int | None):
    """
    (x, target) arrays for the regression: target = x_dot (continuous, finite differences
    per trajectory) or x_{k+1} (discrete). Thinned to at most `max_samples` rows.
    """
    if discrete:
        xs = [a[:-1] for a in latent]
        ys = [a[1:] for a in latent]
    else:
        fd = ps.FiniteDifference(order=2)
        xs = latent
        ys = [fd(a, t=dt) for a in latent]
    x, y = np.concatenate(xs), np.concatenate(ys)
    if max_samples and x.shape[0] > max_samples:
        k = int(np.ceil(x.shape[0] / max_samples))
        x, y = x[::k], y[::k]
    return x, y


def fit(x: np.ndarray, y: np.ndarray, dt: float, threshold: float, alpha: float, discrete: bool):
    model = make_model(threshold, alpha, discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if discrete:  # x and y are already (x_k, x_{k+1}) pairs across trajectories
            model.fit(x, t=dt, x_next=y)
        else:
            model.fit(x, t=dt, x_dot=y)
    return model


class QuadraticRHS:
    """f(a) = Theta(a) @ Xi.T for pysindy's degree-2 PolynomialLibrary with bias."""

    def __init__(self, model, r: int):
        self.Xi = np.asarray(model.coefficients())  # (r, n_features)
        pairs = list(itertools.combinations_with_replacement(range(r), 2))
        self.I = np.array([p[0] for p in pairs])
        self.J = np.array([p[1] for p in pairs])
        names = model.get_feature_names()
        expected = 1 + r + len(pairs)
        if len(names) != expected or self.Xi.shape != (r, expected):
            raise RuntimeError(f"unexpected library layout: {len(names)} features")
        # Check against pysindy on random states
        a = np.random.default_rng(0).standard_normal((5, r))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = model.predict(a)
        if not np.allclose(self(a), ref, rtol=1e-8, atol=1e-10):
            raise RuntimeError("QuadraticRHS disagrees with model.predict")

    def theta(self, a: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ones((a.shape[0], 1)), a, a[:, self.I] * a[:, self.J]], 1)

    def __call__(self, a: np.ndarray) -> np.ndarray:
        return self.theta(a) @ self.Xi.T


def _clip_diverged(a: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(a).all(axis=1) | (np.abs(a).max(axis=1) > DIVERGE_BOUND)
    a[bad] = np.nan
    return a


def rollout_latent(
    f: QuadraticRHS, a0: np.ndarray, n_frames: int, frame_dt: float, discrete: bool, int_dt: float
) -> np.ndarray:
    """(B, r) -> (B, n_frames, r)."""
    out = np.empty((a0.shape[0], n_frames, a0.shape[1]))
    a = a0.copy()
    sub = max(1, int(round(frame_dt / int_dt)))
    h = frame_dt / sub
    with np.errstate(all="ignore"):
        for k in range(n_frames):
            if discrete:
                a = f(a)
            else:
                for _ in range(sub):
                    k1 = f(a)
                    k2 = f(a + 0.5 * h * k1)
                    k3 = f(a + 0.5 * h * k2)
                    k4 = f(a + h * k3)
                    a = a + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            a = _clip_diverged(a)
            out[:, k] = a
    return out


def make_forecast(f: QuadraticRHS, pod: POD, frame_dt: float, discrete: bool, int_dt: float):
    def forecast(hist: np.ndarray) -> np.ndarray:
        a0 = pod.encode(hist[:, -1])
        A = rollout_latent(f, a0, D.R, frame_dt, discrete, int_dt)
        return pod.decode(A).astype(np.float32)

    return forecast


def r2(f: QuadraticRHS, x: np.ndarray, y: np.ndarray) -> float:
    pred = f(x)
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean(axis=0)) ** 2))


def floor_mse(pod: POD, frames: np.ndarray, window_stride=8) -> np.ndarray:
    """Per-window, per-step MSE of the POD projection of the true targets."""
    windows = D.window_starts(frames.shape[0], frames.shape[1], window_stride)
    out = np.empty((len(windows), D.R))
    for b in range(0, len(windows), 512):
        w = D.gather(frames, windows[b : b + 512])[:, D.H_MAX :]
        rec = pod.decode(pod.encode(w))
        out[b : b + 512] = np.mean((rec - w) ** 2, axis=(2, 3))
    return out


def val_score(forecast, data: D.KSData) -> tuple[float, float, int]:
    """Median MSE at step 1 and step R on all validation windows, and # diverged."""
    windows = D.window_starts(data.val.shape[0], data.val.shape[1], stride=8)
    mse, _ = E.rollout_mse(forecast, data.val, windows, H=1, batch=len(windows))
    m = np.where(np.isfinite(mse), mse, np.inf)
    n_div = int((~np.isfinite(mse).all(axis=1) | (mse > E.DIVERGED).any(axis=1)).sum())
    return float(np.median(m[:, 0])), float(np.median(m[:, -1])), n_div


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument(
        "--ranks", type=int, nargs="*", default=None, help="POD ranks (default: 90/99%% energy)"
    )
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.003, 0.01, 0.03, 0.1])
    p.add_argument("--alpha", type=float, default=0.05, help="STLSQ ridge weight")
    p.add_argument("--discrete", action="store_true", help="discrete-time SINDy at frame_dt")
    p.add_argument("--int-dt", type=float, default=0.05, help="RK4 step (continuous time)")
    p.add_argument("--max-samples", type=int, default=200_000)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    data = D.load(args.L, n_train=args.n_train, frame_dt=args.frame_dt, keep_fine=True)
    fine = data.fine["train"]  # (n, T, ny, nx) at the cache dt
    t0 = time.perf_counter()
    basis = PODBasis(fine.reshape(-1, *fine.shape[2:]))
    pod_seconds = time.perf_counter() - t0
    energy_ranks = {f: basis.rank_for(f) for f in (0.9, 0.99, 0.999)}
    print(f"POD ({pod_seconds:.1f}s): ranks for 90/99/99.9% energy: {energy_ranks}")
    ranks = args.ranks or [energy_ranks[0.9], energy_ranks[0.99]]

    kind = "sindy-disc" if args.discrete else "sindy-cont"
    tag = f"L{args.L:g}_dt{args.frame_dt:g}_n{data.n_train}" + (f"_{args.tag}" if args.tag else "")
    for r in ranks:
        pod = basis.truncate(r)
        src = data.train if args.discrete else fine
        dt_fit = data.frame_dt if args.discrete else data.dt
        x, y = training_pairs(
            [pod.encode(tr) for tr in src], dt_fit, args.discrete, args.max_samples
        )

        fl = floor_mse(pod, data.test)
        E.save_result(
            f"podfloor_r{r}_{tag}",
            {
                "model": "pod-floor",
                "rank": r,
                "energy_fraction": pod.energy_fraction,
                "n_train": data.n_train,
                "data": data.info(),
                **E.summarize(fl, data.frame_dt),
            },
            fl,
        )
        print(
            f"[r={r}] energy {pod.energy_fraction:.4f}, floor MSE {np.median(fl):.3g}, "
            f"{x.shape[0]} fit samples",
            flush=True,
        )

        scan, best = [], None
        for thr in args.thresholds:
            t0 = time.perf_counter()
            model = fit(x, y, dt_fit, thr, args.alpha, args.discrete)
            fit_seconds = time.perf_counter() - t0
            f = QuadraticRHS(model, r)
            n_active = int(np.count_nonzero(f.Xi))
            forecast = make_forecast(f, pod, data.frame_dt, args.discrete, args.int_dt)
            t0 = time.perf_counter()
            v1, vR, n_div = val_score(forecast, data)
            row = {
                "threshold": thr,
                "n_active": n_active,
                "fit_seconds": fit_seconds,
                "r2_in_sample": r2(f, x, y),
                "val_step1_median": v1,
                "val_stepR_median": vR,
                "val_n_diverged": n_div,
                "val_seconds": time.perf_counter() - t0,
            }
            scan.append(row)
            print(
                f"[r={r} thr={thr:g}] active {n_active}, R2 {row['r2_in_sample']:.3f}, "
                f"fit {fit_seconds:.1f}s, val median step1 {v1:.3g} step{D.R} {vR:.3g}, "
                f"diverged {n_div}, val {row['val_seconds']:.1f}s",
                flush=True,
            )
            if best is None or vR < best[0]["val_stepR_median"]:
                best = (row, model, f)

        row, model, f = best
        forecast = make_forecast(f, pod, data.frame_dt, args.discrete, args.int_dt)
        record = {
            "model": kind,
            "n_train": data.n_train,
            "rank": r,
            "energy_fraction": pod.energy_fraction,
            "threshold": row["threshold"],
            "alpha": args.alpha,
            "int_dt": args.int_dt,
            "n_fit_samples": int(x.shape[0]),
            "scan": scan,
            "n_active_terms": row["n_active"],
            "n_params": row["n_active"],
            "fit_seconds": row["fit_seconds"] + pod_seconds,
            "fit_device": "cpu",
            "r2_in_sample": row["r2_in_sample"],
            "equations": model.equations(precision=4),
        }
        E.evaluate(f"{kind}_r{r}_{tag}", forecast, data, H=1, record=record)


if __name__ == "__main__":
    main()
