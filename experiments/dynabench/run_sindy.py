"""
POD + SINDy arm of the Dynabench comparison, scored with evaluate.py.

    uv run python experiments/dynabench/run_sindy.py --L 22 --n-train 100
    uv run python experiments/dynabench/run_sindy.py --L 22 --n-train 100 --ranks 33 \
        --thresholds 0 0.01 0.03 --discrete

For each POD rank r and STLSQ threshold:
  1. POD basis from the stacked, centred training snapshots (all samples at the cache's dt),
     by romctl.pod.compute_pod (SVD of the snapshot matrix), computed once and truncated
     per rank.
  2. Latent coordinates scaled to unit variance per mode, so one STLSQ threshold means the
     same thing for every mode.
  3. Quadratic library with bias: it contains the exact Galerkin model of the truncated KS.
     Fitted by STLSQ (same algorithm as pysindy.STLSQ, checked by --selftest) on the Gram
     matrix Theta'Theta, accumulated once per rank: pysindy's STLSQ refits on the full
     library matrix for every target and iteration, which took 30 s at rank 33 with 20
     trajectories and scales as (#features)^2 x #samples.
  4. Continuous time: x_dot by 2nd-order finite differences per trajectory on the fine
     samples (dt = 0.5; the networks see only frames, SINDy sees the same trajectories
     sampled finer). Discrete time (--discrete): x_{k+1} = f(x_k) at the frame spacing.
     Above --max-samples, the fit uses every k-th (state, derivative) pair, so the
     library matrix stays in memory; derivatives are always taken at full resolution.
  5. Validation: the mean valid prediction time (VPT, steps before MSE > 0.5) on the
     validation windows picks the threshold, ties going to the lower step-1 median. (The
     step-R median, used first, is past the predictability horizon and rewarded models that
     do not forecast: no active terms, i.e. persistence, or strong damping toward 0.)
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
import os
import pathlib
import time
import warnings

import numpy as np
import scipy.linalg

from romctl.pod import compute_pod, project_onto_pod, reconstruct_from_pod, select_rank

try:
    from . import data as D
    from . import evaluate as E
except ImportError:  # run as a script
    import data as D
    import evaluate as E

DIVERGE_BOUND = 100.0


class PODBasis:
    """
    Centred POD of a snapshot set by romctl.pod.compute_pod; `truncate(r)` gives a rank-r
    reduction. `rank` / `energy_fraction` (exactly one) set how many modes are kept; the
    singular values, and so the energy ranks, are always complete.
    """

    def __init__(
        self, snapshots: np.ndarray, rank: int | None = None, energy_fraction: float | None = None
    ):
        # snapshots: (M, ny, nx); pod.py works on the (n_state, M) snapshot matrix
        self.shape = snapshots.shape[1:]
        M = snapshots.shape[0]
        X = snapshots.reshape(M, -1).T.astype(np.float64)
        self.mean = X.mean(axis=1)
        X -= self.mean[:, None]
        pod = compute_pod(X, rank=rank, energy_fraction=energy_fraction)
        self.modes = pod.U
        self.energy = pod.s**2
        self.n_snapshots = M

    def rank_for(self, fraction: float) -> int:
        return select_rank(np.sqrt(self.energy), rank=None, energy_fraction=fraction)

    def truncate(self, r: int) -> "POD":
        if r > self.modes.shape[1]:
            raise ValueError(f"rank {r} > the {self.modes.shape[1]} modes computed")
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
        X = frames.reshape(-1, self.U.shape[0]).T
        A = project_onto_pod(self.U, X, self.mean).T / self.scale
        return A.reshape(*lead, self.rank)

    def decode(self, a: np.ndarray) -> np.ndarray:
        """(..., r) -> (..., ny, nx)."""
        A = (a.reshape(-1, self.rank) * self.scale).T
        X = reconstruct_from_pod(self.U, A, self.mean).T
        return X.reshape(*a.shape[:-1], *self.shape)


# -- fitting --------------------------------------------------------------------------------


class Library:
    """Degree-2 polynomial library with bias, in pysindy's PolynomialLibrary order."""

    def __init__(self, r: int):
        self.r = r
        pairs = list(itertools.combinations_with_replacement(range(r), 2))
        self.I = np.array([p[0] for p in pairs], dtype=int)
        self.J = np.array([p[1] for p in pairs], dtype=int)
        self.n_features = 1 + r + len(pairs)

    def theta(self, a: np.ndarray) -> np.ndarray:
        """(n, r) -> (n, n_features)."""
        return np.concatenate([np.ones((a.shape[0], 1)), a, a[:, self.I] * a[:, self.J]], 1)

    def names(self) -> list[str]:
        quad = [f"x{i}^2" if i == j else f"x{i} x{j}" for i, j in zip(self.I, self.J)]
        return ["1", *[f"x{i}" for i in range(self.r)], *quad]


class Gram:
    """
    Sufficient statistics of the regression target ~ Theta(x): G = Theta'Theta,
    B = Theta'Y, plus sum(Y^2) and sum(Y) for R^2. Accumulated in chunks, so the library
    matrix is never held in memory whole, and shared by every threshold.
    """

    def __init__(self, lib: Library, x: np.ndarray, y: np.ndarray, chunk: int = 20000):
        p, r = lib.n_features, y.shape[1]
        self.G, self.B = np.zeros((p, p)), np.zeros((p, r))
        for k in range(0, x.shape[0], chunk):
            th = lib.theta(x[k : k + chunk])
            self.G += th.T @ th
            self.B += th.T @ y[k : k + chunk]
        self.yy, self.ysum, self.n = (y**2).sum(0), y.sum(0), x.shape[0]

    def r2(self, Xi: np.ndarray) -> float:
        """In-sample R^2 of Theta @ Xi.T, pooled over targets."""
        sse = (
            self.yy
            - 2 * np.einsum("jp,pj->j", Xi, self.B)
            + np.einsum("jp,pq,jq->j", Xi, self.G, Xi)
        )
        sst = self.yy - self.ysum**2 / self.n
        return float(1 - sse.sum() / sst.sum())


def _solve(G: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    A = G + alpha * np.eye(G.shape[0])
    try:
        return scipy.linalg.solve(A, b, assume_a="pos", check_finite=False)
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        return np.linalg.lstsq(A, b, rcond=None)[0]


def stlsq(gram: Gram, threshold: float, alpha: float, max_iter: int = 20, unbias: bool = True):
    """
    Sequentially thresholded least squares, as pysindy.STLSQ: ridge regression on the
    active terms, zero those with |coef| < threshold, repeat until the support is stable;
    then (unbias) refit the support by ordinary least squares. Works on the Gram matrix,
    which makes it independent of the number of samples. Returns Xi, shape (r, p).
    """
    G, B = gram.G, gram.B
    p, r = B.shape
    Xi = np.zeros((r, p))
    W0 = _solve(G, B, alpha)  # first iteration: same (full) support for every target
    for j in range(r):
        w = W0[:, j]
        S = np.ones(p, bool)
        for _ in range(max_iter):
            keep = np.abs(w) >= threshold
            if keep.all():
                break
            idx = np.flatnonzero(S)
            S[idx[~keep]] = False
            if not S.any():
                break
            w = _solve(G[np.ix_(S, S)], B[S, j], alpha)
        if S.any():
            if unbias:
                w = _solve(G[np.ix_(S, S)], B[S, j], 1e-10 * np.trace(G) / p)
            Xi[j, S] = w
    return Xi


class QuadraticRHS:
    """f(a) = Theta(a) @ Xi.T."""

    def __init__(self, lib: Library, Xi: np.ndarray):
        self.lib, self.Xi = lib, Xi
        # Evaluate only the library columns some equation uses: a sparse model is then
        # cheap to integrate (theta(a) dominates the cost of a dense one).
        cols = np.flatnonzero(np.any(Xi != 0, axis=0))
        r = lib.r
        left = np.concatenate([[0], np.arange(1, r + 1), lib.I + 1])
        right = np.concatenate([[0], np.zeros(r, int), lib.J + 1])
        self._left, self._right = left[cols], right[cols]
        self._XiT = np.ascontiguousarray(Xi[:, cols].T)

    @property
    def linear(self) -> np.ndarray:
        """Linear block (r, r) of the model, for the step-size choice."""
        return self.Xi[:, 1 : 1 + self.lib.r]

    def __call__(self, a: np.ndarray) -> np.ndarray:
        ext = np.concatenate([np.ones((a.shape[0], 1)), a], 1)
        return (ext[:, self._left] * ext[:, self._right]) @ self._XiT

    def equations(self, precision: int = 4) -> list[str]:
        names = self.lib.names()
        return [
            " + ".join(f"{row[k]:.{precision}g} {names[k]}" for k in np.flatnonzero(row)) or "0"
            for row in self.Xi
        ]


def training_pairs(latent: list[np.ndarray], dt: float, discrete: bool, max_samples: int | None):
    """
    (x, target) arrays for the regression: target = x_dot (continuous, 2nd-order finite
    differences per trajectory) or x_{k+1} (discrete). Thinned to at most `max_samples` rows.
    """
    if discrete:
        xs = [a[:-1] for a in latent]
        ys = [a[1:] for a in latent]
    else:
        xs = latent
        ys = [np.gradient(a, dt, axis=0, edge_order=2) for a in latent]
    x, y = np.concatenate(xs), np.concatenate(ys)
    if max_samples and x.shape[0] > max_samples:
        k = int(np.ceil(x.shape[0] / max_samples))
        x, y = x[::k], y[::k]
    return x, y


def selftest():
    """Check stlsq against pysindy.STLSQ on a small random sparse quadratic problem."""
    import pysindy as ps

    rng = np.random.default_rng(0)
    r, lib = 4, Library(4)
    x = rng.standard_normal((2000, r))
    Xi_true = rng.standard_normal((r, lib.n_features)) * (rng.random((r, lib.n_features)) < 0.3)
    y = lib.theta(x) @ Xi_true.T + 0.05 * rng.standard_normal((2000, r))
    for thr in (0.0, 0.1, 0.5):
        ours = stlsq(Gram(lib, x, y), thr, 0.05)
        opt = ps.STLSQ(threshold=thr, alpha=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt.fit(lib.theta(x), y)
        ref = opt.coef_
        print(
            f"threshold {thr}: max |ours - pysindy| = {np.abs(ours - ref).max():.2e}, "
            f"support equal: {np.array_equal(ours != 0, ref != 0)}"
        )


def _clip_diverged(a: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(a).all(axis=1) | (np.abs(a).max(axis=1) > DIVERGE_BOUND)
    a[bad] = np.nan
    return a


RK4_STABLE = 2.5
MAX_EQUATION_TERMS = 5000  # above this, equations are left out of the results JSON
CHECKPOINTS = (
    pathlib.Path(__file__).resolve().parent / "checkpoints"
)  # RK4 is stable for real eigenvalues h * lambda > -2.78


def substeps(linear: np.ndarray, frame_dt: float, int_dt: float) -> int:
    """
    RK4 substeps per frame: at most `int_dt` long, and short enough that h * |lambda| stays
    inside RK4's stability region for every eigenvalue of the model's linear part. POD
    modes carry some small-scale content, so the projected -lap^2 makes even a Galerkin
    model stiff (|lambda| ~ 300 at rank 110, L = 22), and explicit steps of 0.05 blow up.
    """
    lam = np.abs(np.linalg.eigvals(linear)).max() if linear.size else 0.0
    h = min(int_dt, RK4_STABLE / lam) if lam > 0 else int_dt
    return max(1, int(np.ceil(frame_dt / h - 1e-9)))


ROLLOUT_THREADS = int(os.environ.get("ROLLOUT_THREADS", os.cpu_count() or 1))


def rollout_latent(
    f: QuadraticRHS, a0: np.ndarray, n_frames: int, frame_dt: float, discrete: bool, int_dt: float
) -> np.ndarray:
    """
    (B, r) -> (B, n_frames, r). Windows are independent, so large batches are split over
    ROLLOUT_THREADS threads (BLAS limited to one thread each): evaluating the library is
    elementwise numpy work, which is single-threaded and dominates for dense models.
    """
    n = min(ROLLOUT_THREADS, a0.shape[0] // 64)
    if n <= 1:
        return _rollout_serial(f, a0, n_frames, frame_dt, discrete, int_dt)
    from concurrent.futures import ThreadPoolExecutor

    from threadpoolctl import threadpool_limits

    parts = np.array_split(a0, n)
    with threadpool_limits(1), ThreadPoolExecutor(n) as ex:
        res = ex.map(lambda a: _rollout_serial(f, a, n_frames, frame_dt, discrete, int_dt), parts)
        return np.concatenate(list(res))


def _rollout_serial(f, a0, n_frames, frame_dt, discrete, int_dt):
    out = np.empty((a0.shape[0], n_frames, a0.shape[1]))
    a = a0.copy()
    sub = substeps(f.linear, frame_dt, int_dt)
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


def floor_mse(pod: POD, frames: np.ndarray, window_stride=8) -> np.ndarray:
    """Per-window, per-step MSE of the POD projection of the true targets."""
    windows = D.window_starts(frames.shape[0], frames.shape[1], window_stride)
    out = np.empty((len(windows), D.R))
    for b in range(0, len(windows), 512):
        w = D.gather(frames, windows[b : b + 512])[:, D.H_MAX :]
        rec = pod.decode(pod.encode(w))
        out[b : b + 512] = np.mean((rec - w) ** 2, axis=(2, 3))
    return out


def val_score(forecast, data: D.KSData) -> dict:
    """Step-1 / step-R medians, mean and median VPT, and # diverged on all validation windows."""
    windows = D.window_starts(data.val.shape[0], data.val.shape[1], stride=8)
    mse, _ = E.rollout_mse(forecast, data.val, windows, H=1, batch=len(windows))
    s = E.summarize(mse, data.frame_dt)
    m = np.where(np.isfinite(mse), mse, np.inf)
    return {
        "val_step1_median": float(np.median(m[:, 0])),
        "val_stepR_median": float(np.median(m[:, -1])),
        "val_vpt_mean": s["vpt_mean"],
        "val_vpt_median": s["vpt_median"],
        "val_n_diverged": s["n_diverged"],
    }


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
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    p.add_argument("--selftest", action="store_true", help="check stlsq against pysindy")
    args = p.parse_args()
    if args.selftest:
        return selftest()

    data = D.load(
        args.L, n_train=args.n_train, frame_dt=args.frame_dt, keep_fine=True, name=args.data
    )
    fine = data.fine["train"]  # (n, T, ny, nx) at the cache dt
    t0 = time.perf_counter()
    snapshots = fine.reshape(-1, *fine.shape[2:])
    if args.ranks:
        basis = PODBasis(snapshots, rank=max(args.ranks))
    else:  # default ranks: 90 and 99% energy
        basis = PODBasis(snapshots, energy_fraction=0.99)
    pod_seconds = time.perf_counter() - t0
    energy_ranks = {f: basis.rank_for(f) for f in (0.9, 0.99, 0.999)}
    print(f"POD ({pod_seconds:.1f}s): ranks for 90/99/99.9% energy: {energy_ranks}")
    ranks = args.ranks or [energy_ranks[0.9], energy_ranks[0.99]]

    kind = "sindy-disc" if args.discrete else "sindy-cont"
    tag = f"{data.tag}_dt{args.frame_dt:g}_n{data.n_train}" + (f"_{args.tag}" if args.tag else "")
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

        lib = Library(r)
        t0 = time.perf_counter()
        gram = Gram(lib, x, y)
        gram_seconds = time.perf_counter() - t0
        print(f"[r={r}] Gram matrix {lib.n_features}^2 in {gram_seconds:.1f}s", flush=True)

        scan, best = [], None
        for thr in args.thresholds:
            t0 = time.perf_counter()
            Xi = stlsq(gram, thr, args.alpha)
            fit_seconds = time.perf_counter() - t0 + gram_seconds
            f = QuadraticRHS(lib, Xi)
            sub = 1 if args.discrete else substeps(f.linear, data.frame_dt, args.int_dt)
            n_active = int(np.count_nonzero(f.Xi))
            forecast = make_forecast(f, pod, data.frame_dt, args.discrete, args.int_dt)
            t0 = time.perf_counter()
            v = val_score(forecast, data)
            row = {
                "threshold": thr,
                "n_active": n_active,
                "fit_seconds": fit_seconds,
                "r2_in_sample": gram.r2(Xi),
                **v,
                "rk4_substeps_per_frame": sub,
                "val_seconds": time.perf_counter() - t0,
            }
            scan.append(row)
            print(
                f"[r={r} thr={thr:g}] active {n_active}, R2 {row['r2_in_sample']:.3f}, "
                f"fit {fit_seconds:.1f}s, val median step1 {v['val_step1_median']:.3g} "
                f"step{D.R} {v['val_stepR_median']:.3g}, VPT mean {v['val_vpt_mean']:.2f}, "
                f"diverged {v['val_n_diverged']}, {sub} substeps, val {row['val_seconds']:.1f}s",
                flush=True,
            )
            key = (-v["val_vpt_mean"], v["val_step1_median"])
            if best is None or key < best[0]:
                best = (key, row, f)

        _, row, f = best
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
            "fit_seconds_note": "POD + Gram matrix + STLSQ at the selected threshold",
            "scan": scan,
            "n_active_terms": row["n_active"],
            "n_params": row["n_active"],
            "fit_seconds": row["fit_seconds"] + pod_seconds,
            "fit_device": "cpu",
            "r2_in_sample": row["r2_in_sample"],
            # Dense models (up to ~700k terms) would make the JSON tens of MB; the
            # coefficients are always saved to checkpoints/ (with the POD basis).
            "equations": (
                f.equations(precision=4) if row["n_active"] <= MAX_EQUATION_TERMS else None
            ),
        }
        name = f"{kind}_r{r}_{tag}"
        CHECKPOINTS.mkdir(exist_ok=True)
        np.savez_compressed(
            CHECKPOINTS / f"{name}.npz",
            Xi=f.Xi,
            modes=pod.U,
            scale=pod.scale,
            mean=pod.mean,
            feature_names=np.array(f.lib.names()),
        )
        E.evaluate(name, forecast, data, H=1, record=record)


if __name__ == "__main__":
    main()
