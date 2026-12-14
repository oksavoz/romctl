"""
POD-Galerkin diagnostic: what can a quadratic model in r POD coordinates do at best?

    uv run python experiments/dynabench/galerkin.py --L 22 --n-train 100 --ranks 33 67 110

The exact KS right-hand side f(u) = -lap u - lap^2 u - 1/2 |grad u|^2 is evaluated
spectrally on the observed 32^2 grid (3/2 zero-padding for the quadratic term) and
projected onto the POD modes. With the unit-variance coordinates of run_sindy.py,

    a_dot = U' f(mean + U (scale * a)) / scale,

which is exactly quadratic in a: the intrusive POD-Galerkin model, i.e. the model that
SINDy's quadratic library could recover with infinite data and no closure error. Reports,
per rank, against finite-difference derivatives of the latent training trajectories:

  R2 full       U' f(u_true) / scale       (should be ~1: checks the RHS and derivatives)
  R2 Galerkin   U' f(P_r u_true) / scale   (the best achievable in-sample R2 for SINDy)

and scores Galerkin rollouts on the test windows with evaluate.py, as `galerkin_r<r>`.
A low Galerkin R2 means the truncated modes drive the retained ones (a closure problem)
and no quadratic model at that rank can fit well; a high one with a low SINDy R2 means
the regression is at fault.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np

try:
    from . import data as D
    from . import evaluate as E
    from .run_sindy import POD, PODBasis, rollout_latent, substeps, training_pairs
except ImportError:  # run as a script
    import data as D
    import evaluate as E
    from run_sindy import POD, PODBasis, rollout_latent, substeps, training_pairs


class KSRHS:
    """
    Spectral KS right-hand side on an n x n periodic grid, in normalized units:
    du/dt = f(std * u + mean_field) / std. With `a_field` (the heterogeneous system), the
    linear part is -div(a grad u) - lap^2 u instead of -lap u - lap^2 u.
    """

    def __init__(self, L: float, n: int, std: float, mean_field=0.0, a_field=None):
        self.n, self.m, self.std = n, 3 * n // 2, std
        self.mean_field, self.a = mean_field, a_field
        k = 2 * np.pi / L * np.fft.fftfreq(n, d=1.0 / n)
        self.ky, self.kx = np.meshgrid(k, k, indexing="ij")
        k2 = self.kx**2 + self.ky**2
        self.lin = k2 - k2**2
        f = np.fft.fftfreq(n, d=1.0 / n).astype(int)
        self.pad_idx = np.ix_(f % self.m, f % self.m)  # n-grid modes inside the m-grid

    @classmethod
    def for_data(cls, data: D.KSData, n: int) -> KSRHS:
        a = None
        if data.meta.get("system", "ks") == "hks":
            from romctl.systems import HeterogeneousKS2D

            a = HeterogeneousKS2D(**data.meta["solver"]).a_field(n)
        return cls(data.L, n, data.std, data.mean_field, a)

    def _pad(self, U: np.ndarray) -> np.ndarray:
        P = np.zeros((*U.shape[:-2], self.m, self.m), complex)
        P[(...,) + self.pad_idx] = U
        return P

    def linear(self, U: np.ndarray) -> np.ndarray:
        """Fourier transform of the linear part, applied to a field's transform U."""
        if self.a is None:
            return self.lin * U
        k2 = self.kx**2 + self.ky**2
        ax = np.fft.fft2(self.a * np.fft.ifft2(1j * self.kx * U).real)
        ay = np.fft.fft2(self.a * np.fft.ifft2(1j * self.ky * U).real)
        return -(k2**2) * U - (1j * self.kx * ax + 1j * self.ky * ay)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """(..., n, n) normalized field -> du/dt in normalized units."""
        U = np.fft.fft2(self.std * u + self.mean_field)
        s = (self.m / self.n) ** 2
        ux = np.fft.ifft2(self._pad(1j * self.kx * U)).real * s
        uy = np.fft.ifft2(self._pad(1j * self.ky * U)).real * s
        N = np.fft.fft2(ux**2 + uy**2)[(...,) + self.pad_idx] / s
        N[..., 0, 0] = 0  # mean removed, as in the solver
        rhs = self.linear(U) - 0.5 * N
        return np.fft.ifft2(rhs).real / self.std


class GalerkinRHS:
    def __init__(self, pod: POD, ks: KSRHS):
        self.pod, self.ks = pod, ks
        # Linear part in latent coordinates (for the RK4 step count only):
        # diag(1/scale) U' Lin U diag(scale)
        modes = pod.U.T.reshape(pod.rank, *pod.shape)
        lin_modes = np.fft.ifft2(ks.linear(np.fft.fft2(modes))).real.reshape(pod.rank, -1)
        self.linear = (pod.U.T @ lin_modes.T) * pod.scale[None, :] / pod.scale[:, None]

    def project(self, dudt: np.ndarray) -> np.ndarray:
        lead = dudt.shape[:-2]
        return (dudt.reshape(*lead, -1) @ self.pod.U) / self.pod.scale

    def __call__(self, a: np.ndarray) -> np.ndarray:
        return self.project(self.ks(self.pod.decode(a)))


def r2(pred: np.ndarray, y: np.ndarray) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean(0)) ** 2))


def make_forecast(g: GalerkinRHS, frame_dt: float, int_dt: float):
    def forecast(hist: np.ndarray) -> np.ndarray:
        a0 = g.pod.encode(hist[:, -1])
        A = rollout_latent(g, a0, D.R, frame_dt, False, int_dt)
        return g.pod.decode(A).astype(np.float32)

    return forecast


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument("--ranks", type=int, nargs="+", default=[33, 67, 110])
    p.add_argument("--int-dt", type=float, default=0.05)
    p.add_argument("--n-r2-traj", type=int, default=20, help="trajectories for the R2 check")
    p.add_argument("--no-rollout", action="store_true")
    p.add_argument("--cache", type=pathlib.Path, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    args = p.parse_args()

    data = D.load(
        args.L, args.n_train, args.frame_dt, keep_fine=True, path=args.cache, name=args.data
    )
    fine = data.fine["train"]
    basis = PODBasis(fine.reshape(-1, *fine.shape[2:]), rank=max(args.ranks))
    ks = KSRHS.for_data(data, fine.shape[-1])
    sub = fine[: args.n_r2_traj].astype(np.float64)
    dudt_true = ks(sub)  # (n, T, ny, nx)

    # Check the RHS itself against finite differences in the full field
    fd_full = np.gradient(sub, data.dt, axis=1, edge_order=2)
    print(f"field-space R2 of f(u) vs finite differences: {r2(dudt_true, fd_full):.4f}")

    tag = f"{data.tag}_dt{args.frame_dt:g}_n{data.n_train}" + (f"_{args.tag}" if args.tag else "")
    for r in args.ranks:
        pod = basis.truncate(r)
        g = GalerkinRHS(pod, ks)
        latent = [pod.encode(tr) for tr in sub]
        x, y = training_pairs(latent, data.dt, False, None)
        t0 = time.perf_counter()
        r2_full = r2(np.concatenate([g.project(d) for d in dudt_true]), y)
        r2_gal = r2(g(x), y)
        print(
            f"[r={r}] energy {pod.energy_fraction:.4f}: R2 full {r2_full:.4f}, "
            f"R2 Galerkin {r2_gal:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        if args.no_rollout:
            continue
        record = {
            "model": "galerkin",
            "n_train": data.n_train,
            "rank": r,
            "energy_fraction": pod.energy_fraction,
            "r2_full_projected": r2_full,
            "r2_galerkin": r2_gal,
            "int_dt": args.int_dt,
            "rk4_substeps_per_frame": substeps(g.linear, data.frame_dt, args.int_dt),
            "n_params": 0,
            "fit_seconds": 0.0,
        }
        forecast = make_forecast(g, data.frame_dt, args.int_dt)
        E.evaluate(f"galerkin_r{r}_{tag}", forecast, data, H=1, record=record)


if __name__ == "__main__":
    main()
