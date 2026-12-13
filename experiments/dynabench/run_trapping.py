"""
TrappingSR3 (pysindy) on KS at low rank, in the real Fourier basis. Validation only.

    uv run python experiments/dynabench/run_trapping.py --ranks 8 16 20

TrappingSR3's guarantee (Kaptanoglu et al. 2021) needs an energy-preserving quadratic term,
sum_{lij} b_l Q_lij b_i b_j = 0 for all b, in coordinates whose Euclidean norm is the
energy. Here the coordinates are orthonormal Fourier coefficients (|b|^2 = |P_r u|^2 in
normalized units, no unit-variance scaling). The u-form KS nonlinearity -1/2 |grad u|^2 is
not energy-preserving (d/dt 1/2 int u^2 contains -1/2 int u |grad u|^2), so this script first
measures how far the exact Galerkin Q is from that: |Sym(Q)| / |Q| over the totally
symmetric part, and the data-averaged energy flux <b . Q(b,b)> against <|b| |Q(b,b)|>.

Fits (all on the same thinned (b, b_dot) samples, pysindy's PolynomialLibrary(2, bias)):
  dense           least squares
  masked          least squares on the selection-rule support (bases.triad_mask)
  dense-ep        least squares with energy-preserving equality constraints on Q (the
                  constraints TrappingSR3's global method imposes), whole library,
                  rank <= --trap-max-rank
  masked-ep       the same on the selection-rule support (scales to rank ~100)
  trap-global     (rank <= --trap-max-rank: pysindy's P tensors are r^4 x n_features)
                  TrappingSR3(method="global"): energy-preserving equality constraints,
                  stability term with weight 1/eta, no sparsity (reg_weight_lam = 0)
  trap-local      TrappingSR3(method="local"): energy preservation as a penalty (beta)
Each is scored on the validation windows (mean VPT), and run for --long-frames frames from
the first frame of every validation trajectory: # diverged, and the mean energy |b|^2 over
the second half against the truth's.
Writes results/trapping_L{L}_n{n}.json.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

try:
    from . import data as D
    from .bases import FourierBasis, quadratic_coefficients, triad_mask
    from .galerkin import KSRHS, GalerkinRHS
    from .run_sindy import Gram, Library, QuadraticRHS, make_forecast, rollout_latent, val_score
    from .run_sparse import thinned_pairs
    from .sindy_opt import energy_preserving_fit, refit
except ImportError:
    import data as D
    from bases import FourierBasis, quadratic_coefficients, triad_mask
    from galerkin import KSRHS, GalerkinRHS
    from run_sindy import Gram, Library, QuadraticRHS, make_forecast, rollout_latent, val_score
    from run_sparse import thinned_pairs
    from sindy_opt import energy_preserving_fit, refit


def q_tensor(Xi: np.ndarray, lib: Library) -> np.ndarray:
    """Quadratic block as Q[l, i, j], symmetric in (i, j)."""
    r = lib.r
    Q = np.zeros((r, r, r))
    c = Xi[:, 1 + r :]
    off = lib.I != lib.J
    Q[:, lib.I, lib.J] = np.where(off, c / 2, c)
    Q[:, lib.J, lib.I] = np.where(off, c / 2, c)
    return Q


def energy_defect(Xi: np.ndarray, lib: Library, b: np.ndarray) -> dict:
    Q = q_tensor(Xi, lib)
    S = (
        Q
        + Q.transpose(0, 2, 1)
        + Q.transpose(1, 0, 2)
        + Q.transpose(1, 2, 0)
        + Q.transpose(2, 0, 1)
        + Q.transpose(2, 1, 0)
    ) / 6
    q = np.einsum("lij,ni,nj->nl", Q, b, b)
    flux = (b * q).sum(1)
    return {
        "sym_over_Q": float(np.linalg.norm(S) / max(np.linalg.norm(Q), 1e-300)),
        "flux_mean_over_abs": float(
            flux.mean() / (np.linalg.norm(b, axis=1) * np.linalg.norm(q, axis=1)).mean()
        ),
        "flux_mean": float(flux.mean()),
    }


def long_run(f, red, data, n_frames: int, int_dt: float) -> dict:
    a0 = red.encode(data.val[:, 0])
    A = rollout_latent(f, a0, n_frames, data.frame_dt, False, int_dt)
    div = ~np.isfinite(A).all(axis=(1, 2))
    true = red.encode(data.val[:, : n_frames + 1])
    half = n_frames // 2
    e_model = (A[~div, half:] ** 2).sum(-1).mean() if (~div).any() else float("nan")
    return {
        "long_frames": n_frames,
        "long_diverged": int(div.sum()),
        "long_energy_model": float(e_model),
        "long_energy_true": float((true[:, half:] ** 2).sum(-1).mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--ranks", type=int, nargs="+", default=[16, 20, 36, 68])
    p.add_argument("--max-samples", type=int, default=20_000)
    p.add_argument("--etas", type=float, nargs="+", default=[1e4, 1e2, 1e0])
    p.add_argument("--betas", type=float, nargs="+", default=[1e2, 1e0])
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--trap-max-rank", type=int, default=20, help="pysindy TrappingSR3 above: no")
    p.add_argument("--long-frames", type=int, default=200)
    p.add_argument("--int-dt", type=float, default=0.05)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    import pysindy as ps

    data = D.load(args.L, n_train=args.n_train, keep_fine=True)
    fine = data.fine["train"]
    fb = FourierBasis(fine.reshape(-1, *fine.shape[2:]))
    ks = KSRHS(args.L, fine.shape[-1], data.std)
    out = {"L": args.L, "n_train": data.n_train, "per_rank": {}}
    for r in args.ranks:
        red = fb.truncate(r)
        red.scale = np.ones(r)  # orthonormal coordinates: |b|^2 is the energy
        lib = Library(r)
        xs, ys = thinned_pairs([red.encode(tr) for tr in fine], data.dt, args.max_samples)
        x, y = np.concatenate(xs), np.concatenate(ys)
        gram = Gram(lib, x, y)
        mask = triad_mask(red.kvec, red.parity, lib.I, lib.J)
        Xg = quadratic_coefficients(GalerkinRHS(red, ks), r, lib.I, lib.J)
        res = {
            "energy_fraction": red.energy_fraction,
            "n_samples": int(x.shape[0]),
            "galerkin_defect": energy_defect(Xg, lib, x[::10]),
            "galerkin_r2": gram.r2(Xg),
            "fits": [],
        }
        print(f"[r={r}] {json.dumps({k: v for k, v in res.items() if k != 'fits'})}", flush=True)

        fits = [("galerkin", None, Xg), ("dense", None, refit(gram, np.ones_like(mask)))]
        fits.append(("masked", None, refit(gram, mask)))
        if r <= args.trap_max_rank:  # whole library: sparse KKT too large beyond
            fits.append(("dense-ep", None, energy_preserving_fit(gram, np.ones_like(mask), lib)))
        fits.append(("masked-ep", None, energy_preserving_fit(gram, mask, lib)))
        trap = (
            []
            if r > args.trap_max_rank
            else [("trap-global", eta) for eta in args.etas]
            + [("trap-local", beta) for beta in args.betas]
        )
        for name, par in trap:
            if name == "trap-global":
                opt = ps.TrappingSR3(
                    _n_tgts=r,
                    _include_bias=True,
                    method="global",
                    eta=par,
                    gamma=-0.1,
                    reg_weight_lam=0.0,
                    max_iter=args.max_iter,
                )
            else:
                opt = ps.TrappingSR3(
                    _n_tgts=r,
                    _include_bias=True,
                    method="local",
                    eta=1e2,
                    alpha=1e20,
                    beta=par,
                    gamma=-0.1,
                    reg_weight_lam=0.0,
                    max_iter=args.max_iter,
                )
            model = ps.SINDy(
                optimizer=opt, feature_library=ps.PolynomialLibrary(2, include_bias=True)
            )
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(xs, t=data.dt, x_dot=ys)
            except Exception as e:  # report and go on
                print(f"[r={r} {name} {par}] failed: {e!r}", flush=True)
                res["fits"].append({"method": name, "param": par, "error": repr(e)})
                continue
            Xi = np.asarray(model.coefficients())
            extra = {"seconds": time.perf_counter() - t0}
            if getattr(opt, "PWeigs_history_", None):
                extra["PW_max_eig"] = float(np.max(opt.PWeigs_history_[-1]))
            fits.append((name, par, Xi, extra))

        for item in fits:
            name, par, Xi = item[:3]
            extra = item[3] if len(item) > 3 else {}
            f = QuadraticRHS(lib, Xi)
            row = {
                "method": name,
                "param": par,
                "n_active": int(np.count_nonzero(Xi)),
                "r2_in_sample": gram.r2(Xi),
                "mass_in_mask": float((Xi[mask] ** 2).sum() / (Xi**2).sum()),
                "defect": energy_defect(Xi, lib, x[::10]),
                **extra,
                **val_score(make_forecast(f, red, data.frame_dt, False, args.int_dt), data),
                **long_run(f, red, data, args.long_frames, args.int_dt),
            }
            res["fits"].append(row)
            print(f"[r={r}] {json.dumps(row)}", flush=True)
        out["per_rank"][r] = res
        (
            D.HERE
            / "results"
            / f"trapping_L{args.L:g}_n{data.n_train}{'_' + args.tag if args.tag else ''}.json"
        ).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
