"""
Is a quadratic model of KS sparse in POD coordinates at all? Diagnostic, validation only.

    uv run python experiments/dynabench/sparsity.py --L 22 --n-train 100

1. How Fourier-like the POD modes are: for each POD mode, the share of its power in one
   D4 orbit of wavevectors and in one +-k pair (cos + sin).
2. Exact POD-Galerkin coefficients (galerkin.py) in the POD basis and in the energy-ranked
   real Fourier basis (bases.py), at ranks that keep whole orbits: how many terms carry
   90 / 99 % of the squared coefficient mass, and (Fourier) whether the support obeys the
   triad + parity selection rules.
3. Dense least-squares SINDy fits (threshold 0) in both bases: the same concentration
   numbers, and (Fourier) the share of the fitted mass inside the selection-rule support.
4. A fit restricted to the selection-rule support (no thresholding, the library pruned by
   symmetry alone), scored like the dense fits on the validation windows (mean VPT).
Writes results/sparsity_L{L}_n{n}.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

try:
    from . import data as D
    from .bases import FourierBasis, quadratic_coefficients, triad_mask
    from .galerkin import KSRHS, GalerkinRHS
    from .run_sindy import (
        Gram,
        Library,
        PODBasis,
        QuadraticRHS,
        _solve,
        make_forecast,
        stlsq,
        training_pairs,
        val_score,
    )
except ImportError:
    import data as D
    from bases import FourierBasis, quadratic_coefficients, triad_mask
    from galerkin import KSRHS, GalerkinRHS
    from run_sindy import (
        Gram,
        Library,
        PODBasis,
        QuadraticRHS,
        _solve,
        make_forecast,
        stlsq,
        training_pairs,
        val_score,
    )


def concentration(Xi: np.ndarray) -> dict:
    """Number of terms (and share of all entries) holding 90 / 99 % of sum(Xi^2)."""
    m = np.sort((Xi**2).ravel())[::-1]
    cum = np.cumsum(m) / m.sum()
    n90, n99 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.99) + 1)
    return {
        "entries": int(Xi.size),
        "nonzero_rel1e-8": int((np.abs(Xi) > 1e-8 * np.abs(Xi).max()).sum()),
        "n90": n90,
        "n99": n99,
        "frac90": n90 / Xi.size,
        "frac99": n99 / Xi.size,
    }


def masked_fit(gram: Gram, mask: np.ndarray) -> np.ndarray:
    """Least squares per target on its allowed columns only."""
    r, p = mask.shape
    Xi = np.zeros((r, p))
    ridge = 1e-10 * np.trace(gram.G) / p
    for j in range(r):
        S = np.flatnonzero(mask[j])
        if S.size:
            Xi[j, S] = _solve(gram.G[np.ix_(S, S)], gram.B[S, j], ridge)
    return Xi


def pod_purity(pod_modes: np.ndarray, fb: FourierBasis, n: int) -> dict:
    P = (fb.modes.T @ pod_modes[:, :n]) ** 2  # (n_fourier, n) power of each POD mode
    P /= P.sum(0, keepdims=True)
    orbit = np.array([P[fb.orbit_key == k].sum(0) for k in np.unique(fb.orbit_key)]).max(0)
    pair_key = fb.kvec[:, 0] * 1000 + fb.kvec[:, 1]
    pair = np.array([P[pair_key == k].sum(0) for k in np.unique(pair_key)]).max(0)
    return {"orbit_share": orbit.tolist(), "pair_share": pair.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--ranks", type=int, nargs="+", default=[34, 68, 110], help="targets")
    p.add_argument("--int-dt", type=float, default=0.05)
    p.add_argument("--no-val", action="store_true")
    args = p.parse_args()

    data = D.load(args.L, n_train=args.n_train, keep_fine=True)
    fine = data.fine["train"]
    snaps = fine.reshape(-1, *fine.shape[2:])
    t0 = time.perf_counter()
    pb, fb = PODBasis(snaps), FourierBasis(snaps)
    print(f"bases in {time.perf_counter() - t0:.0f}s", flush=True)
    orb = fb.orbit_ranks()
    ranks = [int(orb[np.argmin(np.abs(orb - r))]) for r in args.ranks]
    print("Fourier orbit ranks:", orb[:40].tolist())
    print("ranks used:", ranks)

    out = {"L": args.L, "n_train": data.n_train, "ranks": ranks, "per_rank": {}}
    pur = pod_purity(pb.modes, fb, max(ranks))
    out["pod_purity"] = pur
    pe = pb.energy / pb.energy.sum()
    out["pod_energy_rel"] = pe[: max(ranks) + 1].tolist()
    o, q = np.array(pur["orbit_share"]), np.array(pur["pair_share"])
    print(
        f"POD modes 1..{max(ranks)}: share in one orbit median {np.median(o):.3f} "
        f"(min {o.min():.3f}); in one +-k pair median {np.median(q):.3f} (min {q.min():.3f})"
    )
    print("POD energy, consecutive ratios of the first 24:", np.round(pe[1:25] / pe[:24], 3))

    ks = KSRHS(args.L, fine.shape[-1], data.std)
    for r in ranks:
        res = {}
        lib = Library(r)
        for name, basis in (("pod", pb), ("fourier", fb)):
            red = basis.truncate(r)
            gal = GalerkinRHS(red, ks)
            Xg = quadratic_coefficients(gal, r, lib.I, lib.J)
            x, y = training_pairs([red.encode(tr) for tr in fine], data.dt, False, None)
            t0 = time.perf_counter()
            gram = Gram(lib, x, y)
            Xd = stlsq(gram, 0.0, 0.05)
            row = {
                "energy_fraction": red.energy_fraction,
                "galerkin": concentration(Xg),
                "galerkin_r2": gram.r2(Xg),
                "dense": concentration(Xd),
                "dense_r2": gram.r2(Xd),
                "fit_seconds": time.perf_counter() - t0,
            }
            fits = {"dense": Xd}
            if name == "fourier":
                mask = triad_mask(red.kvec, red.parity, lib.I, lib.J)
                Xm = masked_fit(gram, mask)
                fits["masked"] = Xm
                row["mask_terms"] = int(mask.sum())
                row["galerkin_mass_in_mask"] = float((Xg[mask] ** 2).sum() / (Xg**2).sum())
                row["galerkin_max_outside"] = float(np.abs(Xg[~mask]).max())
                row["dense_mass_in_mask"] = float((Xd[mask] ** 2).sum() / (Xd**2).sum())
                row["masked_r2"] = gram.r2(Xm)
            if not args.no_val:
                for fname, Xi in fits.items():
                    t0 = time.perf_counter()
                    fc = make_forecast(QuadraticRHS(lib, Xi), red, data.frame_dt, False, 0.05)
                    row[f"{fname}_val"] = {**val_score(fc, data), "s": time.perf_counter() - t0}
            res[name] = row
            print(f"[r={r} {name}] {json.dumps(row)}", flush=True)
        out["per_rank"][r] = res
        path = D.HERE / "results" / f"sparsity_L{args.L:g}_n{data.n_train}.json"
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
