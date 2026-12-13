"""
Sparsity vs forecast skill for continuous-time quadratic SINDy on KS: optimizers x bases.

    uv run python experiments/dynabench/run_sparse.py --basis fourier --ranks 36 68 108
    uv run python experiments/dynabench/run_sparse.py --basis pod --ranks 68 --methods stlsq_rel

For each basis (POD, or the energy-ranked real Fourier basis of bases.py; Fourier ranks
are snapped to whole symmetry orbits) and rank, fits every method over its parameter grid
on the same Gram matrix and scores each fit on the validation windows (mean VPT, step-1
median, divergences), as run_sindy.py does for STLSQ. Methods:

  dense           least squares on the whole library (STLSQ, threshold 0)
  stlsq           STLSQ, absolute threshold (run_sindy.py's scan)
  stlsq_rel       STLSQ, threshold relative to each target's std
  sr3_l0, sr3_l1  SR3 relax-and-split, relative threshold, unbiased refit
  ens_sr3         bagged SR3-L0 over trajectory groups, inclusion >= 0.6, refit
  masked          (Fourier) least squares on the translation/inversion selection-rule support
  masked_stlsq    (Fourier) STLSQ started from that support, relative threshold

--block fits the masked methods from per-equation Gram blocks on the support only
(sindy_opt.BlockGram), which reaches ranks where the full library's Gram matrix would not
fit; --grid METHOD=t1,t2 overrides a method's thresholds.

The whole scan goes to results/sparse_<basis>_r<r>_<tag>.json. With --test, the best fit of
each method by validation mean VPT (ties: lower step-1 median), and the sparsest fit of each
method whose validation mean VPT is within --tolerance of the best fit of any method at
that rank, are scored on the test windows as `sparse-<basis>-<method>` results.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

try:
    from . import data as D
    from . import evaluate as E
    from . import sindy_opt as O
    from .bases import FourierBasis, triad_mask
    from .run_sindy import (
        CHECKPOINTS,
        Library,
        PODBasis,
        QuadraticRHS,
        make_forecast,
        stlsq,
        substeps,
        val_score,
    )
except ImportError:
    import data as D
    import evaluate as E
    import sindy_opt as O
    from bases import FourierBasis, triad_mask
    from run_sindy import (
        CHECKPOINTS,
        Library,
        PODBasis,
        QuadraticRHS,
        make_forecast,
        stlsq,
        substeps,
        val_score,
    )

GRIDS = {
    "dense": [0.0],
    "stlsq": [0.001, 0.003, 0.01, 0.03],
    "stlsq_rel": [0.003, 0.01, 0.03, 0.1, 0.3],
    "sr3_l0": [0.003, 0.01, 0.03, 0.1, 0.3],
    "sr3_l1": [0.001, 0.003, 0.01, 0.03, 0.1],
    "ens_sr3": [0.01, 0.03, 0.1],
    "masked": [0.0],
    "masked_stlsq": [0.01, 0.03, 0.1, 0.3],
}
FOURIER_ONLY = {"masked", "masked_stlsq"}


def thinned_pairs(latent: list[np.ndarray], dt: float, max_samples: int):
    """Per-trajectory (x, x_dot), x_dot by 2nd-order differences, every k-th sample kept."""
    total = sum(a.shape[0] for a in latent)
    k = max(1, int(np.ceil(total / max_samples)))
    xs = [a[::k] for a in latent]
    ys = [np.gradient(a, dt, axis=0, edge_order=2)[::k] for a in latent]
    return xs, ys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--basis", choices=["pod", "fourier"], default="fourier")
    p.add_argument("--ranks", type=int, nargs="+", default=[36, 68, 108])
    p.add_argument("--methods", nargs="+", default=list(GRIDS))
    p.add_argument("--int-dt", type=float, default=0.05)
    p.add_argument("--max-samples", type=int, default=200_000)
    p.add_argument("--groups", type=int, default=10, help="trajectory groups for bagging")
    p.add_argument("--bags", type=int, default=20)
    p.add_argument("--test", action="store_true", help="score selected fits on the test set")
    p.add_argument("--tolerance", type=float, default=0.05, help="relative VPT tolerance")
    p.add_argument("--tag", default="")
    p.add_argument(
        "--block",
        action="store_true",
        help="Fourier, masked methods only, per-equation Gram blocks (high ranks)",
    )
    p.add_argument("--grid", nargs="*", default=[], help="override a grid: METHOD=thr1,thr2,...")
    args = p.parse_args()

    data = D.load(args.L, n_train=args.n_train, keep_fine=True)
    fine = data.fine["train"]
    snaps = fine.reshape(-1, *fine.shape[2:])
    t0 = time.perf_counter()
    basis = FourierBasis(snaps) if args.basis == "fourier" else PODBasis(snaps)
    basis_seconds = time.perf_counter() - t0
    del snaps
    ranks = args.ranks
    if args.basis == "fourier":
        orb = basis.orbit_ranks()
        ranks = [int(orb[np.argmin(np.abs(orb - r))]) for r in ranks]
    methods = [m for m in args.methods if args.basis == "fourier" or m not in FOURIER_ONLY]
    if args.block:
        if args.basis != "fourier":
            raise SystemExit("--block needs --basis fourier")
        methods = [m for m in methods if m in FOURIER_ONLY]
    for g in args.grid:
        m, v = g.split("=")
        GRIDS[m] = [float(t) for t in v.split(",")]
    tag = f"L{args.L:g}_dt{data.frame_dt:g}_n{data.n_train}" + (f"_{args.tag}" if args.tag else "")
    print(f"basis {args.basis} ({basis_seconds:.0f}s), ranks {ranks}, methods {methods}")

    for r in ranks:
        red = basis.truncate(r)
        lib = Library(r)
        xs, ys = thinned_pairs([red.encode(tr) for tr in fine], data.dt, args.max_samples)
        mask = triad_mask(red.kvec, red.parity, lib.I, lib.J) if args.basis == "fourier" else None
        t0 = time.perf_counter()
        if args.block:
            gg, gram = None, O.BlockGram(lib, mask, xs, ys)
        else:
            n_groups = args.groups if "ens_sr3" in methods else 1
            gg = O.GroupedGram(lib, xs, ys, n_groups)
            gram = gg.total
        gram_seconds = time.perf_counter() - t0
        print(
            f"[r={r}] energy {red.energy_fraction:.4f}, {gram.n} samples, "
            f"{'block Gram' if args.block else f'Gram {lib.n_features}^2'} in {gram_seconds:.0f}s"
            + (f", mask {int(mask.sum())} terms" if mask is not None else ""),
            flush=True,
        )

        def fit(method, thr):
            if method == "dense":
                return stlsq(gram, 0.0, 0.05)
            if method == "stlsq":
                return stlsq(gram, thr, 0.05)
            if method == "stlsq_rel":
                return O.stlsq_rel(gram, thr)
            if method == "sr3_l0":
                return O.sr3(gram, thr, reg="l0")
            if method == "sr3_l1":
                return O.sr3(gram, thr, reg="l1")
            if method == "ens_sr3":
                Xi, _ = O.ensemble(
                    gg, lambda g: O.sr3(g, thr, reg="l0", unbias=False), n_bags=args.bags
                )
                return Xi
            if method == "masked":
                return gram.fit(0.0) if args.block else O.refit(gram, mask)
            if method == "masked_stlsq":
                return gram.fit(thr) if args.block else O.stlsq_masked(gram, mask, thr)
            raise ValueError(method)

        scan, fits = [], {}
        for method in methods:
            for thr in GRIDS[method]:
                t0 = time.perf_counter()
                Xi = fit(method, thr)
                fit_seconds = time.perf_counter() - t0
                f = QuadraticRHS(lib, Xi)
                t0 = time.perf_counter()
                v = val_score(make_forecast(f, red, data.frame_dt, False, args.int_dt), data)
                row = {
                    "method": method,
                    "threshold": thr,
                    "n_active": int(np.count_nonzero(Xi)),
                    "r2_in_sample": gram.r2(Xi),
                    "fit_seconds": fit_seconds,
                    "val_seconds": time.perf_counter() - t0,
                    **v,
                }
                if mask is not None:
                    tot = (Xi**2).sum()
                    row["mass_in_mask"] = float((Xi[mask] ** 2).sum() / tot) if tot else None
                    row["n_outside_mask"] = int(np.count_nonzero(Xi[~mask]))
                scan.append(row)
                fits[(method, thr)] = Xi
                print(f"[r={r}] {json.dumps(row)}", flush=True)

        out = {
            "basis": args.basis,
            "rank": r,
            "energy_fraction": red.energy_fraction,
            "n_train": data.n_train,
            "n_fit_samples": int(gram.n),
            "gram_seconds": gram_seconds,
            "basis_seconds": basis_seconds,
            "n_features": lib.n_features,
            "mask_terms": int(mask.sum()) if mask is not None else None,
            "scan": scan,
        }
        name = f"sparse_{args.basis}_r{r}_{tag}"
        (E.RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1))

        if not args.test:
            continue

        def key(row):
            return (-row["val_vpt_mean"], row["val_step1_median"])

        best_any = min(scan, key=key)["val_vpt_mean"]
        chosen = {}
        for method in methods:
            rows = [s for s in scan if s["method"] == method]
            chosen[(method, "best")] = min(rows, key=key)
            ok = [s for s in rows if s["val_vpt_mean"] >= (1 - args.tolerance) * best_any]
            if ok:
                chosen[(method, "sparse")] = min(ok, key=lambda s: s["n_active"])
        done = set()
        for (method, how), row in chosen.items():
            if (method, row["threshold"]) in done:
                continue
            done.add((method, row["threshold"]))
            Xi = fits[(method, row["threshold"])]
            f = QuadraticRHS(lib, Xi)
            model = f"sparse-{args.basis}-{method.replace('_', '-')}"
            rname = f"{model}_r{r}_thr{row['threshold']:g}_{tag}"
            record = {
                "model": model,
                "basis": args.basis,
                "method": method,
                "selected_as": how,
                "n_train": data.n_train,
                "rank": r,
                "energy_fraction": red.energy_fraction,
                "threshold": row["threshold"],
                "int_dt": args.int_dt,
                "rk4_substeps_per_frame": substeps(f.linear, data.frame_dt, args.int_dt),
                "n_fit_samples": int(gram.n),
                "n_active_terms": row["n_active"],
                "n_params": row["n_active"],
                "fit_seconds": basis_seconds + gram_seconds + row["fit_seconds"],
                "fit_device": "cpu",
                "r2_in_sample": row["r2_in_sample"],
                "val": {k: v for k, v in row.items() if k.startswith("val_")},
            }
            CHECKPOINTS.mkdir(exist_ok=True)
            np.savez_compressed(
                CHECKPOINTS / f"{rname}.npz",
                Xi=Xi,
                modes=red.U,
                scale=red.scale,
                mean=red.mean,
                feature_names=np.array(lib.names()),
            )
            E.evaluate(
                rname, make_forecast(f, red, data.frame_dt, False, args.int_dt), data, 1, record
            )


if __name__ == "__main__":
    main()
