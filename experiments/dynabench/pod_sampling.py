"""
Are the POD coordinates SINDy fits in determined by the system, or by the training sample?

    uv run python experiments/dynabench/pod_sampling.py --L 22 --sizes 20 100 500

For each size k, POD (romctl.pod, as run_sindy.py builds it) of training trajectories
[0, k) and of the disjoint [k, 2k). Per rank r, reports:

  mode overlap      |<u_i, v_i>| between the i-th modes of the two bases (1 = same mode)
  best match        max_j |<u_i, v_j>| over the first r modes of the other basis
  subspace angles   principal angles between the two rank-r subspaces (0 = same subspace)
  energy ratio      lambda_{i+1} / lambda_i of consecutive POD energies (near 1 = no gap)

Same subspace with unrelated modes means the individual POD coordinates are fixed by
sampling noise. Then so are the coefficients of any model fitted in them, and a sparse model
in POD coordinates can only exist if it is invariant to those rotations. Writes
results/pod_sampling_L{L}.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import scipy.linalg

try:
    from . import data as D
    from .run_sindy import PODBasis
except ImportError:  # run as a script
    import data as D
    from run_sindy import PODBasis


def quantiles(x: np.ndarray) -> dict:
    return {
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "max": float(x.max()),
    }


def compare(a: PODBasis, b: PODBasis, r: int) -> dict:
    Ua, Ub = a.modes[:, :r], b.modes[:, :r]
    overlap = np.abs(Ua.T @ Ub)
    angles = np.degrees(scipy.linalg.subspace_angles(Ua, Ub))
    ratio = a.energy[1 : r + 1] / a.energy[:r]
    return {
        "mode_overlap": quantiles(np.diag(overlap)),
        "best_match": quantiles(overlap.max(axis=1)),
        "subspace_angle_deg": {"median": float(np.median(angles)), "max": float(angles.max())},
        "energy_ratio": quantiles(ratio),
        "energy_fraction": a.truncate(r).energy_fraction,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=22.0)
    p.add_argument("--sizes", type=int, nargs="+", default=[20, 100, 500])
    p.add_argument("--ranks", type=int, nargs="+", default=[34, 68, 110])
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    args = p.parse_args()

    data = D.load(args.L, n_train=2 * max(args.sizes), keep_fine=True, name=args.data)
    fine = data.fine["train"]
    out = {"dataset": data.name, "L": data.L, "dt": data.dt, "ranks": args.ranks, "sizes": {}}
    for k in args.sizes:
        a, b = (
            PODBasis(fine[s].reshape(-1, *fine.shape[2:]), rank=max(args.ranks))
            for s in (slice(0, k), slice(k, 2 * k))
        )
        out["sizes"][k] = {r: compare(a, b, r) for r in args.ranks}
        for r, c in out["sizes"][k].items():
            ang = c["subspace_angle_deg"]
            print(
                f"k={k} r={r}: mode overlap median {c['mode_overlap']['median']:.2f}, "
                f"best match median {c['best_match']['median']:.2f}, subspace angle median "
                f"{ang['median']:.1f} / max {ang['max']:.1f} deg, "
                f"energy ratio median {c['energy_ratio']['median']:.3f}",
                flush=True,
            )
    path = D.HERE / "results" / f"pod_sampling_{data.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
