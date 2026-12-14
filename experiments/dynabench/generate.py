"""
Generate the KS dataset for the Dynabench comparison and cache it as .npz.

    uv run python experiments/dynabench/generate.py --L 16
    uv run python experiments/dynabench/generate.py --L 22 --n-train 1000 --workers 4
    uv run python experiments/dynabench/generate.py --system hks --L 22 --ax 10 --ay 5 \
        --t-end 500 --workers 4            # -> cache/hks_L22_10x5.npz

--system ks is periodic KS (KuramotoSivashinsky2D); --system hks is KS with the instability
confined to an ax x ay ellipse (HeterogeneousKS2D), which breaks the domain's symmetries.

Three splits, each from its own seed stream (`np.random.default_rng([seed, stream, i])`, the
scheme romctl.factory.DatasetFactory uses), so:
- every split is independent of the others' sizes, and
- the first n training trajectories are the same for every n_train >= n (data-efficiency runs
  take prefixes of one cache).

    stream 0  train   (n_train)
    stream 1  test    (n_test)
    stream 2  val     (n_val; early stopping for the networks, hyperparameters for SINDy)

Each trajectory is integrated from t = 0 and saved over [t_start, t_end] at spacing dt (the
transient from the smooth initial condition is dropped). States are stored as float32,
shape (n, T, n_obs, n_obs). Data generation is CPU-bound (numpy FFTs), one trajectory per task.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

# numpy's FFT is single-threaded, but guard BLAS against oversubscription in the workers
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from romctl.systems import HeterogeneousKS2D, KuramotoSivashinsky2D  # noqa: E402

SYSTEMS = {"ks": KuramotoSivashinsky2D, "hks": HeterogeneousKS2D}

HERE = pathlib.Path(__file__).resolve().parent
STREAMS = {"train": 0, "test": 1, "val": 2}


def solver_kwargs(args) -> dict:
    extra = {}
    if args.system == "hks":
        extra = dict(ax=args.ax, ay=args.ay, wall=args.wall, a_in=1.0, a_out=args.a_out)
    return dict(
        **extra,
        L=args.L,
        n_grid=args.n_grid,
        n_obs=args.n_obs,
        dt=args.dt,
        dt_sim=args.dt_sim,
        t0=0.0,
        t_end=args.t_end,
        ic_amplitude=args.ic_amplitude,
        ic_kmax=args.ic_kmax,
    )


def one(system: str, kw: dict, seed: int, stream: int, i: int, t_start: float) -> np.ndarray:
    sys = SYSTEMS[system](**kw)
    tr = sys.generate(sys.sample_initial_state(np.random.default_rng([seed, stream, i])))
    keep = tr.t >= t_start - 1e-9
    return tr.states[keep, 0].astype(np.float32)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--system", choices=sorted(SYSTEMS), default="ks")
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--ax", type=float, default=10.0, help="hks: ellipse semi-axis in x")
    p.add_argument("--ay", type=float, default=5.0, help="hks: ellipse semi-axis in y")
    p.add_argument("--wall", type=float, default=1.0, help="hks: width of the a(x) transition")
    p.add_argument("--a-out", type=float, default=-1.0, help="hks: a outside the ellipse")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-val", type=int, default=50)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--t-start", type=float, default=100.0)
    p.add_argument("--t-end", type=float, default=300.0)
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--dt-sim", type=float, default=0.05)
    p.add_argument("--n-grid", type=int, default=64)
    p.add_argument("--n-obs", type=int, default=32)
    p.add_argument("--ic-amplitude", type=float, default=0.1)
    p.add_argument("--ic-kmax", type=float, default=4.0)
    p.add_argument("--workers", type=int, default=4, help="one per physical core")
    p.add_argument("--out", type=pathlib.Path, default=None)
    args = p.parse_args()

    name = f"ks_L{args.L:g}"
    if args.system == "hks":
        name = f"hks_L{args.L:g}_{args.ax:g}x{args.ay:g}"
    out = args.out or HERE / "cache" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = solver_kwargs(args)
    sizes = {"train": args.n_train, "val": args.n_val, "test": args.n_test}

    tasks = [(split, i) for split, n in sizes.items() for i in range(n)]
    print(f"Generating {len(tasks)} trajectories (L={args.L:g}) on {args.workers} workers -> {out}")
    t0 = time.time()
    results = Parallel(n_jobs=args.workers, verbose=5)(
        delayed(one)(args.system, kw, args.seed, STREAMS[split], i, args.t_start)
        for split, i in tasks
    )
    elapsed = time.time() - t0

    arrays, k = {}, 0
    for split, n in sizes.items():
        arrays[split] = np.stack(results[k : k + n]) if n else np.empty((0,), np.float32)
        k += n
    n_t = arrays["train"].shape[1]
    t = args.t_start + args.dt * np.arange(n_t)

    meta = {
        "system": args.system,
        "solver": kw,
        "t_start": args.t_start,
        "seed": args.seed,
        "streams": STREAMS,
        "sizes": sizes,
        "generate_seconds": elapsed,
        "workers": args.workers,
        "git_commit": git_commit(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    np.savez(out, t=t, meta=json.dumps(meta), **arrays)
    gb = sum(a.nbytes for a in arrays.values()) / 1e9
    print(
        f"Wrote {out}: {gb:.2f} GB, {elapsed:.0f} s, shapes "
        + ", ".join(f"{s}={a.shape}" for s, a in arrays.items())
    )


if __name__ == "__main__":
    main()
