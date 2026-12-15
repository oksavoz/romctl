"""
Shared setup for the reduced-MHD tearing experiments (`romctl.systems.ReducedMHD2D`):
the reference plant, seed states, island time series, a process pool, and a cache for
long runs. Run the scripts from the repo root; see README.md.
"""

from __future__ import annotations

import json
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from romctl.systems.reduced_mhd import ReducedMHD2D  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = HERE / "cache"  # gitignored: trajectories and states, regenerated on demand
RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

# Reference plant. Lundquist number 1/eta = 333, Pm = 1. Resolution checked in
# physics.py (linear rate converged on 64 x 32; island evolution vs 256 x 128).
PLANT = dict(
    eta=3e-3,
    nu=3e-3,
    nx=128,
    ny=64,
    nx_obs=64,
    ny_obs=32,
    dt=5.0,
    dt_sim=0.05,
)
K_REF = 0.9  # fundamental wavenumber along the sheet; Delta' = 0.71


def plant(k: float = K_REF, **kw) -> ReducedMHD2D:
    args = dict(PLANT, Ly=2 * np.pi / k)
    args.update(kw)
    return ReducedMHD2D(**args)


def m1_seed(s: ReducedMHD2D, amp: float) -> np.ndarray:
    """psi1 = amp cos(k1 y), phi = 0: an island seed with O-point at y = 0 (amp > 0)."""
    x, y = s.grid()
    X, Y = np.meshgrid(x, y)
    return np.stack([0 * X, amp * np.cos(2 * np.pi / s.Ly * Y)])


def island_series(s: ReducedMHD2D, states: np.ndarray) -> dict[str, np.ndarray]:
    """Signed m = 1 flux, reconnected flux, island width and O-point y per sample."""
    isl = [s.island(st) for st in states]
    return {
        "a1": s.mode_amplitude(states),
        "dpsi": np.array([d["dpsi"] for d in isl]),
        "width": np.array([d["width"] for d in isl]),
        "y_O": np.array([d["y_O"] for d in isl]),
        "energy": s.energy(states).sum(-1),
    }


def pmap(fn: Callable, args: Iterable, workers: int = 10) -> list:
    """Map over a process pool (each job single-threaded)."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, args))


def save_json(name: str, obj) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=default))
