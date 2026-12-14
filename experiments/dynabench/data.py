"""
Load the cached KS dataset (generate.py) as normalized frames, and cut evaluation windows.

Frames
------
The cache stores samples every `dt` (0.5). A *frame* is every `stride`-th sample, so the
frame spacing is `frame_dt = stride * dt` (Dynabench uses frame_dt = 1). One rollout step is
one frame. SINDy may also use the finer samples for derivatives (`KSData.fine`).

Normalization
-------------
u is divided by one scalar, the std of the *full* cached training split. The spatial mean is
removed by the solver, so for periodic KS the data mean is 0 and nothing is subtracted. The
heterogeneous system (generate.py --system hks) has a large static pattern, so there the
per-pixel mean of the full training split is subtracted first and the std is that of the
fluctuations. Using the full
split (rather than the n_train prefix) keeps the units identical across data-efficiency
runs; it leaks a single scalar, which is negligible. In these units:
    predicting 0 ("climatology")          -> MSE ~ 1
    two decorrelated fields (persistence)  -> MSE ~ 2

Windows
-------
A test window is H_MAX + R consecutive frames: H_MAX frames of history, then R targets.
Windows start every `window_stride` frames in every test trajectory. Models with a shorter
lookback H use the last H history frames of the same windows, so every model is scored on
identical targets.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "cache"

H_MAX = 8  # longest lookback of any model (Dynabench's H)
R = 16  # rollout length (Dynabench's R)


@dataclass
class KSData:
    name: str  # cache name, e.g. ks_L22 or hks_L22_10x5
    L: float
    dt: float  # sample spacing in the cache
    frame_dt: float  # frame spacing (one rollout step)
    std: float  # normalization scale (raw units)
    train: np.ndarray  # (n_train, T_f, ny, nx) normalized frames, float32
    val: np.ndarray  # (n_val, T_f, ny, nx)
    test: np.ndarray  # (n_test, T_f, ny, nx)
    meta: dict = field(repr=False)
    fine: dict = field(repr=False, default_factory=dict)  # split -> samples at dt (normalized)
    mean_field: np.ndarray | float = 0.0  # subtracted before scaling (raw units)

    @property
    def tag(self) -> str:
        """Result-name prefix: L<L> for periodic KS (the original names), else the cache name."""
        return f"L{self.L:g}" if self.name == f"ks_L{self.L:g}" else self.name

    @property
    def n_train(self) -> int:
        return self.train.shape[0]

    def info(self) -> dict:
        return {
            "dataset": self.name,
            "L": self.L,
            "dt": self.dt,
            "frame_dt": self.frame_dt,
            "norm_std": self.std,
            "n_train": self.n_train,
            "n_val": int(self.val.shape[0]),
            "n_test": int(self.test.shape[0]),
            "frames_per_traj": int(self.train.shape[1]),
            "cache_git_commit": self.meta.get("git_commit"),
        }


def dataset_name(L: float | None, name: str | None) -> str:
    """`--data NAME` if given, else the periodic KS cache for `--L`."""
    return name or f"ks_L{L:g}"


def cache_path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.npz"


def load(
    L: float | None = None,
    n_train: int | None = None,
    frame_dt: float = 1.0,
    keep_fine: bool = False,
    path: pathlib.Path | None = None,
    name: str | None = None,
) -> KSData:
    """
    Load a cache: `name` (e.g. hks_L22_10x5), else periodic KS with domain size L.
    `n_train` takes a prefix of the training split (None = all). `keep_fine` also returns
    the samples at the cache's own spacing.
    """
    name = dataset_name(L, name)
    path = path or cache_path(name)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        dt = float(meta["solver"]["dt"])
        raw = {s: z[s] for s in ("train", "val", "test")}
    L = float(meta["solver"]["L"])

    stride = int(round(frame_dt / dt))
    if stride < 1 or not np.isclose(stride * dt, frame_dt):
        raise ValueError(f"frame_dt={frame_dt} must be a multiple of the cache dt={dt}")

    mean_field = 0.0
    if meta.get("system", "ks") != "ks":
        mean_field = raw["train"].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        for a in raw.values():
            a -= mean_field  # in place: the training split can be several GB
    std = float(raw["train"].std(dtype=np.float64))
    if n_train is not None:
        if n_train > raw["train"].shape[0]:
            raise ValueError(f"n_train={n_train} > {raw['train'].shape[0]} cached")
        raw["train"] = raw["train"][:n_train]

    scale = np.float32(1.0 / std)
    frames = {s: np.ascontiguousarray(a[:, ::stride] * scale) for s, a in raw.items()}
    fine = {s: a * scale for s, a in raw.items()} if keep_fine else {}
    return KSData(
        name=name,
        L=L,
        dt=dt,
        frame_dt=frame_dt,
        std=std,
        meta=meta,
        fine=fine,
        mean_field=mean_field,
        **frames,
    )


def window_starts(n_traj: int, n_frames: int, stride: int = 8, length: int = H_MAX + R):
    """(W, 2) array of (trajectory, first frame) for every window, fixed for all models."""
    starts = np.arange(0, n_frames - length + 1, stride)
    return np.array([(i, s) for i in range(n_traj) for s in starts], dtype=np.int64)


def gather(frames: np.ndarray, windows: np.ndarray, length: int = H_MAX + R) -> np.ndarray:
    """(W, length, ny, nx) windows cut from (n_traj, T, ny, nx) frames."""
    idx = windows[:, 1:2] + np.arange(length)[None, :]
    return frames[windows[:, :1], idx]
