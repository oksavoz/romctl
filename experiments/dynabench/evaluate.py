"""
One evaluator for every model: closed-loop rollouts on fixed test windows, scored in
normalized units, written to results/ in one schema.

    uv run python experiments/dynabench/evaluate.py --L 16      # baselines only

A model is a *forecast function*:

    forecast(history: np.ndarray (B, H, ny, nx)) -> np.ndarray (B, R, ny, nx)

given the H most recent true frames (oldest first) and returning the next R frames from its
own closed-loop rollout (Dynabench eq. 10). How it rolls out is its own business: the
networks feed predictions back into the lookback buffer; SINDy integrates in latent space.

Results
-------
results/<name>.json  summary: config, MSE per step (mean, median, quartiles), divergences,
                     valid prediction time, timing, provenance
results/<name>.npz   mse: (W, R) per-window, per-step MSE, for any later statistic

A window "diverges" if its MSE is non-finite or exceeds DIVERGED (Dynabench's 10). Medians
treat divergent windows as +inf; means are over all windows and are inf if any is
non-finite, so they are also reported over finite windows only.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time
from typing import Callable

import numpy as np

try:
    from . import data as D
except ImportError:  # run as a script
    import data as D

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"

DIVERGED = 10.0  # MSE above this counts as a diverged rollout (Dynabench, Table 5)
VPT_THRESHOLD = 0.5  # "unusable" forecast (Dynabench §4.3): half the data std, squared-ish

Forecast = Callable[[np.ndarray], np.ndarray]


def rollout_mse(
    forecast: Forecast,
    frames: np.ndarray,
    windows: np.ndarray,
    H: int,
    R: int = D.R,
    batch: int = 256,
) -> tuple[np.ndarray, float]:
    """
    Per-window, per-step MSE (W, R) of `forecast` on `windows` of `frames`, and the
    wall-clock seconds spent inside `forecast`.
    """
    if H > D.H_MAX:
        raise ValueError(f"H={H} exceeds H_MAX={D.H_MAX}")
    out = np.empty((len(windows), R))
    seconds = 0.0
    for b in range(0, len(windows), batch):
        w = D.gather(frames, windows[b : b + batch], D.H_MAX + R)
        hist, target = w[:, D.H_MAX - H : D.H_MAX], w[:, D.H_MAX : D.H_MAX + R]
        t0 = time.perf_counter()
        pred = forecast(hist)
        seconds += time.perf_counter() - t0
        if pred.shape != target.shape:
            raise ValueError(f"forecast returned {pred.shape}, expected {target.shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            out[b : b + batch] = np.mean((pred.astype(np.float64) - target) ** 2, axis=(2, 3))
    return out, seconds


def summarize(mse: np.ndarray, frame_dt: float) -> dict:
    """Summary statistics of a (W, R) per-window MSE array."""
    bad = ~np.isfinite(mse) | (mse > DIVERGED)
    m = np.where(np.isfinite(mse), mse, np.inf)
    finite_rows = np.isfinite(mse).all(axis=1)
    q25, q50, q75 = np.quantile(m, [0.25, 0.5, 0.75], axis=0)

    # Valid prediction time: steps before the window's MSE first exceeds the threshold
    over = m > VPT_THRESHOLD
    first = np.where(over.any(axis=1), over.argmax(axis=1), m.shape[1])
    vpt = first * frame_dt

    with np.errstate(over="ignore", invalid="ignore"):
        mean_all = m.mean(axis=0)
    return {
        "n_windows": int(m.shape[0]),
        "mse_mean": mean_all.tolist(),
        "mse_mean_finite": m[finite_rows].mean(axis=0).tolist() if finite_rows.any() else None,
        "mse_median": q50.tolist(),
        "mse_q25": q25.tolist(),
        "mse_q75": q75.tolist(),
        "mse_step1_median": float(q50[0]),
        "mse_stepR_median": float(q50[-1]),
        "mse_step1_mean": float(mean_all[0]),
        "mse_stepR_mean": float(mean_all[-1]),
        "n_diverged": int(bad.any(axis=1).sum()),
        "vpt_threshold": VPT_THRESHOLD,
        "vpt_median": float(np.median(vpt)),
        "vpt_mean": float(np.mean(vpt)),
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return "unknown"


def provenance() -> dict:
    p = {"git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch

        p.update(
            torch=torch.__version__,
            torch_cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
        q = "--query-gpu=driver_version,name"
        p["gpu"] = subprocess.check_output(
            ["nvidia-smi", q, "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        pass
    p["cpu"] = _cpu_name()
    return p


def _cpu_name() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def save_result(name: str, record: dict, mse: np.ndarray) -> pathlib.Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    record = {"name": name, **record, "provenance": provenance()}
    path.write_text(json.dumps(record, indent=1))
    np.savez_compressed(RESULTS / f"{name}.npz", mse=mse.astype(np.float32))
    return path


def evaluate(
    name: str,
    forecast: Forecast,
    data: D.KSData,
    H: int,
    record: dict,
    window_stride: int = 8,
) -> dict:
    """Score `forecast` on the test windows and save the result under `name`."""
    windows = D.window_starts(data.test.shape[0], data.test.shape[1], window_stride)
    mse, seconds = rollout_mse(forecast, data.test, windows, H)
    summary = summarize(mse, data.frame_dt)
    rec = {
        **record,
        "H": H,
        "R": D.R,
        "data": data.info(),
        "window_stride": window_stride,
        "rollout_seconds_total": seconds,
        "rollout_seconds_per_window": seconds / len(windows),
        **summary,
    }
    path = save_result(name, rec, mse)
    print(
        f"{name}: step1 median {summary['mse_step1_median']:.3g}, "
        f"step{D.R} median {summary['mse_stepR_median']:.3g} "
        f"(mean {summary['mse_stepR_mean']:.3g}), diverged {summary['n_diverged']}, "
        f"VPT median {summary['vpt_median']:.3g} -> {path.name}"
    )
    return rec


# -- baselines ----------------------------------------------------------------------------


def persistence(history: np.ndarray) -> np.ndarray:
    return np.repeat(history[:, -1:], D.R, axis=1)


def climatology(history: np.ndarray) -> np.ndarray:
    return np.zeros((history.shape[0], D.R, *history.shape[2:]), history.dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    args = p.parse_args()

    data = D.load(args.L, frame_dt=args.frame_dt, name=args.data)
    tag = f"{data.tag}_dt{args.frame_dt:g}"
    rec = {"model": "persistence", "n_train": 0, "n_params": 0, "fit_seconds": 0.0}
    evaluate(f"persistence_{tag}", persistence, data, H=1, record=rec)
    rec = {"model": "climatology", "n_train": 0, "n_params": 0, "fit_seconds": 0.0}
    evaluate(f"climatology_{tag}", climatology, data, H=1, record=rec)


if __name__ == "__main__":
    main()
