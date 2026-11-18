import json
import pathlib
from typing import Optional

import numpy as np
import pysindy as ps


def extract_optimizer_histories(model: ps.SINDy) -> dict:
    opt = model.optimizer
    return {
        "m_history": opt.m_history_,
        "PWeigs_history": opt.PWeigs_history_,
        "objective_history": opt.objective_history,
    }


def extract_fitted_model(model: ps.SINDy) -> dict:
    return {
        "equations": model.equations(),
        "feature_names": model.get_feature_names(),
        "coefficients": model.coefficients().tolist(),
    }


def forecast_mse(states_true: np.ndarray, states_pred: np.ndarray) -> np.ndarray:
    """
    Mean squared error per timestep between two state time series of shape
    (T, *state_shape), averaged over every non-time axis.
    """
    T = min(states_true.shape[0], states_pred.shape[0])
    diff = states_true[:T] - states_pred[:T]
    return np.mean(diff**2, axis=tuple(range(1, diff.ndim)))


def build_metrics(
    mse: np.ndarray,
    int_metrics: dict,
    model: ps.SINDy,
    extra: Optional[dict] = None,
) -> dict:
    """
    Assemble the metrics dict written to metrics.json. Optimizer-specific
    diagnostics are merged in separately (see `trapping_metrics`), since only
    TrappingSR3 records convergence histories.
    """
    metrics = {
        "status": "completed",
        "mse": [float(v) for v in mse],
        "mean_mse": float(np.mean(mse)),
        "final_mse": float(mse[-1]) if len(mse) else None,
        "model_complexity": int(model.complexity),
        "model": extract_fitted_model(model),
        **int_metrics,
    }
    if extra:
        metrics.update(extra)
    return metrics


def trapping_metrics(histories: dict) -> dict:
    """TrappingSR3-only convergence diagnostics, keyed as summarize_sweep.py expects."""
    objective = histories["objective_history"]
    return {
        "objective_final": float(objective[-1]),
        "objective_history": [float(v) for v in objective],
        "n_iters": int(len(objective)),
        "PWeigs_final_min": float(np.min(histories["PWeigs_history"][-1])),
    }


def save_metrics(metrics: dict, path: pathlib.Path) -> None:
    with open(path, "w") as f:
        json.dump(metrics, f)
