import json
import pathlib

import numpy as np
import pysindy as ps


def extract_optimizer_histories(model: ps.SINDy) -> dict:
    opt = model.optimizer
    return {
        "m_history": opt.m_history_,
        "PWeigs_history": opt.PWeigs_history_,
        "objective_history": opt.objective_history,
    }


def extract_model_complexity(model: ps.SINDy) -> int:
    return int(model.complexity)


def extract_fitted_model(model: ps.SINDy) -> dict:
    return {
        "equations": model.equations(),
        "feature_names": model.get_feature_names(),
        "coefficients": model.coefficients().tolist(),
    }


def compute_mse(fields_true: np.ndarray, fields_pred: np.ndarray) -> np.ndarray:
    T = min(fields_true.shape[0], fields_pred.shape[0])
    diff = fields_true[:T] - fields_pred[:T]
    return np.mean(diff**2, axis=(1, 2, 3))


def compute_metrics(mse: np.ndarray, histories: dict, int_metrics: dict, model: ps.SINDy) -> dict:
    return {
        "status": "completed",
        "mse": [float(v) for v in mse],
        "mean_mse": float(np.mean(mse)),
        "objective_final": float(histories["objective_history"][-1]),
        "objective_history": [float(v) for v in histories["objective_history"]],
        "n_iters": int(len(histories["objective_history"])),
        "PWeigs_final_min": float(np.min(histories["PWeigs_history"][-1])),
        "model_complexity": extract_model_complexity(model),
        "model": extract_fitted_model(model),
        **int_metrics,
    }


def save_metrics(metrics: dict, path: pathlib.Path) -> None:
    with open(path, "w") as f:
        json.dump(metrics, f)
