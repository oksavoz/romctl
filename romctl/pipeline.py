import logging
import pathlib

import numpy as np
import pysindy as ps
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from romctl.config import validate_config
from romctl.factory import DatasetFactory
from romctl.metrics import (
    build_metrics,
    extract_optimizer_histories,
    forecast_mse,
    save_metrics,
    trapping_metrics,
)
from romctl.pod import build_reduction
from romctl.sindy import fit_model, simulate_model
from romctl.snapshot import snapshot_matrix_to_states, states_to_snapshot_matrix
from romctl.visuals import save_artifacts

log = logging.getLogger(__name__)


def run_pipeline(cfg: DictConfig):
    run_dir = pathlib.Path(HydraConfig.get().runtime.output_dir)
    # Save the fully-resolved config for this job (base config + sweep overrides),
    # independent of Hydra's output_subdir setting (which we disable, so Hydra's
    # own .hydra/config.yaml is never written).
    config_path = run_dir / "config.yaml"
    OmegaConf.save(cfg, config_path)
    config_path.chmod(0o444)  # read-only: guard against accidental edits post-run
    try:
        _run_pipeline(cfg, run_dir)
    except Exception as e:
        save_metrics(
            _with_job_info({"status": "failed", "error": str(e)}), run_dir / "metrics.json"
        )
        raise


def _with_job_info(metrics: dict) -> dict:
    # Record which sweep job this was and its overrides, so summarize_sweep.py can
    # correlate job dirs with parameter combinations without diffing config.yaml.
    job = HydraConfig.get().job
    metrics["job_num"] = job.get("num", None)
    metrics["overrides"] = job.get("override_dirname", "")
    return metrics


def _run_pipeline(cfg: DictConfig, run_dir: pathlib.Path):
    validate_config(cfg)
    data = DatasetFactory(cfg.data).build()
    train, test = data.train, data.test

    if cfg.sindy.use_control and any(tr.u is None or tr.u_fn is None for tr in train + test):
        raise ValueError(
            "sindy.use_control=true but the data source produced no control input; both u "
            "(for fitting) and u_fn (for integration) are needed (see romctl/systems/base.py)"
        )

    # One basis for all training trajectories, from their stacked snapshots.
    X_train = [states_to_snapshot_matrix(tr.states) for tr in train]
    reduction = build_reduction(np.hstack(X_train), cfg.reduction)
    log.debug("Reduction: %s", reduction.info)

    A_train = [reduction.encode(X).T for X in X_train]  # pysindy wants (n_samples, n_features)

    log.debug(
        "Fitting model on %d trajectories, %d samples in %d latent dims...",
        len(A_train),
        sum(A.shape[0] for A in A_train),
        A_train[0].shape[1],
    )
    model = fit_model(
        A_train,
        t=[tr.t for tr in train],
        cfg=cfg.sindy,
        u=[tr.u for tr in train] if cfg.sindy.use_control else None,
    )

    log.debug(
        "Forecasting %d test trajectories from t=%g to t=%g...",
        len(test),
        test[0].t[0],
        test[0].t[-1],
    )
    states_pred, mses, runs = [], [], []
    for tr in test:
        x0 = reduction.encode(states_to_snapshot_matrix(tr.states[:1])).T[0]
        A_pred, run = simulate_model(model, x0, t=tr.t, cfg=cfg.sindy, u_fn=tr.u_fn)
        pred = snapshot_matrix_to_states(reduction.decode(A_pred.T), tr.state_shape)
        states_pred.append(pred)
        mses.append(forecast_mse(tr.states, pred))
        runs.append(run)

    log.debug("Computing metrics...")
    # Averaged over test trajectories. A failed integration ends early and shortens
    # every curve to its length; integration_success then reports the failure.
    n_steps = min(len(m) for m in mses)
    mse = np.mean([m[:n_steps] for m in mses], axis=0)
    extra = {
        "reduction": reduction.info,
        "use_control": bool(cfg.sindy.use_control),
        "n_train_trajectories": len(train),
        "n_test_trajectories": len(test),
        "held_out": data.held_out,
        "final_mse_per_trajectory": [float(m[-1]) for m in mses],
    }
    metrics = build_metrics(mse, _combine_runs(runs), model, extra=extra)

    histories = None
    if isinstance(model.optimizer, ps.TrappingSR3):
        histories = extract_optimizer_histories(model)
        metrics.update(trapping_metrics(histories))

    save_metrics(_with_job_info(metrics), run_dir / "metrics.json")

    log.debug("Saving artifacts to %s...", run_dir)
    # The animation shows the first test trajectory.
    save_artifacts(run_dir, cfg.outputs, mse, test[0].states, states_pred[0], histories)


def _combine_runs(runs: list[dict]) -> dict:
    """Integration stats summed over test trajectories; success only if all succeeded."""
    return {
        "integration_cpu_time_s": sum(r["integration_cpu_time_s"] for r in runs),
        "integration_nfev": sum(r["integration_nfev"] for r in runs),
        "integration_status": next(
            (r["integration_status"] for r in runs if r["integration_status"] != 0), 0
        ),
        "integration_success": all(r["integration_success"] for r in runs),
        "integration_n_failed": sum(not r["integration_success"] for r in runs),
    }
