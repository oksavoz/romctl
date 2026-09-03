import logging
import pathlib

import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from rom.dynabench_io import get_dynabench_iterator, load_simulation_sample
from rom.metrics import compute_metrics, compute_mse, extract_optimizer_histories, save_metrics
from rom.pod import compute_pod, reconstruct_from_pod
from rom.sindy import fit_model, simulate_model
from rom.snapshot import fields_to_snapshot_matrix, snapshot_matrix_to_fields
from rom.visuals import animate_comparison, plot_mse, plot_optimizer_histories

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
    data_cfg = cfg.data
    iterator = get_dynabench_iterator(data_cfg)

    dataset_length = len(iterator)
    log.debug("Dataset length: %d", dataset_length)
    assert dataset_length > 0, "Error: The dataset is empty or could not be loaded!"

    log.debug("Loading sample %d from dataset...", data_cfg.sample_index)
    fields_data = load_simulation_sample(iterator, data_cfg.sample_index)
    log.debug("Data shape: %s", fields_data.shape)

    T, C, ny, nx = fields_data.shape

    X_orig = fields_to_snapshot_matrix(fields_data)
    log.debug("Reshaped data to (n_state, T): %s", X_orig.shape)

    mean_state = np.mean(X_orig, axis=1)
    X_centered = X_orig - mean_state[:, None]

    pod_result = compute_pod(X_centered, rank=None, energy_fraction=0.8)
    log.debug(
        "POD rank: %d, captured energy fraction: %.4f", pod_result.r, pod_result.energy_fraction
    )

    dt = float(getattr(iterator, "dt", 1.0))
    # log.debug("Time step dt: %f", dt)

    log.debug("Fitting model...")
    # PySINDy expects shape (n_samples, n_features), so transpose POD coefficients
    A_true = pod_result.A.T

    model = fit_model(A_true, t=dt, cfg=cfg.sindy)

    log.debug("Integrating model forward in time...")
    t_eval = np.arange(T, dtype=float) * dt
    A_pred, int_metrics = simulate_model(model, A_true[0], t=t_eval, cfg=cfg.sindy)

    # log.debug("Projecting back onto real space...")
    # Transpose A_pred back to (r, T) for reconstruction
    X_pred = reconstruct_from_pod(pod_result.U, A_pred.T, mean_state=mean_state)
    fields_pred = snapshot_matrix_to_fields(X_pred, T, C, ny, nx)
    log.debug("Reconstructed field shape: %s", fields_pred.shape)

    log.debug("Saving artifacts to %s...", run_dir)

    log.debug("Computing metrics...")
    histories = extract_optimizer_histories(model)
    mse = compute_mse(fields_data, fields_pred)
    metrics = compute_metrics(mse, histories, int_metrics, model)
    save_metrics(_with_job_info(metrics), run_dir / "metrics.json")

    outputs_cfg = cfg.outputs
    if outputs_cfg.save_plots:
        plot_optimizer_histories(histories, run_dir / "optimizer_histories.png")
        plot_mse(mse, run_dir / "forecast_mse.png")

    if outputs_cfg.format != "none":
        log.debug("Animating comparison...")
        ani = animate_comparison(fields_data, fields_pred, style=outputs_cfg.style)
        if outputs_cfg.format == "gif":
            ani.save(run_dir / "comparison.gif", writer="pillow", fps=15)
        else:
            ani.save(run_dir / "comparison.mp4", writer="ffmpeg", fps=15)
