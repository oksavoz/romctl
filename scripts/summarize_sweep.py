"""Summarize a Hydra multirun sweep into a CSV of hyperparams vs metrics.

Usage
-----
    uv run python scripts/summarize_sweep.py <sweep_dir> [--output PATH] [--jobs 0,3,7]

`sweep_dir` is the root directory of a single Hydra multirun sweep, e.g.
`sweeps/2026-08-21_12-00-00/` when `scripts/run.py` was launched with `-m`
(multirun). Each immediate subdirectory of `sweep_dir` is one job (named by
Hydra job number, e.g. `0`, `1`, ...), containing `config.yaml` and
`metrics.json` (both written by `romctl/pipeline.py`: `config.yaml` is the
fully-resolved per-job config via `OmegaConf.save`, and `metrics.json`
includes `job_num`/`overrides`/`status` alongside the numerical metrics:
`mse` (full trajectory), `mean_mse`, `objective_final`, `objective_history`
(full trajectory), `n_iters`, `PWeigs_final_min`, `model_complexity`, the
integration benchmarking stats `integration_cpu_time_s`, `integration_nfev`,
`integration_status`, `integration_success`, and `model` (the fitted SINDy
model's equations/feature_names/coefficients, not tracked in the CSV).

What it does:
1. Discovers all job directories under `sweep_dir` (any immediate
   subdirectory is considered "started").
2. Splits jobs into completed vs failed/incomplete based on
   `metrics.json["status"] == "completed"`, and prints the overrides for
   any failed jobs so they're easy to spot/rerun.
3. For each job (completed or failed), extracts the metrics listed in
   `TRACKED_METRICS` (top-level keys in `metrics.json`).
4. Writes one row per started job to a CSV (default: `<sweep_dir>/summary.csv`),
   with columns: job/overrides, `mean_mse` (averaged over the trajectory in
   `metrics.json["mse"]`), the tracked metrics (`objective_final`, `n_iters`,
   `PWeigs_final_min`), and `completed` (whether the job finished successfully).
5. Ranks completed jobs by mean MSE over the trajectory and prints the 
   top `TOP_N` to the console.
6. Plots each completed job's `mse` (from `metrics.json`) on a single
   overlaid semilog plot and saves it to `<sweep_dir>/<timestamp>_mse.png`.
   Only the top `TOP_N` runs (by mean MSE) are drawn full-alpha in
   distinct colors and labeled in the legend (by job directory index); every
   other run is drawn as a low-alpha grey line with no legend entry. If
   `--jobs` is given (a comma-separated list of job indices, e.g. `0,3,7`),
   only those jobs are plotted (all full-alpha/colored, all legended), and
   the plot is saved to `<sweep_dir>/<timestamp>_mse_subset.png` instead
   (this subset plot is always regenerated, unlike the full-sweep plot).

The summary CSV and MSE plot are only (re)generated if missing; rerunning
this script on a sweep_dir that already has both just prints the ranking.

To track additional metrics, add entries to the `TRACKED_METRICS` list
below — no other code changes needed, it drives both the CSV columns and
the extraction logic.

Example:
    uv run python scripts/summarize_sweep.py sweeps/2026-08-21/12-00-00 \\
        --output sweeps/alpha_eta_sweep.csv
"""

import argparse
import csv
import json
import pathlib

from romctl.visuals import plot_mse_comparison

# Keys to pull from each job's metrics.json, mapped to CSV column names
TRACKED_METRICS = [
    ("objective_final", "objective_final"),
    ("n_iters", "n_iters"),
    ("PWeigs_final_min", "PWeigs_final_min"),
    ("model_complexity", "model_complexity"),
    ("integration_cpu_time_s", "integration_cpu_time_s"),
    ("integration_nfev", "integration_nfev"),
    # ("integration_status",      "integration_status"),
    ("integration_success", "integration_success"),
]

# Number of top (lowest mean-MSE) runs to highlight in the full-sweep MSE plot
# legend/coloring; all other runs are drawn as low-alpha grey lines.
TOP_N = 10


def is_completed(job_dir: pathlib.Path) -> bool:
    metrics_file = job_dir / "metrics.json"
    if not metrics_file.exists():
        return False
    metrics = json.loads(metrics_file.read_text())
    return metrics.get("status") == "completed"


def find_jobs(sweep_dir: pathlib.Path) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    # Job dirs are the numbered subdirs Hydra creates per sweep.subdir (see
    # conf/config.yaml: hydra.sweep.subdir=${hydra.job.num}); any immediate
    # subdirectory of sweep_dir is a "started" job.
    all_job_dirs = sorted(p for p in sweep_dir.iterdir() if p.is_dir())
    completed = [d for d in all_job_dirs if is_completed(d)]
    failed = [d for d in all_job_dirs if d not in set(completed)]
    return completed, failed


def collect(completed: list[pathlib.Path], failed: list[pathlib.Path]) -> list[dict]:
    rows = []
    # Completed jobs first (matches existing ranking/ordering expectations), then
    # failed/incomplete ones, so a sweep's CSV always covers every started job.
    for job_dir, is_done in [(d, True) for d in completed] + [(d, False) for d in failed]:
        metrics_file = job_dir / "metrics.json"
        metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
        row = {
            "job": job_dir.name,
            "overrides": metrics.get("overrides", ""),
            "completed": is_done,
        }
        mse = metrics.get("mse")
        row["mean_mse"] = metrics.get("mean_mse", (sum(mse) / len(mse)) if mse else None)
        for key, col in TRACKED_METRICS:
            row[col] = metrics.get(key)
        rows.append(row)
    return rows


def collect_mse(completed: list[pathlib.Path]) -> dict:
    # Keyed by job directory index (e.g. "0", "1", ...) rather than overrides,
    # since sweeps can have many/long overrides that don't fit as legend labels.
    mse_by_label = {}
    for job_dir in completed:
        metrics = json.loads((job_dir / "metrics.json").read_text())
        mse = metrics.get("mse")
        if mse is None:
            print(f"WARNING: no mse in {job_dir}/metrics.json, skipping")
            continue
        mse_by_label[job_dir.name] = mse
    return mse_by_label


def rank_by_mean_mse(mse_by_label: dict, top_n: int = 10) -> list[tuple[str, float]]:
    means = [(label, sum(mse) / len(mse)) for label, mse in mse_by_label.items() if mse]
    means.sort(key=lambda item: item[1])
    return means[:top_n]


def print_ranking(ranked: list[tuple[str, float]]) -> None:
    if not ranked:
        print("No MSE data available to rank.")
        return
    print(f"\nTop {len(ranked)} runs by mean MSE:")
    for i, (label, mean_mse) in enumerate(ranked, start=1):
        print(f"  {i:2d}. job={label}  mean_mse={mean_mse:.6g}")


def write_csv(rows: list[dict], out_path: pathlib.Path) -> None:
    if not rows:
        print("No jobs found.")
        return
    metric_cols = [col for _, col in TRACKED_METRICS]
    fieldnames = ["job", "overrides", "mean_mse"] + metric_cols + ["completed"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sweep_dir", type=pathlib.Path, help="Root dir of one sweep run")
    ap.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output CSV path (default: <sweep_dir>/summary.csv)",
    )
    ap.add_argument(
        "--jobs",
        type=str,
        default=None,
        help="Comma-separated list of job indices to plot MSE for "
        "(e.g. 0,3,7). Default: all completed jobs.",
    )
    args = ap.parse_args()

    # TODO: make use of ArgumentParser errors consistent
    if not args.sweep_dir.is_dir():
        ap.error(f"sweep_dir does not exist or is not a directory: {args.sweep_dir}")

    out = args.output or args.sweep_dir / "summary.csv"
    completed, failed = find_jobs(args.sweep_dir)

    if not completed and not failed:
        print(f"No job directories found under {args.sweep_dir}")
        return

    print(
        f"{len(completed) + len(failed)} jobs started, "
        f"{len(completed)} completed, {len(failed)} failed/incomplete"
    )
    for d in failed:
        metrics_file = d / "metrics.json"
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text())
            overrides = metrics.get("overrides", "?")
            error = metrics.get("error")
            suffix = f"  error={error}" if error else ""
            print(f"  FAILED  job={d.name}  overrides={overrides}{suffix}")
        else:
            print(
                f"  FAILED  job={d.name}  (no metrics.json; job may not have started/crashed early)"
            )

    if out.exists():
        print(f"Summary CSV already exists at {out}, skipping regeneration")
    else:
        rows = collect(completed, failed)
        write_csv(rows, out)
        if rows:
            print(f"\nSummary written to {out}")

    mse_by_label = collect_mse(completed)

    ranked = rank_by_mean_mse(mse_by_label, top_n=TOP_N)
    print_ranking(ranked)
    top_labels = [label for label, _ in ranked]

    if args.jobs:
        job_ids = [j.strip() for j in args.jobs.split(",")]
        missing = [j for j in job_ids if j not in mse_by_label]
        if missing:
            print(f"WARNING: no MSE data for requested job(s): {', '.join(missing)}")
        subset = {j: mse_by_label[j] for j in job_ids if j in mse_by_label}
        subset_plot_path = args.sweep_dir / f"{args.sweep_dir.name}_mse_subset.png"
        if subset:
            plot_mse_comparison(subset, subset_plot_path)
            print(f"MSE subset plot written to {subset_plot_path}")
        else:
            print("No matching jobs found, skipping subset plot")
    else:
        mse_plot_path = args.sweep_dir / f"{args.sweep_dir.name}_mse.png"
        if mse_plot_path.exists():
            print(f"MSE comparison plot already exists at {mse_plot_path}, skipping regeneration")
        elif mse_by_label:
            plot_mse_comparison(mse_by_label, mse_plot_path, highlight_labels=top_labels)
            print(f"MSE comparison plot written to {mse_plot_path}")


if __name__ == "__main__":
    main()
