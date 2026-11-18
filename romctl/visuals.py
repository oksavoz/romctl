import pathlib
from typing import Optional

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from omegaconf import DictConfig

# Values accepted for outputs.format and outputs.style (checked in romctl/config.py).
ANIMATION_FORMATS = ("mp4", "gif", "none")
ANIMATION_STYLES = ("channels", "vorticity")


def compute_vorticity(q: np.ndarray) -> np.ndarray:
    """
    Compute scalar vorticity field from velocity field.
    Assumes q shape is (T, 2, ny, nx).
    """
    T, C, ny, nx = q.shape
    dx = 1.0 / (nx - 1) if nx > 1 else 1.0
    dy = 1.0 / (ny - 1) if ny > 1 else 1.0

    u = q[:, 0]
    v = q[:, 1]

    # du/dy: gradient of u along axis 1 (y-axis)
    dudy = np.gradient(u, axis=1) / dy

    # dv/dx: gradient of v along axis 2 (x-axis)
    dvdx = np.gradient(v, axis=2) / dx

    return dvdx - dudy


def animate_comparison(
    true_data: np.ndarray, pred_data: np.ndarray, fps: int = 15, style: str = "channels"
):
    """
    Animate a comparison of true and SINDy predicted fields.
    Expects data shapes: (T, C, ny, nx).
    """
    # Find the shortest time dimension across the datasets
    T = min(true_data.shape[0], pred_data.shape[0])
    C = true_data.shape[1]

    true_trim = true_data[:T]
    pred_trim = pred_data[:T]

    if style == "vorticity" and C == 2:
        true_plot = compute_vorticity(true_trim)[:, np.newaxis, :, :]
        pred_plot = compute_vorticity(pred_trim)[:, np.newaxis, :, :]
        plot_C = 1
    else:
        true_plot = true_trim
        pred_plot = pred_trim
        plot_C = C

    fig, axes = plt.subplots(plot_C, 2, figsize=(8, 3 * plot_C), squeeze=False)

    ims = []
    vmins = [min(true_plot[:, c].min(), pred_plot[:, c].min()) for c in range(plot_C)]
    vmaxs = [max(true_plot[:, c].max(), pred_plot[:, c].max()) for c in range(plot_C)]

    col_labels = ["True Data", "SINDy Predicted"]
    data_sources = [true_plot, pred_plot]

    for row in range(plot_C):
        for col in range(2):
            ax = axes[row, col]
            im = ax.imshow(
                data_sources[col][0, row],
                vmin=vmins[row],
                vmax=vmaxs[row],
                cmap="viridis",
                origin="lower",
            )

            if row == 0:
                ax.set_title(col_labels[col])
            if col == 0:
                row_label = f"Channel {row}" if style == "channels" else "Vorticity"
                ax.set_ylabel(row_label)

            ax.set_xticks([])
            ax.set_yticks([])
            ims.append(im)

            if col == 1:
                fig.colorbar(im, ax=axes[row, :], orientation="vertical", fraction=0.05, pad=0.05)

    title = fig.suptitle("Time: 0", fontsize=14)

    def update(frame):
        idx = 0
        for row in range(plot_C):
            for col in range(2):
                ims[idx].set_data(data_sources[col][frame, row])
                idx += 1
        title.set_text(f"Time: {frame}")
        return ims + [title]

    ani = animation.FuncAnimation(fig, update, frames=T, blit=False, interval=1000 / fps)

    plt.close()
    return ani


def plot_optimizer_histories(histories: dict, save_path):
    m_hist = np.array(histories["m_history"])
    pw_hist = np.array(histories["PWeigs_history"])
    obj_hist = np.array(histories["objective_history"])

    fig, axes = plt.subplots(3, 1, figsize=(8, 10))

    axes[0].plot(obj_hist)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Objective")
    axes[0].set_title("Objective History")

    if m_hist.ndim == 1:
        axes[1].plot(m_hist)
    else:
        for i in range(m_hist.shape[1]):
            axes[1].plot(m_hist[:, i], label=f"m[{i}]")
        axes[1].legend(fontsize="small", ncol=2)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("m (shift vector)")
    axes[1].set_title("Shift Vector History")

    if pw_hist.ndim == 1:
        axes[2].plot(pw_hist)
    else:
        for i in range(pw_hist.shape[1]):
            axes[2].plot(pw_hist[:, i], label=f"λ[{i}]")
        axes[2].legend(fontsize="small", ncol=2)
    axes[2].axhline(0, color="k", linestyle="--", linewidth=0.8)
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("eig(A^S)")
    axes[2].set_title("PW Eigenvalue History")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_mse(mse, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(mse)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Timestep")
    ax.set_ylabel("MSE")
    ax.set_title("SINDy Forecast MSE vs. True")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_mse_comparison(mse_by_label: dict, save_path, highlight_labels: list = None):
    """
    Overlay MSE-vs-timestep curves for multiple runs (e.g. all jobs in a sweep)
    on a single semilog plot, one line per label.

    If `highlight_labels` is given, only those labels are drawn full-alpha in
    distinct colors and get a legend entry; every other run is drawn as a
    low-alpha grey line with no legend entry. If omitted, all labels are
    highlighted (original behavior).
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    highlight_set = (
        set(highlight_labels) if highlight_labels is not None else set(mse_by_label.keys())
    )

    # Grey background lines first, so highlighted lines draw on top.
    for label, mse in mse_by_label.items():
        if label not in highlight_set:
            ax.semilogy(mse, color="grey", alpha=0.3, linewidth=1, zorder=1)

    # Highlighted lines: full alpha, distinct colors, on top, with legend entries.
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    highlight_order = (
        highlight_labels if highlight_labels is not None else list(mse_by_label.keys())
    )
    for i, label in enumerate(highlight_order):
        mse = mse_by_label.get(label)
        if mse is None:
            continue
        ax.semilogy(
            mse,
            color=color_cycle[i % len(color_cycle)],
            alpha=1.0,
            linewidth=1.5,
            label=str(label),
            zorder=2,
        )

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Timestep")
    ax.set_ylabel("MSE")
    ax.set_title("Forecast MSE vs. True")
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_artifacts(
    run_dir: pathlib.Path,
    cfg: DictConfig,
    mse: np.ndarray,
    states_true: np.ndarray,
    states_pred: np.ndarray,
    histories: Optional[dict] = None,
) -> None:
    """
    Write the plots and animation selected by the `outputs` config node `cfg`.
    `histories` are the TrappingSR3 optimizer histories, when that optimizer was used.
    """
    if cfg.save_plots:
        plot_mse(mse, run_dir / "forecast_mse.png")
        if histories is not None:
            plot_optimizer_histories(histories, run_dir / "optimizer_histories.png")

    # The animation indexes (T, C, ny, nx); it has nothing to show for an ODE state.
    if cfg.format != "none" and states_true.ndim == 4:
        ani = animate_comparison(states_true, states_pred, style=cfg.style)
        if cfg.format == "gif":
            ani.save(run_dir / "comparison.gif", writer="pillow", fps=15)
        else:
            ani.save(run_dir / "comparison.mp4", writer="ffmpeg", fps=15)
