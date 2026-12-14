"""
Shared setup for the M0 control experiments: the two known-answer plants, their
identification data (built from the Hydra config by `DatasetFactory`, exactly as
the pipeline builds it), SINDYc and DMDc fits, and forecasts.

Run the scripts from the repo root; see README.md.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Optional, Sequence

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from romctl.control.discrete import AffineModel
from romctl.control.dmdc import fit_dmdc
from romctl.factory import Dataset, DatasetFactory
from romctl.polynomial import PolynomialModel
from romctl.sindy import fit_model
from romctl.systems.base import ControlFn, ODESystem, Trajectory

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = pathlib.Path(__file__).resolve().parent / "results"

DT_CONTROL = 0.1  # control interval; excitation hold times are multiples of it

# Identification data and SINDy library per system, as Hydra overrides of
# conf/config.yaml. Both libraries include a constant term, so the forcing of the
# triad (and its absence in Duffing) is identified rather than assumed.
SETUPS = {
    "duffing": [
        "data=duffing",
        "data.gamma=1.0",  # input gain: u is the force
        "data.dt=0.01",
        "data.excitation={kind:steps,amplitude:1.0,hold:1.0,n_freqs:5,f_min:0.05,f_max:1.0}",
        "data.n_train=8",
        "data.n_test=4",
        "data.train.start=0",
        "data.train.end=20",
        "data.test.start=0",
        "data.test.end=20",
        "sindy.library.degree=3",
        "sindy.library.include_bias=true",
    ],
    "triad": [
        "data=triad",  # nu = mu = 0.1, forcing on B2, actuator on B1, random steps
        "sindy.library.degree=2",
        "sindy.library.include_bias=true",
    ],
}

# Held-out inputs of a different kind from the training steps (same amplitude bound).
MULTISINE = "data.excitation.kind=multisine"


def config(system: str, extra: Sequence[str] = ()) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "conf")):
        return compose(config_name="config", overrides=SETUPS[system] + list(extra))


def dataset(cfg: DictConfig) -> Dataset:
    return DatasetFactory(cfg.data).build()


def fit_sindyc(
    train: list[Trajectory], cfg: DictConfig, noise: float = 0.0, seed: int = 0
) -> tuple[PolynomialModel, float]:
    """
    SINDYc through `romctl.sindy.fit_model`, as a `PolynomialModel`, and the fit
    time. `noise` adds Gaussian noise of that fraction of each state's standard
    deviation (over all training data) to the training states.
    """
    states = [tr.states for tr in train]
    if noise > 0:
        rng = np.random.default_rng(seed)
        scale = noise * np.vstack(states).std(axis=0)
        states = [x + scale * rng.standard_normal(x.shape) for x in states]
    start = time.perf_counter()
    model = fit_model(states, [tr.t for tr in train], cfg.sindy, u=[tr.u for tr in train])
    return PolynomialModel.from_sindy(model), time.perf_counter() - start


def fit_dmdc_model(train: list[Trajectory], dt: float = DT_CONTROL) -> AffineModel:
    """DMDc on the training data subsampled to the control interval."""
    stride = int(round(dt / (train[0].t[1] - train[0].t[0])))
    return fit_dmdc([tr.states[::stride] for tr in train], [tr.u[::stride] for tr in train], dt)


class ModelPlant(ODESystem):
    """
    A continuous model used as a plant, so a fitted model is integrated exactly
    like the true system: same solver, same piecewise integration of a
    zero-order-hold input.
    """

    def __init__(self, model: PolynomialModel, rtol: float = 1e-8, atol: float = 1e-10):
        self.model = model
        self.n_control = model.n_u
        self.method, self.rtol, self.atol = "DOP853", rtol, atol

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.model.rhs(x, u)

    def generate(self, x0=None):  # not a data source
        raise NotImplementedError


def forecast(
    model: PolynomialModel, x0: np.ndarray, t: np.ndarray, u_fn: Optional[ControlFn]
) -> np.ndarray:
    """
    Forecast over the absolute times `t` from `x0`; rows after a failed (diverged)
    integration are NaN.
    """
    plant = ModelPlant(model)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            return plant.integrate(x0, t, u_fn)
    except RuntimeError:
        out = np.full((len(t), len(x0)), np.nan)
        out[0] = x0
        return out


def relative_error(Xi: np.ndarray, Xi_true: np.ndarray) -> float:
    return float(np.linalg.norm(Xi - Xi_true) / np.linalg.norm(Xi_true))


def support_errors(Xi: np.ndarray, Xi_true: np.ndarray) -> dict:
    """Spurious terms (identified but absent) and missed terms (true but not identified)."""
    return {
        "spurious": int(np.sum((Xi != 0) & (Xi_true == 0))),
        "missed": int(np.sum((Xi == 0) & (Xi_true != 0))),
        "n_true": int(np.sum(Xi_true != 0)),
    }


def save_json(obj: dict, name: str) -> pathlib.Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_to_builtin)
    return path


def _to_builtin(o):
    # Complex numbers (eigenvalues) are stored as [re, im] pairs.
    if isinstance(o, np.ndarray):
        return np.stack([o.real, o.imag], -1).tolist() if np.iscomplexobj(o) else o.tolist()
    if isinstance(o, (complex, np.complexfloating)):
        return [o.real, o.imag]
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


# ------------------------------------------------------------------ plotting
# Reference palette of the dataviz guidelines: categorical slots in fixed order,
# one per model, so a model has the same color in every figure. Lines use the
# documented adjacent-pair checks; the numbers behind every figure are also
# tabulated in README.md (yellow and aqua are below 3:1 contrast on white).
COLORS = {
    "true": "#257de0",
    "sindy": "#f47230",
    "dmdc": "#00b894",
    "dmdc_local": "#f2a600",
    "none": "#9c9c9c",
}
LABELS = {
    "true": "true model",
    "sindy": "SINDYc",
    "dmdc": "DMDc (same data)",
    "dmdc_local": "DMDc (local data)",
    "none": "uncontrolled",
}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#c2c2c2",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "font.family": "sans-serif",
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
        }
    )
    return plt
