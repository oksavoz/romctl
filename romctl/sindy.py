import logging
import time
from typing import Optional

import numpy as np
import pysindy as ps
from omegaconf import DictConfig, OmegaConf
from scipy.integrate import solve_ivp

from romctl.systems.base import ControlFn

log = logging.getLogger(__name__)

# cfg.optimizer names the optimizer; its parameters live under cfg.optimizers.<name>
# and are forwarded as kwargs, so each optimizer keeps its own parameter set and
# switching or sweeping needs no restructuring
# (e.g. sindy.optimizer=sr3, sindy.optimizers.stlsq.threshold=0.1).
OPTIMIZERS = {
    "stlsq": ps.STLSQ,
    "sr3": ps.SR3,
    "ssr": ps.SSR,
    "trapping_sr3": ps.TrappingSR3,
}


def differentiate(model: ps.SINDy, x: np.ndarray, t) -> np.ndarray:
    return model.differentiation_method(x, t=t)


def build_library(cfg: DictConfig) -> ps.PolynomialLibrary:
    lib_cfg = cfg.library
    return ps.PolynomialLibrary(
        degree=lib_cfg.degree,
        include_bias=lib_cfg.include_bias,
        interaction_only=lib_cfg.interaction_only,
    )


def build_optimizer(cfg: DictConfig, n_targets: int):
    name = str(cfg.optimizer).lower()  # checked against OPTIMIZERS in romctl/config.py
    opt_params = cfg.optimizers.get(name)
    params = OmegaConf.to_container(opt_params, resolve=True) if opt_params else {}
    if name == "trapping_sr3":
        # TrappingSR3 builds its constraints in __init__, so it needs the target count
        # and library layout up front rather than inferring them in fit()
        params["_n_tgts"] = n_targets
        params["_include_bias"] = cfg.library.include_bias
        params["_interaction_only"] = cfg.library.interaction_only

    return OPTIMIZERS[name](**params)


def fit_model(
    x: list[np.ndarray],
    t: list[np.ndarray],
    cfg: DictConfig,
    u: Optional[list[np.ndarray]] = None,
) -> ps.SINDy:
    """
    Fit one SINDy model to one or more trajectories. Derivatives are taken per
    trajectory, so no finite difference straddles the end of one and the start of
    the next.

    Parameters
    ----------
    x : list of np.ndarray, each shape (n_samples_i, n_features)
        Latent (or raw) state samples, one array per trajectory.
    t : list of np.ndarray, each shape (n_samples_i,)
        Sample times of each trajectory.
    u : list of np.ndarray, optional, each shape (n_samples_i, n_control)
        Control input sampled at the same times as `x`. Regression only needs the
        control at sample times; see romctl/systems/base.py on `u` vs `u_fn`.
        Required when `cfg.use_control` (checked by the pipeline), ignored otherwise.
    """
    if not cfg.use_control:
        u = None
    if len(x) != len(t) or (u is not None and len(u) != len(x)):
        raise ValueError("x, t and u must hold the same number of trajectories")

    n_targets = x[0].shape[1]
    library = build_library(cfg)
    optimizer = build_optimizer(cfg, n_targets)

    diff_cfg = cfg.differentiation
    differentiation_method = ps.FiniteDifference(
        order=diff_cfg.order,
        periodic=diff_cfg.periodic,
    )

    model = ps.SINDy(
        feature_library=library,
        optimizer=optimizer,
        differentiation_method=differentiation_method,
    )

    x_dot = [differentiate(model, xi, ti) for xi, ti in zip(x, t)]
    model.fit(x, t=t, x_dot=x_dot, u=u)
    log.info("Fitted SINDy model:\n%s", model.equations())
    return model


def simulate_model(
    model: ps.SINDy,
    x0: np.ndarray,
    t: np.ndarray,
    cfg: DictConfig,
    u_fn: Optional[ControlFn] = None,
) -> tuple[np.ndarray, dict]:
    """
    Simulate the fitted SINDy model over the absolute times `t`, starting from `x0`.

    Reimplements model.simulate(..., integrator="solve_ivp") directly (rather than
    calling it) so we can retain the full scipy OdeResult for benchmarking, since
    SINDy.simulate() only returns the trajectory (`.y.T`) and discards everything
    else scipy computes (nfev, status, success, ...). It also lets the control
    input be supplied as an exact function of absolute time.

    `t` must carry absolute times: with a control such as cos(omega * t), re-basing
    a forecast window to start at 0 evaluates the forcing at the wrong phase.

    `integration.max_step` caps the solver step. Leave it null for smooth inputs;
    set it below the pulse width for a non-smooth control, otherwise an adaptive
    solver can step straight over a short pulse.

    `u_fn` is required when `cfg.use_control` (checked by the pipeline), ignored otherwise.
    """
    if not cfg.use_control:
        u_fn = None

    int_cfg = cfg.integration

    if u_fn is None:

        def rhs(t, x):
            return model.predict(x[np.newaxis, :])[0]

    else:

        def rhs(t, x):
            return model.predict(x[np.newaxis, :], u=u_fn(t)[np.newaxis, :])[0]

    max_step = int_cfg.get("max_step", None)

    start = time.process_time()
    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        x0,
        t_eval=t,
        method=int_cfg.method,
        rtol=int_cfg.rtol,
        atol=int_cfg.atol,
        max_step=np.inf if max_step is None else float(max_step),
    )
    cpu_time = time.process_time() - start

    int_metrics = {
        "integration_cpu_time_s": cpu_time,
        "integration_nfev": int(sol.nfev),
        "integration_status": int(sol.status),
        "integration_success": bool(sol.success),
    }
    return sol.y.T, int_metrics
