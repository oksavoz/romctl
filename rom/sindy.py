import logging
import time
import pysindy as ps
import numpy as np
from omegaconf import DictConfig
from scipy.integrate import solve_ivp

log = logging.getLogger(__name__)

def differentiate(model: ps.SINDy, x: np.ndarray, t: float) -> np.ndarray:
    return model.differentiation_method(x, t=t)

def fit_model(x: np.ndarray, t: float, cfg: DictConfig) -> ps.SINDy:
    n_targets = x.shape[1]
    library = ps.PolynomialLibrary(degree=2, include_bias=False)

    opt_cfg = cfg.optimizer
    optimizer = ps.TrappingSR3(
        _n_tgts         = n_targets,
        method          = opt_cfg.method,
        reg_weight_lam  = opt_cfg.reg_weight_lam,
        eta             = opt_cfg.eta,
        eps_solver      = opt_cfg.eps_solver,
        alpha           = opt_cfg.alpha,
        beta            = opt_cfg.beta,
        alpha_A         = opt_cfg.alpha_A,
        alpha_m         = opt_cfg.alpha_m,
        gamma           = opt_cfg.gamma,
        tol_m           = opt_cfg.tol_m,
        regularizer     = opt_cfg.regularizer,
        max_iter        = opt_cfg.max_iter,
        verbose         = opt_cfg.verbose,
    )

    diff_cfg = cfg.differentiation
    differentiation_method = ps.FiniteDifference(
        order    = diff_cfg.order,
        periodic = diff_cfg.periodic,
    )

    model = ps.SINDy(
        feature_library=library,
        optimizer=optimizer,
        differentiation_method=differentiation_method,
    )

    x_dot = differentiate(model, x, t)
    model.fit(x, t=t, x_dot=x_dot)
    log.info("Fitted SINDy model:\n%s", model.equations())
    return model

def simulate_model(model: ps.SINDy, x0: np.ndarray, t: np.ndarray, cfg: DictConfig) -> tuple[np.ndarray, dict]:
    """
    Simulate the fitted SINDy model forward in time.

    Reimplements model.simulate(..., integrator="solve_ivp") directly (rather than
    calling it) so we can retain the full scipy OdeResult for benchmarking, since
    SINDy.simulate() only returns the trajectory (`.y.T`) and discards everything
    else scipy computes (nfev, status, success, ...).
    """
    int_cfg = cfg.integration

    def rhs(t, x):
        return model.predict(x[np.newaxis, :])[0]

    start = time.process_time()
    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        x0,
        t_eval=t,
        method=int_cfg.method,
        rtol=int_cfg.rtol,
        atol=int_cfg.atol,
    )
    cpu_time = time.process_time() - start

    int_metrics = {
        "integration_cpu_time_s": cpu_time,
        "integration_nfev": int(sol.nfev),
        "integration_status": int(sol.status),
        "integration_success": bool(sol.success),
    }
    return sol.y.T, int_metrics