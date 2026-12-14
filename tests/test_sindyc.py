"""SINDYc through romctl.sindy.fit_model recovers the true coefficients from clean data."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from romctl.polynomial import PolynomialModel
from romctl.sindy import fit_model
from romctl.systems import DuffingSystem, TriadicMHD
from romctl.systems.inputs import multisine


def _cfg(degree, include_bias):
    return OmegaConf.create(
        {
            "use_control": True,
            "library": {"degree": degree, "include_bias": include_bias, "interaction_only": False},
            "optimizer": "stlsq",
            "optimizers": {"stlsq": {"threshold": 0.05, "alpha": 0.05}},
            "differentiation": {"order": 2, "periodic": False},
        }
    )


def _fit(system, n_traj, amplitude, cfg):
    rng = np.random.default_rng(0)
    trajs = [
        system.generate(
            system.sample_initial_state(rng), u_fn=multisine(rng, system.n_control, amplitude)
        )
        for _ in range(n_traj)
    ]
    sindy = fit_model(
        [tr.states for tr in trajs], [tr.t for tr in trajs], cfg, u=[tr.u for tr in trajs]
    )
    fitted = PolynomialModel.from_sindy(sindy)
    return fitted.coefficients, system.true_model().coefficients_on(fitted.powers)


@pytest.mark.parametrize(
    "system, n_traj, amplitude, degree, bias",
    [
        (DuffingSystem(gamma=1.0, t_end=10.0, dt=0.005), 3, 1.0, 3, False),
        (
            TriadicMHD(
                nu=0.1,
                mu=0.1,
                forcing=[0, 0, 0, 0, 0.5, 0],
                input_modes=["B1"],
                t_end=5.0,
                dt=0.002,
            ),
            4,
            1.0,
            2,
            True,
        ),
    ],
    ids=["duffing", "triad"],
)
def test_sindyc_recovers_true_coefficients(system, n_traj, amplitude, degree, bias):
    Xi, Xi_true = _fit(system, n_traj, amplitude, _cfg(degree, bias))
    np.testing.assert_array_equal(Xi != 0, Xi_true != 0)  # exact support
    assert np.linalg.norm(Xi - Xi_true) / np.linalg.norm(Xi_true) < 1e-3
