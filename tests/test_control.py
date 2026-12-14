import numpy as np
import pytest

from romctl.control.closed_loop import simulate_closed_loop
from romctl.control.discrete import AffineModel, RK4Discretization, rollout
from romctl.control.dmdc import fit_dmdc
from romctl.control.lqr import LQRController, operating_point
from romctl.control.mpc import MPCController
from romctl.systems import DuffingSystem, TriadicMHD

DRIVEN = dict(nu=0.1, mu=0.1, forcing=[0, 0, 0, 0, 0.5, 0], input_modes=["B1"])
DT = 0.1  # control interval


def _fd_jacobians(model, x, u, h=1e-6):
    Fx = np.stack(
        [(model.step(x + h * e, u) - model.step(x - h * e, u)) / (2 * h) for e in np.eye(len(x))], 1
    )
    Fu = np.stack(
        [(model.step(x, u + h * e) - model.step(x, u - h * e)) / (2 * h) for e in np.eye(len(u))], 1
    )
    return Fx, Fu


@pytest.mark.parametrize("n_sub", [1, 3])
def test_rk4_step_jacobians(n_sub):
    rng = np.random.default_rng(0)
    model = RK4Discretization(TriadicMHD(**DRIVEN).true_model(), DT, n_sub)
    x, u = rng.standard_normal(6), rng.standard_normal(1)
    x_next, Fx, Fu = model.step_jac(x, u)
    np.testing.assert_allclose(x_next, model.step(x, u))
    Fx_fd, Fu_fd = _fd_jacobians(model, x, u)
    np.testing.assert_allclose(Fx, Fx_fd, atol=1e-7)
    np.testing.assert_allclose(Fu, Fu_fd, atol=1e-7)


def test_rk4_converges_to_plant():
    # Fourth order: halving the substep cuts the error against the adaptive plant 16x.
    system = TriadicMHD(t_end=1.0, **DRIVEN)
    x, u = np.random.default_rng(1).uniform(-1, 1, 6), np.array([0.3])
    ref = system.step(x, u, 0.0, DT)
    err = [
        np.abs(RK4Discretization(system.true_model(), DT, n).step(x, u) - ref).max()
        for n in (4, 8, 16)
    ]
    assert err[2] < 1e-7
    assert 12 < err[0] / err[1] < 20


@pytest.mark.parametrize("n_free", [None, 3])
def test_mpc_gradient(n_free):
    rng = np.random.default_rng(2)
    model = RK4Discretization(TriadicMHD(**DRIVEN).true_model(), DT, 2)
    mpc = MPCController(
        model,
        TriadicMHD(**DRIVEN).laminar_equilibrium(),
        np.eye(6),
        0.1 * np.eye(1),
        horizon=8,
        Rdu=0.05 * np.eye(1),
        n_free=n_free,
    )
    x0, v = rng.uniform(-0.5, 0.5, 6), rng.standard_normal(mpc.n_free)
    J, g = mpc.cost_and_grad(x0, v)
    h = 1e-6
    g_fd = [
        (mpc.cost_and_grad(x0, v + h * e)[0] - mpc.cost_and_grad(x0, v - h * e)[0]) / (2 * h)
        for e in np.eye(len(v))
    ]
    np.testing.assert_allclose(g, g_fd, rtol=1e-5, atol=1e-6)


def test_dmdc_recovers_affine_system():
    rng = np.random.default_rng(3)
    true = AffineModel(
        0.9 * np.linalg.qr(rng.standard_normal((3, 3)))[0],
        rng.standard_normal((3, 2)),
        rng.standard_normal(3),
        DT,
    )
    xs, us = [], []
    for _ in range(3):
        u = rng.standard_normal((40, 2))
        xs.append(rollout(true, rng.standard_normal(3), u[:-1]))
        us.append(u)
    fit = fit_dmdc(xs, us, DT)
    for name in "ABc":
        np.testing.assert_allclose(getattr(fit, name), getattr(true, name), atol=1e-10)


def test_operating_point_of_true_triad():
    system = TriadicMHD(**DRIVEN)
    u_ref, residual = operating_point(
        RK4Discretization(system.true_model(), DT, 2), system.laminar_equilibrium()
    )
    assert abs(u_ref[0]) < 1e-10 and residual < 1e-12


def _lqr_run(system, model, x_ref, x0, Q, R, t_end):
    lqr = LQRController(model, x_ref, Q, R)
    assert np.all(np.abs(lqr.eigs) < 1)  # stabilizes the model's linearization
    t = np.arange(0.0, t_end + DT / 2, DT)
    return simulate_closed_loop(system, x0, lqr, t)


def test_lqr_stabilizes_triad():
    system = TriadicMHD(**DRIVEN)
    a_star = system.laminar_equilibrium()
    x0 = a_star + 0.05 * np.random.default_rng(4).standard_normal(6)
    model = RK4Discretization(system.true_model(), DT, 2)
    traj = _lqr_run(system, model, a_star, x0, np.eye(6), 0.1 * np.eye(1), 15.0)
    assert np.linalg.norm(traj.states[-1] - a_star) < 1e-4
    # Uncontrolled, the same perturbation grows away from a*.
    free = system.integrate(x0, traj.t)
    assert np.linalg.norm(free[-1] - a_star) > 0.5


def test_lqr_stabilizes_duffing_saddle():
    system = DuffingSystem(gamma=1.0)
    model = RK4Discretization(system.true_model(), DT, 2)
    traj = _lqr_run(
        system, model, np.zeros(2), np.array([0.2, -0.1]), np.eye(2), 0.1 * np.eye(1), 15.0
    )
    assert np.linalg.norm(traj.states[-1]) < 1e-4


def test_mpc_stabilizes_duffing_saddle_with_bounds():
    system = DuffingSystem(gamma=1.0)
    model = RK4Discretization(system.true_model(), DT, 2)
    mpc = MPCController(
        model, np.zeros(2), np.eye(2), 0.1 * np.eye(1), horizon=10, u_min=-0.5, u_max=0.5
    )
    traj = simulate_closed_loop(
        system, np.array([0.3, 0.0]), mpc, np.arange(0.0, 10.0 + DT / 2, DT)
    )
    assert np.all(np.abs(traj.u) <= 0.5 + 1e-12)
    assert np.linalg.norm(traj.states[-1]) < 1e-3
    assert len(mpc.stats) == len(traj.t)


def test_batched_rollout_jacobians_match_steps():
    from romctl.control.discrete import rollout_jac

    rng = np.random.default_rng(5)
    model = RK4Discretization(TriadicMHD(**DRIVEN).true_model(), DT, 2)
    x0, u = rng.uniform(-0.5, 0.5, 6), rng.uniform(-1, 1, (7, 1))
    xs, Fx, Fu = model.rollout_jac(x0, u)
    for k in range(len(u)):
        x_next, Fx_k, Fu_k = model.step_jac(xs[k], u[k])
        np.testing.assert_allclose(xs[k + 1], x_next, atol=1e-14)
        np.testing.assert_allclose(Fx[k], Fx_k, atol=1e-12)
        np.testing.assert_allclose(Fu[k], Fu_k, atol=1e-12)
    # The generic per-step path (models without rollout_jac) agrees.
    affine = AffineModel(Fx[0], Fu[0], xs[1], DT)
    xs_a, Fx_a, _ = rollout_jac(affine, x0, u)
    np.testing.assert_allclose(xs_a, rollout(affine, x0, u))
    np.testing.assert_allclose(Fx_a, np.broadcast_to(Fx[0], Fx_a.shape))
