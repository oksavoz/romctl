import numpy as np

from romctl.control.closed_loop import simulate_closed_loop, zero_controller
from romctl.systems import TriadicMHD
from romctl.systems.triadic_mhd import STATE_NAMES

DRIVEN = dict(nu=0.1, mu=0.1, forcing=[0, 0, 0, 0, 0.5, 0], input_modes=["B1"])


def _points(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 6)), rng.standard_normal((n, 1))


def test_galerkin_form_matches_equations():
    system = TriadicMHD(
        nu=0.1, mu=0.03, forcing=[0.1, 0, -0.2, 0, 0.5, 0], input_matrix=[[1, 0]] * 6
    )
    a, _ = _points()
    u = np.random.default_rng(1).standard_normal((len(a), 2))
    explicit = np.stack([system.rhs(0.0, ai, ui) for ai, ui in zip(a, u)])
    np.testing.assert_allclose(system.galerkin_rhs(a, u), explicit, atol=1e-12)
    np.testing.assert_allclose(system.true_model().rhs(a, u), explicit, atol=1e-12)


def test_quadratic_part_is_energy_preserving():
    system = TriadicMHD()
    a, _ = _points(100)
    q = np.einsum("ijk,nj,nk->ni", system.Q, a, a)
    np.testing.assert_allclose(np.sum(a * q, axis=1), 0, atol=1e-12)


def test_ideal_unforced_triad_conserves_invariants():
    traj = TriadicMHD(t_end=5.0, dt=0.01, seed=0).generate()
    for name, value in TriadicMHD.invariants(traj.states).items():
        assert np.abs(value - value[0]).max() < 1e-8, name


def test_power_balance_pointwise():
    system = TriadicMHD(t_end=1.0, **DRIVEN)
    a, u = _points()
    dE_dt = np.sum(a * system.galerkin_rhs(a, u), axis=1)
    p = system.power_balance(a, u)
    np.testing.assert_allclose(dE_dt, p["injected"] - p["dissipated"], atol=1e-12)
    assert np.all(p["dissipated"] >= 0)


def test_power_balance_along_trajectory():
    # E(t) - E(0) = integral of (injected - dissipated), with a random-step input.
    system = TriadicMHD(
        t_end=4.0,
        dt=1e-3,
        seed=0,
        excitation={"kind": "steps", "amplitude": 1.0, "hold": 0.25},
        **DRIVEN,
    )
    traj = system.generate()
    E = TriadicMHD.invariants(traj.states)["E"]
    p = system.power_balance(traj.states, traj.u)
    # Trapezoid within each hold interval: the integrand jumps at a switch, so use
    # the input held on each step rather than the sample at its right end.
    held = system.power_balance(traj.states[1:], traj.u[:-1])
    net0, net1 = p["injected"][:-1] - p["dissipated"][:-1], held["injected"] - held["dissipated"]
    balance = np.concatenate([[0.0], np.cumsum(0.5 * system.dt * (net0 + net1))])
    np.testing.assert_allclose(E - E[0], balance, atol=1e-5)


def test_laminar_equilibrium_and_its_instability():
    system = TriadicMHD(**DRIVEN)
    a_star = system.laminar_equilibrium()
    np.testing.assert_allclose(a_star, [0, 0, 0, 0, 1.0, 0])
    np.testing.assert_allclose(system.galerkin_rhs(a_star, np.zeros(1)), 0, atol=1e-14)
    A, _ = system.true_model().jacobians(a_star, np.zeros(1))
    b2, nu, mu = 1.0, 0.1, 0.1
    expected = np.linalg.eigvals(np.array([[-9 * nu, -3 * b2], [-2 * b2, -2 * mu]])).real.max()
    assert np.isclose(np.linalg.eigvals(A).real.max(), expected)
    assert expected > 0


def test_zero_controller_matches_open_loop():
    system = TriadicMHD(t_end=5.0, dt=0.01, seed=0, **DRIVEN)
    open_loop = system.generate()  # no excitation: zero input
    closed = simulate_closed_loop(system, system.x0, zero_controller(1), open_loop.t)
    np.testing.assert_allclose(closed.states, open_loop.states, atol=1e-8)


def test_coefficient_matrix_by_name():
    from romctl.polynomial import feature_names, monomial_powers

    system = TriadicMHD(**DRIVEN)
    names = feature_names(monomial_powers(7, 2), STATE_NAMES, ["u0"])
    Xi = system.coefficient_matrix(names)
    assert Xi[STATE_NAMES.index("B1"), names.index("u0")] == 1.0
    assert Xi[STATE_NAMES.index("B2"), names.index("1")] == 0.5
    assert Xi[STATE_NAMES.index("V1"), names.index("V2 V3")] == 4.0
    # Without an input, the original names-only form still works.
    plain = TriadicMHD()
    Xi0 = plain.coefficient_matrix(feature_names(monomial_powers(6, 2), STATE_NAMES))
    assert np.count_nonzero(Xi0) == 12
