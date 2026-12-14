import numpy as np

from romctl.control.closed_loop import simulate_closed_loop, zero_controller
from romctl.factory import DatasetFactory
from romctl.systems import DuffingSystem, PiecewiseConstantInput
from romctl.systems.inputs import multisine, random_steps


def test_zero_controller_matches_open_loop_duffing():
    x0 = np.array([0.5, -0.3])
    unforced = DuffingSystem(gamma=0.0, t_end=10.0, dt=0.05).generate(x0)
    closed = simulate_closed_loop(
        DuffingSystem(gamma=0.7, t_end=10.0, dt=0.05), x0, zero_controller(1), unforced.t
    )
    np.testing.assert_allclose(closed.states, unforced.states, atol=1e-8)
    assert np.all(closed.u == 0)


def test_zero_order_hold_semantics():
    system = DuffingSystem(gamma=1.0, t_end=4.0, dt=0.1)
    t = system.sample_times()
    seen = []

    def controller(tk, x):
        seen.append((tk, x.copy()))
        return np.array([np.sin(3 * tk)])

    closed = simulate_closed_loop(system, np.array([0.2, 0.0]), controller, t)
    # The controller is called once per grid time, with the state recorded there.
    assert [s[0] for s in seen] == list(t)
    np.testing.assert_array_equal(np.stack([s[1] for s in seen]), closed.states)
    np.testing.assert_allclose(closed.u[:, 0], np.sin(3 * t))
    # u_k is held on [t_k, t_{k+1}).
    for k in range(t.size - 1):
        for s in (t[k], 0.5 * (t[k] + t[k + 1]), t[k + 1] - 1e-9):
            assert closed.u_fn(s)[0] == closed.u[k, 0]
    # Replaying the recorded input open loop reproduces the states...
    replay = system.generate(closed.states[0], u_fn=closed.u_fn)
    np.testing.assert_allclose(replay.states, closed.states, atol=1e-8)
    # ...while the continuous signal it was sampled from does not.
    smooth = system.generate(closed.states[0], u_fn=lambda s: np.array([np.sin(3 * s)]))
    assert np.abs(smooth.states - closed.states).max() > 1e-3


def test_piecewise_integration_matches_generic_solve():
    # Switches off the sample grid: piecewise integration agrees with letting the
    # adaptive solver find the jumps itself (plain callable, no switch times).
    system = DuffingSystem(gamma=1.0, t_end=6.0, dt=0.05)
    u = random_steps(np.random.default_rng(0), 0.0, 6.0, 1, amplitude=1.0, hold=0.37)
    x0 = np.array([0.3, 0.1])
    piecewise = system.integrate(x0, system.sample_times(), u)
    generic = system.integrate(x0, system.sample_times(), lambda s: u(s))
    np.testing.assert_allclose(piecewise, generic, atol=1e-7)


def test_excitation_inputs():
    rng = np.random.default_rng(0)
    steps = random_steps(rng, 1.0, 5.0, 2, amplitude=0.5, hold=0.5)
    assert isinstance(steps, PiecewiseConstantInput)
    assert steps.times[0] == 1.0 and steps.times[-1] >= 5.0
    assert np.all(np.abs(steps.values) <= 0.5)
    np.testing.assert_array_equal(steps(1.2), steps(1.0))
    sine = multisine(rng, 1, amplitude=0.3, n_freqs=4)
    assert max(abs(sine(s)[0]) for s in np.linspace(0, 50, 2001)) <= 0.3


def test_factory_draws_an_input_per_trajectory():
    from omegaconf import OmegaConf

    data = OmegaConf.create(
        {
            "_target_": "romctl.systems.DuffingSystem",
            "t0": 0.0,
            "dt": 0.05,
            "excitation": {"kind": "steps", "amplitude": 1.0, "hold": 0.5},
            "n_train": 3,
            "n_test": 2,
            "trajectory_seed": 0,
            "train": {"start": 0.0, "end": 5.0},
            "test": {"start": 0.0, "end": 5.0},
        }
    )
    ds = DatasetFactory(data).build()
    us = [tr.u for tr in ds.train + ds.test]
    assert all(not np.allclose(us[0], v) for v in us[1:])
    # Initial states don't depend on whether there is an excitation.
    plain = OmegaConf.merge(data, {"excitation": None})
    ds_plain = DatasetFactory(plain).build()
    for a, b in zip(ds.train + ds.test, ds_plain.train + ds_plain.test):
        np.testing.assert_array_equal(a.states[0], b.states[0])
