"""Reduced-MHD tearing plant: invariants, linear tearing, actuator, closed-loop step."""

import numpy as np
import pytest

from romctl.control.closed_loop import simulate_closed_loop
from romctl.systems.base import PiecewiseConstantInput
from romctl.systems.reduced_mhd import ReducedMHD2D, tearing_delta_prime


def small(**kw):
    args = dict(nx=32, ny=16, dt=1.0, dt_sim=0.05, t_end=10.0)
    args.update(kw)
    return ReducedMHD2D(**args)


def m1_state(s, amp):
    x, y = s.grid()
    X, Y = np.meshgrid(x, y)
    return np.stack([0 * X, amp * np.cos(2 * np.pi / s.Ly * Y)])


def test_equilibrium_is_fixed_point():
    s = small()
    x0 = np.zeros(s.state_shape)
    assert np.abs(s.step(x0, np.array([0.0]), 0.0, 1.0)).max() == 0.0


def test_ideal_total_energy_conserved():
    # Perturbation energy alone exchanges with the cross term int psi1 cos x.
    s = small(eta=0.0, nu=0.0, dt_sim=0.01, t_end=5.0, ic_amplitude=1e-2, ic_phi_fraction=0.5)
    tr = s.generate()
    x, _ = s.grid()
    cross = s.cell_area() * (tr.states[:, 1] * np.cos(x)).sum((-2, -1))
    total = s.energy(tr.states).sum(-1) + cross
    assert np.abs(total - total[0]).max() < 1e-8 * s.energy(tr.states[0]).sum()


def test_symmetry_preserved():
    s = small(ic_phi_fraction=0.5, ic_amplitude=1e-2)
    tr = s.generate()
    psi, phi = tr.states[-1, 1], tr.states[-1, 0]
    flip = lambda f: np.roll(f[::-1], 1, axis=0)  # noqa: E731  y -> -y on the grid
    assert np.allclose(psi, flip(psi), atol=1e-14)
    assert np.allclose(phi, -flip(phi), atol=1e-14)


@pytest.mark.parametrize("k, unstable", [(0.8, True), (1.25, False)])
def test_tearing_stability(k, unstable):
    s = small(Ly=2 * np.pi / k, eta=1e-2, nu=1e-2, dt=5.0, t_end=60.0)
    tr = s.generate(m1_state(s, 1e-5))
    E = s.harmonic_energy(tr.states)[:, 1]
    rate = 0.5 * np.log(E[-1] / E[-3]) / (2 * s.dt)
    assert (rate > 0.015) if unstable else (rate < 0)  # gamma = 0.0194 at k = 0.8
    assert tearing_delta_prime(0.8) == pytest.approx(1.6517, rel=1e-4)


def test_island_width_matches_separatrix():
    s = small(nx=64, ny=16)
    for a in (1e-4, 1e-2, 0.1):
        isl = s.island(m1_state(s, a))
        assert isl["dpsi"] == pytest.approx(2 * a, rel=1e-6)
        assert isl["width"] == pytest.approx(2 * np.arccos(1 - 2 * a), rel=5e-3)
        assert isl["y_O"] == 0.0


def test_drive_at_o_points_shrinks_seed_island():
    # Linear regime: u > 0 (counter-current at the O-points) lowers the signed m = 1
    # flux of an island with O-point at y = 0, u < 0 raises it.
    s = small(eta=1e-2, nu=1e-2, dt=5.0, t_end=10.0)
    x0 = m1_state(s, 1e-3)
    assert s.mode_amplitude(x0) == pytest.approx(1e-3)
    a = {}
    for u in (-0.01, 0.0, 0.01):
        tr = s.generate(x0, u_fn=PiecewiseConstantInput([0.0], [[u]]))
        a[u] = s.mode_amplitude(tr.states[-1])
    assert a[0.01] < a[0.0] < a[-0.01]
    assert a[0.0] > 1e-3  # unstable


def test_closed_loop_matches_open_loop():
    s = small()
    x0 = m1_state(s, 1e-3)
    u_fn = PiecewiseConstantInput(np.arange(0.0, 11.0, 2.0), np.linspace(-0.1, 0.1, 6))
    ol = s.generate(x0, u_fn=u_fn)
    cl = simulate_closed_loop(s, x0, lambda t, x: u_fn(t), ol.t)
    assert np.allclose(cl.states, ol.states, atol=1e-13)
