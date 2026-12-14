"""
Carbone & Veltri (1992) triad-interaction model of 2D incompressible MHD, in the
real, zero-background-field form used by Kaptanoglu et al., "Promoting global
stability in data-driven models of quadratic nonlinear dynamics", Eq. (41), with
dissipation, a constant forcing and an additive control input.

State a = (V1, V2, V3, B1, B2, B3): normalized Fourier amplitudes of velocity and
magnetic field (Alfvén units) on the single triad of wavevectors

    k1 = (1, 1),  k2 = (2, -1),  k3 = (3, 0),   k3 = k1 + k2,
    |k|^2 = 2, 5, 9.

    V1' = -2 nu V1 + 4 (V2 V3 - B2 B3)
    V2' = -5 nu V2 - 7 (V1 V3 - B1 B3)
    V3' = -9 nu V3 + 3 (V1 V2 - B1 B2)
    B1' = -2 mu B1 + 2 (V2 B3 - V3 B2)
    B2' = -5 mu B2 + 5 (V3 B1 - V1 B3)
    B3' = -9 mu B3 + 9 (V1 B2 - V2 B1)

plus a constant forcing c and an actuator B u on the right-hand side. The model is
kept in the Galerkin form

    a' = c + L a + Q(a, a) + B u,   L = -diag(nu |k|^2, mu |k|^2),

with Q_ijk symmetric in (j, k), so the true coefficients are available for the
trapping diagnostics (A^S = L^S - m^T Q), for coefficient errors and as a
known-answer model for control (`true_model`).

Conservation and power balance
------------------------------
Q is energy-preserving: a . Q(a, a) = 0 for every a. With nu = mu = 0, c = 0 and
u = 0 (the paper's test case) the system therefore conserves the energy
E = 1/2 sum(V^2 + B^2), as well as the cross-helicity H_c = sum(V B) and the
mean-square vector potential A = sum(B^2 / |k|^2); it is bounded but admits no
trapping region. In general

    dE/dt = a . (c + B u)  -  sum(nu |k|^2 V^2 + mu |k|^2 B^2)
            [injected]        [dissipated]

(`power_balance`). With nu, mu > 0 and no forcing, every trajectory decays to the
origin.

A driven, unstable equilibrium (the control testbed)
---------------------------------------------------
A constant forcing on a single mode holds a "laminar" equilibrium a* = -L^{-1} c on
that mode alone (Q(a*, a*) = 0, since Q has no squared terms). Forcing B2, the
middle magnetic mode, is the analogue of the equilibrium current that drives a
tearing mode: with a* = B2* e_B2, the (V3, B1) pair linearizes to

    [V3, B1]' = [[-9 nu, -3 B2*], [-2 B2*, -2 mu]] [V3, B1],

which is unstable once B2*^2 > 3 nu mu. The instability saturates at a second
equilibrium with V3, B1 != 0 and B2 lowered to the marginal value sqrt(3 nu mu),
the analogue of a saturated island. An actuator on B1 (current drive on the
unstable magnetic mode) can stabilize a*: `conf/data/triad.yaml` sets this up.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from romctl.polynomial import PolynomialModel, feature_names, monomial_powers
from romctl.systems.base import ControlFn, ODESystem, Trajectory
from romctl.systems.inputs import make_excitation

STATE_NAMES = ["V1", "V2", "V3", "B1", "B2", "B3"]
K_SQUARED = np.array([2.0, 5.0, 9.0])

# Quadratic terms as (equation i, coefficient c, j, k), meaning a_i' += c * a_j * a_k.
# Indices: V1..V3 -> 0..2, B1..B3 -> 3..5.
# fmt: off
_QUADRATIC_TERMS = [
    (0, 4.0, 1, 2), (0, -4.0, 4, 5),   # V1' = 4 (V2 V3 - B2 B3)
    (1, -7.0, 0, 2), (1, 7.0, 3, 5),   # V2' = -7 (V1 V3 - B1 B3)
    (2, 3.0, 0, 1), (2, -3.0, 3, 4),   # V3' = 3 (V1 V2 - B1 B2)
    (3, 2.0, 1, 5), (3, -2.0, 2, 4),   # B1' = 2 (V2 B3 - V3 B2)
    (4, 5.0, 2, 3), (4, -5.0, 0, 5),   # B2' = 5 (V3 B1 - V1 B3)
    (5, 9.0, 0, 4), (5, -9.0, 1, 3),   # B3' = 9 (V1 B2 - V2 B1)
]
# fmt: on


class TriadicMHD(ODESystem):
    """
    Triadic MHD model: 6 states, optional constant forcing and control input.

    Parameters
    ----------
    t0, t_end : float
        First and last sample time (inclusive).
    dt : float
        Sample spacing. The paper uses 1e-3.
    nu, mu : float
        Viscosity and resistivity. The paper's case is nu = mu = 0.
    forcing : sequence of 6 floats, optional
        Constant forcing c, in state order. Zero by default.
    input_modes : sequence of str, optional
        Modes driven by the control input, one input channel each (columns of the
        identity), e.g. `["B1"]`. Mutually exclusive with `input_matrix`. With
        neither, the system has no input.
    input_matrix : (6, n_control) nested sequence, optional
        General input matrix B.
    excitation : mapping, optional
        Open-loop input for `generate`, e.g. `{kind: steps, amplitude: 0.5, hold: 0.5}`
        (see `romctl.systems.inputs.make_excitation`). Each sampled trajectory draws
        its own; a single trajectory uses the draw from `input_seed`. Without it the
        input is zero in open loop.
    input_seed : int
        Seed of the excitation used by `generate()` without `u_fn`.
    x0 : sequence of 6 floats, optional
        Initial state (V1, V2, V3, B1, B2, B3) at t0. If omitted, drawn
        uniformly from [-ic_scale, ic_scale]^6 using `seed`.
    ic_scale : float
        Half-width of the random initial-condition box.
    seed : int, optional
        Seed for the random initial condition. Ignored when x0 is given.
    rtol, atol : float
        Solver tolerances. Tight by default: the inviscid invariants are a useful
        check on the data, and solver drift would show up as spurious dissipation.
    method : str
        `scipy.integrate.solve_ivp` method.
    """

    def __init__(
        self,
        t0: float = 0.0,
        t_end: float = 50.0,
        dt: float = 1e-3,
        nu: float = 0.0,
        mu: float = 0.0,
        forcing: Optional[Sequence[float]] = None,
        input_modes: Optional[Sequence[str]] = None,
        input_matrix: Optional[Sequence[Sequence[float]]] = None,
        excitation: Optional[Mapping] = None,
        input_seed: int = 0,
        x0: Optional[Sequence[float]] = None,
        ic_scale: float = 1.0,
        seed: Optional[int] = None,
        rtol: float = 1e-10,
        atol: float = 1e-12,
        method: str = "DOP853",
    ):
        if t_end <= t0:
            raise ValueError(f"t_end ({t_end}) must exceed t0 ({t0})")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if nu < 0 or mu < 0:
            raise ValueError(f"nu and mu must be non-negative, got nu={nu}, mu={mu}")

        self.t0 = float(t0)
        self.t_end = float(t_end)
        self.dt = float(dt)
        self.nu = float(nu)
        self.mu = float(mu)
        self.rtol = rtol
        self.atol = atol
        self.method = method
        self.ic_scale = float(ic_scale)

        if x0 is None:
            rng = np.random.default_rng(seed)
            self.x0 = rng.uniform(-ic_scale, ic_scale, size=6)
        else:
            self.x0 = np.asarray(x0, dtype=float)
            if self.x0.shape != (6,):
                raise ValueError(f"x0 must have 6 entries, got shape {self.x0.shape}")

        self.c = np.zeros(6) if forcing is None else np.asarray(forcing, dtype=float)
        if self.c.shape != (6,):
            raise ValueError(f"forcing must have 6 entries, got shape {self.c.shape}")
        self.B = self._input_matrix(input_modes, input_matrix)
        self.n_control = self.B.shape[1]
        self.L, self.Q = self._galerkin_coefficients(self.nu, self.mu)

        self.excitation = None if excitation is None else dict(excitation)
        if self.excitation is not None and self.n_control == 0:
            raise ValueError("excitation is set but the system has no input (set input_modes)")
        self.default_u_fn: Optional[ControlFn] = (
            None
            if self.excitation is None
            else self.sample_input(np.random.default_rng(input_seed))
        )

    # ------------------------------------------------------------------ model

    @staticmethod
    def _input_matrix(modes, matrix) -> np.ndarray:
        if modes is not None and matrix is not None:
            raise ValueError("set at most one of input_modes and input_matrix")
        if matrix is not None:
            B = np.asarray(matrix, dtype=float)
            if B.ndim != 2 or B.shape[0] != 6:
                raise ValueError(f"input_matrix must have shape (6, n_control), got {B.shape}")
            return B
        if modes is None:
            return np.zeros((6, 0))
        unknown = [m for m in modes if m not in STATE_NAMES]
        if unknown:
            raise ValueError(f"unknown input_modes {unknown}; expected names from {STATE_NAMES}")
        return np.eye(6)[:, [STATE_NAMES.index(m) for m in modes]]

    @staticmethod
    def _galerkin_coefficients(nu: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
        """L (6, 6) and Q (6, 6, 6) with Q[i, j, k] = Q[i, k, j]."""
        L = -np.diag(np.concatenate([nu * K_SQUARED, mu * K_SQUARED]))
        Q = np.zeros((6, 6, 6))
        for i, c, j, k in _QUADRATIC_TERMS:
            Q[i, j, k] += c / 2
            Q[i, k, j] += c / 2
        return L, Q

    def rhs(self, t: float, a: np.ndarray, u: np.ndarray) -> np.ndarray:
        V1, V2, V3, B1, B2, B3 = a
        nu, mu = self.nu, self.mu
        return (
            np.array(
                [
                    -2 * nu * V1 + 4 * (V2 * V3 - B2 * B3),
                    -5 * nu * V2 - 7 * (V1 * V3 - B1 * B3),
                    -9 * nu * V3 + 3 * (V1 * V2 - B1 * B2),
                    -2 * mu * B1 + 2 * (V2 * B3 - V3 * B2),
                    -5 * mu * B2 + 5 * (V3 * B1 - V1 * B3),
                    -9 * mu * B3 + 9 * (V1 * B2 - V2 * B1),
                ]
            )
            + self.c
            + self.B @ u
        )

    def galerkin_rhs(self, a: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        """c + L a + Q(a, a) + B u, for `a` (..., 6) and `u` (..., n_control)."""
        a = np.asarray(a, dtype=float)
        out = self.c + a @ self.L.T + np.einsum("ijk,...j,...k->...i", self.Q, a, a)
        if self.n_control:
            out = out + np.asarray(u, dtype=float) @ self.B.T
        return out

    def true_model(self) -> PolynomialModel:
        """The Galerkin form as a `PolynomialModel` on the full quadratic library in (a, u)."""
        return PolynomialModel.from_galerkin(self.c, self.L, self.Q, self.B)

    def laminar_equilibrium(self) -> np.ndarray:
        """
        a* = -L^{-1} c, an equilibrium under zero input when Q(a*, a*) = 0, e.g. when
        the forcing acts on a single mode. Needs nu, mu > 0.
        """
        if self.nu <= 0 or self.mu <= 0:
            raise ValueError("laminar_equilibrium needs nu, mu > 0")
        a = -self.c / np.diag(self.L)
        if not np.allclose(np.einsum("ijk,j,k->i", self.Q, a, a), 0):
            raise ValueError("-L^{-1} c is not an equilibrium: Q(a*, a*) != 0 for this forcing")
        return a

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-self.ic_scale, self.ic_scale, size=6)

    def sample_input(self, rng: np.random.Generator) -> Optional[ControlFn]:
        if self.excitation is None:
            return None
        return make_excitation(self.excitation, rng, self.t0, self.t_end, self.n_control)

    def generate(
        self, x0: Optional[np.ndarray] = None, u_fn: Optional[ControlFn] = None
    ) -> Trajectory:
        x0 = self.x0 if x0 is None else np.asarray(x0, dtype=float)
        if x0.shape != (6,):
            raise ValueError(f"x0 must have 6 entries, got shape {x0.shape}")
        if u_fn is not None and self.n_control == 0:
            raise ValueError("u_fn given but the system has no input (set input_modes)")
        if u_fn is None and self.n_control:
            u_fn = self.default_u_fn or _zero_input(self.n_control)
        t = self.sample_times()
        states = self.integrate(x0, t, u_fn)
        return Trajectory(
            t=t,
            states=states,
            state_shape=(6,),
            state_names=list(STATE_NAMES),
            u=None if u_fn is None else np.stack([u_fn(ti) for ti in t]),
            u_fn=u_fn,
        )

    # ------------------------------------------------------------ diagnostics

    @staticmethod
    def invariants(states: np.ndarray) -> dict[str, np.ndarray]:
        """
        Ideal invariants along a trajectory, shape (T,) each: energy E,
        cross-helicity H_c, mean-square vector potential A. Constant when
        nu = mu = 0 with no forcing or input; use on a fitted model's rollout to
        test what it conserves.
        """
        V, B = states[..., :3], states[..., 3:]
        return {
            "E": 0.5 * np.sum(V**2 + B**2, axis=-1),
            "H_c": np.sum(V * B, axis=-1),
            "A": np.sum(B**2 / K_SQUARED, axis=-1),
        }

    def power_balance(
        self, states: np.ndarray, u: Optional[np.ndarray] = None
    ) -> dict[str, np.ndarray]:
        """
        Terms of dE/dt = injected - dissipated along `states` (..., 6) with input
        `u` (..., n_control): injected power a . (c + B u) and dissipated power
        -a . L a >= 0. The quadratic part contributes nothing.
        """
        a = np.asarray(states, dtype=float)
        drive = np.broadcast_to(self.c, a.shape)
        if self.n_control:
            drive = drive + np.asarray(u, dtype=float) @ self.B.T
        return {
            "injected": np.sum(a * drive, axis=-1),
            "dissipated": -np.sum(a * (a @ self.L.T), axis=-1),
        }

    def coefficient_matrix(
        self, feature_names: Sequence[str], input_names: Optional[Sequence[str]] = None
    ) -> np.ndarray:
        """
        True coefficients in a PySINDy library's column order, shape
        (6, n_features), for E_m = ||Xi_true - Xi||_F / ||Xi_true||_F.

        `feature_names` is e.g. `PolynomialLibrary(degree=2).get_feature_names(
        STATE_NAMES)`: entries like "1", "V1", "V1^2", "V1 V2", and "V1 u0" with
        inputs, named `input_names` (default u0, u1, ...). Library terms absent
        from the true model get zero; a true term missing from the library raises,
        since E_m would then be silently wrong.
        """
        names = STATE_NAMES + list(input_names or [f"u{j}" for j in range(self.n_control)])
        index = {name: i for i, name in enumerate(names)}
        powers = np.zeros((len(feature_names), len(names)), dtype=int)
        for c, name in enumerate(feature_names):
            if name.strip() == "1":
                continue
            for tok in name.split():
                base, _, power = tok.partition("^")
                if base not in index:
                    raise KeyError(f"unrecognised feature {name!r}")
                powers[c, index[base]] += int(power) if power else 1
        try:
            return self.true_model().coefficients_on(powers)
        except KeyError as e:
            raise KeyError(f"a true term is not in the library: {e}") from e

    # ---------------------------------------------------------------- display

    def __str__(self, precision: int = 3) -> str:
        """True equations, formatted as `SINDy.print()` would print them."""
        input_names = [f"u{j}" for j in range(self.n_control)]
        powers = monomial_powers(6 + self.n_control, 2)
        names = feature_names(powers, STATE_NAMES, input_names)
        Xi = self.true_model().coefficients_on(powers)
        lines = []
        for i, row in enumerate(Xi):
            terms = [
                f"{c: .{precision}f} {n}" for c, n in zip(row, names) if np.round(c, precision) != 0
            ]
            eq = " + ".join(terms) if terms else f"{0: .{precision}f}"
            lines.append(f"({STATE_NAMES[i]})' = {eq}")
        return "\n".join(lines)


def _zero_input(n_control: int) -> ControlFn:
    zero = np.zeros(n_control)

    def fn(t: float) -> np.ndarray:
        return zero

    return fn
