"""
Forced Duffing oscillator.

    x'' + delta * x' + alpha * x + beta * x^3 = gamma * cos(omega * t)

as a two-state system with state (x, v):

    x' = v
    v' = -delta * v - alpha * x - beta * x^3 + gamma * cos(omega * t)

The control input is defined as the *unit-amplitude* forcing shape,
u(t) = [cos(omega * t)], so that a fitted model recovers `gamma` as the
coefficient on u. (Folding gamma into u instead would force the true
coefficient to 1 and hide the amplitude from the identified equations.)

In general the input enters as `v' += gamma * u`, so `gamma` is the input gain.
`excitation` replaces the cosine with a persistently exciting open-loop input for
identification (`romctl/systems/inputs.py`), and in closed loop (`step`) `u` is
whatever the controller applies.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from romctl.polynomial import PolynomialModel
from romctl.systems.base import ControlFn, ODESystem, Trajectory
from romctl.systems.inputs import make_excitation


class DuffingSystem(ODESystem):
    """
    Parameters
    ----------
    delta : float
        Damping coefficient.
    alpha : float
        Linear stiffness. Negative gives the double-well regime.
    beta : float
        Cubic stiffness.
    gamma : float
        Forcing amplitude, i.e. the gain on the input u. Zero gives the unforced
        oscillator.
    omega : float
        Forcing frequency of the default input cos(omega t).
    x0 : Sequence[float]
        Initial state [x, v], at time `t0`.
    x0_range : Sequence[Sequence[float]]
        Box [[x_lo, x_hi], [v_lo, v_hi]] that `sample_initial_state` draws from
        uniformly, for multiple trajectories.
    t0 : float
        Start time of data generation (first sample time).
    t_end : float
        Final time (inclusive). The pipeline derives it from the train/test
        windows rather than reading it from the config.
    dt : float
        Sample spacing.
    method, rtol, atol : solver settings for the reference solution. Tight
        tolerances by default — this trajectory is the ground truth that the
        identified model is compared against.
    excitation : mapping, optional
        Open-loop input replacing cos(omega t), e.g. `{kind: steps, amplitude: 1.0,
        hold: 1.0}` (see `romctl.systems.inputs.make_excitation`). Each sampled
        trajectory draws its own; a single trajectory uses the draw from `input_seed`.
    input_seed : int
        Seed of the excitation used by `generate()` without `u_fn`.
    """

    n_control = 1

    def __init__(
        self,
        delta: float = 0.2,
        alpha: float = -1.0,
        beta: float = 1.0,
        gamma: float = 0.3,
        omega: float = 1.2,
        x0: Sequence[float] = (1.0, 0.0),
        x0_range: Sequence[Sequence[float]] = ((-2.0, 2.0), (-2.0, 2.0)),
        t0: float = 0.0,
        t_end: float = 50.0,
        dt: float = 0.01,
        method: str = "DOP853",
        rtol: float = 1.0e-10,
        atol: float = 1.0e-12,
        excitation: Optional[Mapping] = None,
        input_seed: int = 0,
    ):
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.omega = float(omega)
        self.x0 = np.asarray(x0, dtype=float)
        self.x0_range = np.asarray(x0_range, dtype=float)
        self.t0 = float(t0)
        self.t_end = float(t_end)
        self.dt = float(dt)
        self.method = method
        self.rtol = float(rtol)
        self.atol = float(atol)

        if self.x0.shape != (2,):
            raise ValueError(f"x0 must have shape (2,) for [x, v], got {self.x0.shape}")
        if self.x0_range.shape != (2, 2) or np.any(self.x0_range[:, 1] < self.x0_range[:, 0]):
            raise ValueError(f"x0_range must be [[x_lo, x_hi], [v_lo, v_hi]], got {x0_range}")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.t_end <= self.t0:
            raise ValueError("t_end must be greater than t0")

        self.excitation = None if excitation is None else dict(excitation)
        if self.excitation is None:
            self.default_u_fn: ControlFn = self.control_fn
        else:
            self.default_u_fn = make_excitation(
                self.excitation, np.random.default_rng(input_seed), self.t0, self.t_end, 1
            )

    def control_fn(self, t: float) -> np.ndarray:
        """Analytic control input at absolute time `t`, shape (1,)."""
        return np.array([np.cos(self.omega * t)])

    def rhs(self, t: float, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        x, v = state
        forcing = self.gamma * u[0]
        return np.array([v, -self.delta * v - self.alpha * x - self.beta * x**3 + forcing])

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.x0_range[:, 0], self.x0_range[:, 1])

    def sample_input(self, rng: np.random.Generator) -> Optional[ControlFn]:
        if self.excitation is None:
            return None
        return make_excitation(self.excitation, rng, self.t0, self.t_end, 1)

    def generate(
        self, x0: Optional[np.ndarray] = None, u_fn: Optional[ControlFn] = None
    ) -> Trajectory:
        x0 = self.x0 if x0 is None else np.asarray(x0, dtype=float)
        if x0.shape != (2,):
            raise ValueError(f"x0 must have shape (2,) for [x, v], got {x0.shape}")
        u_fn = self.default_u_fn if u_fn is None else u_fn
        t = self.sample_times()
        states = self.integrate(x0, t, u_fn)
        u = np.stack([u_fn(ti) for ti in t])

        return Trajectory(
            t=t,
            states=states,
            state_shape=(2,),
            state_names=["x", "v"],
            u=u,
            u_fn=u_fn,
        )

    def true_model(self) -> PolynomialModel:
        """The true vector field as a `PolynomialModel` over (x, v, u)."""
        return PolynomialModel.from_terms(
            n_x=2,
            n_u=1,
            terms=[
                (0, 1.0, (0, 1, 0)),
                (1, -self.alpha, (1, 0, 0)),
                (1, -self.delta, (0, 1, 0)),
                (1, -self.beta, (3, 0, 0)),
                (1, self.gamma, (0, 0, 1)),
            ],
        )

    def __str__(self) -> str:
        # Spelled as PySINDy prints a fitted model (x0, x1, u0; terms joined by
        # " + "), so the two can be compared line by line in the log.
        return (
            "(x0)' = 1.000 x1\n"
            f"(x1)' = {-self.alpha:.3f} x0 + {-self.delta:.3f} x1"
            f" + {-self.beta:.3f} x0^3 + {self.gamma:.3f} u0"
        )
