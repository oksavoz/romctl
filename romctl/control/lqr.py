"""
Discrete-time LQR on a model linearized at a target state.

`LQRController` holds a target `x_ref` with the feedforward input `u_ref` that
makes it a fixed point of the model (`operating_point`) and the feedback gain of
the model's linearization there:

    u = clip(u_ref - K (x - x_ref), u_min, u_max).

Built from the true model, an identified one or DMDc, the controller differs only
in (u_ref, A, B). Clipping to the actuator bounds is plain saturation: LQR knows
nothing of the bounds, so the comparison with MPC under the same bounds is fair to
the plant, not to the design.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import least_squares

from romctl.control.discrete import DiscreteModel


def dlqr(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gain K (u = -K x) and Riccati solution P of the infinite-horizon discrete LQR."""
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def operating_point(
    model: DiscreteModel, x_ref: np.ndarray, u_guess: Optional[np.ndarray] = None
) -> tuple[np.ndarray, float]:
    """
    The input that best holds `x_ref` fixed under the model, argmin_u
    |F(x_ref, u) - x_ref|, and the remaining residual norm. The residual is zero when
    `x_ref` is an equilibrium the model can hold; for an identified model it measures
    how far the target is from being one of its equilibria.
    """
    x_ref = np.asarray(x_ref, dtype=float)
    u0 = np.zeros(model.n_u) if u_guess is None else np.asarray(u_guess, dtype=float)

    def residual(u):
        return model.step(x_ref, u) - x_ref

    def jac(u):
        return model.step_jac(x_ref, u)[2]

    sol = least_squares(residual, u0, jac=jac, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return sol.x, float(np.linalg.norm(sol.fun))


class LQRController:
    """
    LQR about `x_ref` from `model`'s linearization at (x_ref, u_ref), saturated
    to `[u_min, u_max]`. Callable as a closed-loop controller `(t, x) -> u`.

    Attributes after construction: `u_ref`, `residual` (see `operating_point`),
    `A`, `B` (linearization), `K`, `P`, `eigs` (closed-loop eigenvalues of A - B K
    for the model, not the plant).
    """

    def __init__(
        self,
        model: DiscreteModel,
        x_ref: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        u_min: Optional[np.ndarray] = None,
        u_max: Optional[np.ndarray] = None,
    ):
        self.x_ref = np.asarray(x_ref, dtype=float)
        self.u_ref, self.residual = operating_point(model, self.x_ref)
        _, self.A, self.B = model.step_jac(self.x_ref, self.u_ref)
        self.K, self.P = dlqr(self.A, self.B, np.atleast_2d(Q), np.atleast_2d(R))
        self.eigs = np.linalg.eigvals(self.A - self.B @ self.K)
        self.u_min = -np.inf if u_min is None else np.asarray(u_min, dtype=float)
        self.u_max = np.inf if u_max is None else np.asarray(u_max, dtype=float)

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        u = self.u_ref - self.K @ (np.asarray(x, dtype=float) - self.x_ref)
        return np.clip(u, self.u_min, self.u_max)
