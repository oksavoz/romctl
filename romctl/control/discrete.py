"""
Discrete-time models for control: x_{k+1} = F(x_k, u_k) over one control interval
`dt`, with the input held (zero-order hold), and the Jacobians F_x, F_u.

Every controller here works on this interface, so a controller built from the true
model, from an identified SINDy model or from DMDc runs the same code:

- `RK4Discretization(model, dt, n_sub)`: a continuous model (anything with
  `rhs(x, u)` and `jacobians(x, u)`, e.g. `romctl.polynomial.PolynomialModel`)
  advanced by `n_sub` classical RK4 substeps. Its Jacobians are those of the RK4
  map itself, so a gradient through a prediction is exact for the model being
  optimized rather than an approximation to the continuous one.
- `AffineModel(A, B, c)`: x_{k+1} = A x_k + B u_k + c, e.g. DMDc (`romctl.control.dmdc`).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class DiscreteModel(Protocol):
    n_x: int
    n_u: int
    dt: float

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """x_{k+1} from x_k (n_x,) and the held input u_k (n_u,)."""

    def step_jac(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x_{k+1}, dx_{k+1}/dx_k (n_x, n_x), dx_{k+1}/du_k (n_x, n_u))."""


class RK4Discretization:
    """
    Zero-order-hold discretization of a continuous model by `n_sub` RK4 substeps
    of `dt / n_sub`. Choose `n_sub` so the substep resolves the model's fastest
    time scale; an identified model can be stiffer than the plant.
    """

    def __init__(self, model, dt: float, n_sub: int = 1):
        if dt <= 0 or n_sub < 1:
            raise ValueError(f"need dt > 0 and n_sub >= 1, got dt={dt}, n_sub={n_sub}")
        self.model = model
        self.dt = float(dt)
        self.n_sub = int(n_sub)
        self.n_x = model.n_x
        self.n_u = model.n_u

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        f = self.model.rhs
        h = self.dt / self.n_sub
        x = np.asarray(x, dtype=float)
        for _ in range(self.n_sub):
            k1 = f(x, u)
            k2 = f(x + 0.5 * h * k1, u)
            k3 = f(x + 0.5 * h * k2, u)
            k4 = f(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def step_jac(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f, jac = self.model.rhs, self.model.jacobians
        h = self.dt / self.n_sub
        x = np.asarray(x, dtype=float)
        eye = np.eye(self.n_x)
        Fx, Fu = eye, np.zeros((self.n_x, self.n_u))
        for _ in range(self.n_sub):
            # Stage values and their derivatives with respect to the substep's
            # starting state (dkx) and the input (dku).
            k1 = f(x, u)
            A, B = jac(x, u)
            dk1x, dk1u = A, B
            x2 = x + 0.5 * h * k1
            k2 = f(x2, u)
            A, B = jac(x2, u)
            dk2x, dk2u = A @ (eye + 0.5 * h * dk1x), A @ (0.5 * h * dk1u) + B
            x3 = x + 0.5 * h * k2
            k3 = f(x3, u)
            A, B = jac(x3, u)
            dk3x, dk3u = A @ (eye + 0.5 * h * dk2x), A @ (0.5 * h * dk2u) + B
            x4 = x + h * k3
            k4 = f(x4, u)
            A, B = jac(x4, u)
            dk4x, dk4u = A @ (eye + h * dk3x), A @ (h * dk3u) + B
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            Sx = eye + h / 6 * (dk1x + 2 * dk2x + 2 * dk3x + dk4x)
            Su = h / 6 * (dk1u + 2 * dk2u + 2 * dk3u + dk4u)
            Fx, Fu = Sx @ Fx, Sx @ Fu + Su
        return x, Fx, Fu


class AffineModel:
    """x_{k+1} = A x_k + B u_k + c over one control interval `dt`."""

    def __init__(self, A: np.ndarray, B: np.ndarray, c: np.ndarray, dt: float):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.c = np.asarray(c, dtype=float)
        self.dt = float(dt)
        self.n_x, self.n_u = self.B.shape

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.A @ x + self.B @ u + self.c

    def step_jac(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.step(x, u), self.A, self.B


def rollout(model: DiscreteModel, x0: np.ndarray, u: np.ndarray) -> np.ndarray:
    """States x_0, ..., x_N under the inputs u_0, ..., u_{N-1} (N, n_u), shape (N + 1, n_x)."""
    xs = [np.asarray(x0, dtype=float)]
    with np.errstate(over="ignore", invalid="ignore"):
        for uk in u:
            xs.append(model.step(xs[-1], uk))
    return np.stack(xs)
