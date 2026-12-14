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

    def _stages(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One step: the new state, and the RK4 stage points of each substep (n_sub, 4, n_x)."""
        f = self.model.rhs
        h = self.dt / self.n_sub
        points = []
        for _ in range(self.n_sub):
            k1 = f(x, u)
            x2 = x + 0.5 * h * k1
            k2 = f(x2, u)
            x3 = x + 0.5 * h * k2
            k3 = f(x3, u)
            x4 = x + h * k3
            k4 = f(x4, u)
            points.append((x, x2, x3, x4))
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x, np.array(points)

    def _step_jacobians(self, points: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Step Jacobians from stage points (..., n_sub, 4, n_x) and inputs (..., n_u),
        shapes (..., n_x, n_x) and (..., n_x, n_u). The model Jacobians at all stage
        points are evaluated in one batched call, then chained through the RK4
        stages: dk/dx and dk/du of each stage with respect to the substep's start.
        """
        A, B = self.model.jacobians(points, u[..., None, None, :])
        h = self.dt / self.n_sub
        eye = np.eye(self.n_x)
        batch = points.shape[:-3]
        Fx = np.broadcast_to(eye, batch + (self.n_x, self.n_x))
        Fu = np.zeros(batch + (self.n_x, self.n_u))
        for s in range(self.n_sub):
            A1, A2, A3, A4 = (A[..., s, i, :, :] for i in range(4))
            B1, B2, B3, B4 = (B[..., s, i, :, :] for i in range(4))
            dk2x, dk2u = A2 @ (eye + 0.5 * h * A1), A2 @ (0.5 * h * B1) + B2
            dk3x, dk3u = A3 @ (eye + 0.5 * h * dk2x), A3 @ (0.5 * h * dk2u) + B3
            dk4x, dk4u = A4 @ (eye + h * dk3x), A4 @ (h * dk3u) + B4
            Sx = eye + h / 6 * (A1 + 2 * dk2x + 2 * dk3x + dk4x)
            Su = h / 6 * (B1 + 2 * dk2u + 2 * dk3u + dk4u)
            Fx, Fu = Sx @ Fx, Sx @ Fu + Su
        return Fx, Fu

    def step_jac(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        x_next, points = self._stages(x, u)
        Fx, Fu = self._step_jacobians(points, u)
        return x_next, Fx, Fu

    def rollout_jac(
        self, x0: np.ndarray, u: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched `rollout_jac` (see the module function): one Jacobian call for all steps."""
        xs, points = [np.asarray(x0, dtype=float)], []
        u = np.asarray(u, dtype=float)
        for uk in u:
            x, p = self._stages(xs[-1], uk)
            xs.append(x)
            points.append(p)
        Fx, Fu = self._step_jacobians(np.stack(points), u)
        return np.stack(xs), Fx, Fu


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


def rollout_jac(
    model: DiscreteModel, x0: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    States x_0..x_N (N + 1, n_x) under inputs u (N, n_u), with the step Jacobians
    dx_{k+1}/dx_k (N, n_x, n_x) and dx_{k+1}/du_k (N, n_x, n_u). Uses the model's
    own batched version when it has one.
    """
    if hasattr(model, "rollout_jac"):
        return model.rollout_jac(x0, u)
    xs, Fxs, Fus = [np.asarray(x0, dtype=float)], [], []
    for uk in u:
        x, Fx, Fu = model.step_jac(xs[-1], uk)
        xs.append(x)
        Fxs.append(Fx)
        Fus.append(Fu)
    return np.stack(xs), np.stack(Fxs), np.stack(Fus)
