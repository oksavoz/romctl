"""
Nonlinear model predictive control on a discrete-time model, in the spirit of
SINDy-MPC (Kaiser, Kutz & Brunton 2018).

At every control time the controller takes the measured state x_0 and solves

    min_{u_0..u_{N-1}}  sum_{k=1}^{N-1} |x_k - x_ref|_Q^2 + |x_N - x_ref|_P^2
                      + sum_{k=0}^{N-1} |u_k - u_ref|_R^2 + |u_k - u_{k-1}|_Rdu^2
    s.t.  x_{k+1} = F(x_k, u_k),   u_min <= u_k <= u_max,

then applies u_0 for one interval (zero-order hold) and repeats: receding horizon.
`F` is any `romctl.control.discrete.DiscreteModel`, so the same controller runs
on the true model, an identified SINDy model or DMDc. `u_{-1}` is the input applied
in the previous interval.

Differences from Kaiser et al., all standard:

- Solved with L-BFGS-B (box bounds) using the exact gradient of J, computed by the
  adjoint (backward) recursion through the model's step Jacobians, instead of
  SQP with finite-difference gradients. One forward and one backward sweep per
  gradient, whatever N is.
- Warm start from the previous solution shifted by one step.
- Optional terminal weight P (`terminal="lqr"`: the Riccati solution of the same
  model linearized at the target). A short horizon then approximates an infinite
  one near the target.
- Optional move blocking: only the first `n_free` inputs are free and the rest
  repeat the last free one (Kaiser et al.'s control horizon).

Per-step solve times and solver status are recorded (`stats`), since whether the
solve fits inside a control interval is itself a result.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from romctl.control.discrete import DiscreteModel
from romctl.control.lqr import dlqr, operating_point

# Returned as the cost of a prediction that overflowed, so the line search backs off.
_DIVERGED = 1e20


class MPCController:
    """
    Parameters
    ----------
    model : DiscreteModel
        Prediction model; its `dt` must equal the closed-loop control interval.
    x_ref : np.ndarray
        Target state. The input reference `u_ref` is the model's operating point
        there (`romctl.control.lqr.operating_point`).
    Q, R : np.ndarray
        State and input weights (n_x, n_x) and (n_u, n_u).
    horizon : int
        Prediction horizon N, in control intervals.
    u_min, u_max : np.ndarray, optional
        Input bounds.
    Rdu : np.ndarray, optional
        Weight on input increments.
    terminal : "lqr" | "Q" | None
        Terminal weight P: the model's LQR Riccati matrix at the target, Q, or zero.
    n_free : int, optional
        Number of free inputs (move blocking); None means all N.
    max_iter : int
        L-BFGS-B iteration cap per solve.
    """

    def __init__(
        self,
        model: DiscreteModel,
        x_ref: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        horizon: int,
        u_min: Optional[np.ndarray] = None,
        u_max: Optional[np.ndarray] = None,
        Rdu: Optional[np.ndarray] = None,
        terminal: Optional[str] = "lqr",
        n_free: Optional[int] = None,
        max_iter: int = 200,
    ):
        self.model = model
        self.x_ref = np.asarray(x_ref, dtype=float)
        self.Q = np.atleast_2d(Q).astype(float)
        self.R = np.atleast_2d(R).astype(float)
        self.Rdu = np.zeros_like(self.R) if Rdu is None else np.atleast_2d(Rdu).astype(float)
        self.N = int(horizon)
        self.n_free = self.N if n_free is None else min(int(n_free), self.N)
        self.max_iter = int(max_iter)
        n_u = model.n_u
        self.u_min = np.full(n_u, -np.inf) if u_min is None else np.broadcast_to(u_min, n_u)
        self.u_max = np.full(n_u, np.inf) if u_max is None else np.broadcast_to(u_max, n_u)

        self.u_ref, self.residual = operating_point(model, self.x_ref)
        if terminal == "lqr":
            _, A, B = model.step_jac(self.x_ref, self.u_ref)
            self.P = dlqr(A, B, self.Q, self.R)[1]
        elif terminal == "Q":
            self.P = self.Q
        elif terminal is None:
            self.P = np.zeros_like(self.Q)
        else:
            raise ValueError(f"terminal={terminal!r}; expected 'lqr', 'Q' or None")

        # Input k of the horizon is free input _block[k].
        self._block = np.minimum(np.arange(self.N), self.n_free - 1)
        self.reset()

    def reset(self) -> None:
        """Forget the warm start, the last input and the statistics."""
        self._plan = np.tile(np.clip(self.u_ref, self.u_min, self.u_max), (self.n_free, 1))
        self._u_prev = self._plan[0].copy()
        self.stats: list[dict] = []

    # ---------------------------------------------------------------- objective

    def cost_and_grad(self, x0: np.ndarray, free: np.ndarray) -> tuple[float, np.ndarray]:
        """J and dJ/d(free inputs) for the flattened free inputs, from state `x0`."""
        n_u = self.model.n_u
        u = free.reshape(self.n_free, n_u)[self._block]  # (N, n_u)
        xs, Fxs, Fus = [np.asarray(x0, dtype=float)], [], []
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(self.N):
                x_next, Fx, Fu = self.model.step_jac(xs[-1], u[k])
                xs.append(x_next)
                Fxs.append(Fx)
                Fus.append(Fu)
            e = np.stack(xs[1:]) - self.x_ref  # e[k] is x_{k+1} - x_ref
            du = u - np.vstack([self._u_prev, u[:-1]])
            dur = u - self.u_ref
            J = (
                np.einsum("ki,ij,kj->", e[:-1], self.Q, e[:-1])
                + e[-1] @ self.P @ e[-1]
                + np.einsum("ki,ij,kj->", dur, self.R, dur)
                + np.einsum("ki,ij,kj->", du, self.Rdu, du)
            )
        if not np.isfinite(J):
            return _DIVERGED, np.zeros_like(free)

        # Adjoint: lam = dJ/dx_{k+1}, swept backward.
        grad_u = 2 * dur @ self.R + 2 * du @ self.Rdu
        grad_u[:-1] -= 2 * du[1:] @ self.Rdu
        lam = 2 * self.P @ e[-1]
        for k in range(self.N - 1, -1, -1):
            grad_u[k] += Fus[k].T @ lam
            if k > 0:
                lam = 2 * self.Q @ e[k - 1] + Fxs[k].T @ lam
        grad_free = np.zeros((self.n_free, n_u))
        np.add.at(grad_free, self._block, grad_u)
        return float(J), grad_free.ravel()

    # ------------------------------------------------------------------ control

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        n_u = self.model.n_u
        warm = np.vstack([self._plan[1:], self._plan[-1:]]).ravel()
        bounds = list(zip(np.tile(self.u_min, self.n_free), np.tile(self.u_max, self.n_free)))
        start = time.perf_counter()
        res = minimize(
            lambda v: self.cost_and_grad(x, v),
            warm,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iter},
        )
        elapsed = time.perf_counter() - start
        ok = bool(np.isfinite(res.fun) and res.fun < _DIVERGED)
        plan = res.x.reshape(self.n_free, n_u) if ok else warm.reshape(self.n_free, n_u)
        self._plan = plan
        self._u_prev = plan[0].copy()
        self.stats.append(
            {
                "t": float(t),
                "solve_time_s": elapsed,
                "n_iter": int(res.nit),
                "cost": float(res.fun),
                "success": bool(res.success) and ok,
            }
        )
        return plan[0].copy()
