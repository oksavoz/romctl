"""
Data generation interface.

A data source (generated or loaded) produces a `Trajectory`: states sampled on a
time grid, plus an optional control input. Two representations of the control are
carried, because they are needed at different stages:

- `u`   : the control sampled on `t`, shape (T, n_control). This is what
          `pysindy.SINDy.fit(x, t, u=u)` consumes — fitting is a regression over
          the recorded samples, so it only needs the control at sample times.
- `u_fn`: a callable `t -> (n_control,)`. Needed during integration, because an
          adaptive solver evaluates the right-hand side at internal times that
          are not on the sample grid.

Generated systems supply `u_fn` analytically (exact at any t). For a control
known only as samples, build one with `sampled_control_fn`.

Both are open loop: the input is a function of time, fixed before integration.
For feedback, a system also implements `step` (advance one control interval with
the input held), which `romctl.control.closed_loop.simulate_closed_loop` drives
with a controller `u = controller(t, state)`. `ODESystem` provides `step` and
open-loop integration for any system given as an ODE `x' = rhs(t, x, u)`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
from scipy.integrate import solve_ivp

ControlFn = Callable[[float], np.ndarray]


@dataclass(frozen=True)
class Trajectory:
    """
    One sampled trajectory of a dynamical system.

    Attributes
    ----------
    t : np.ndarray
        Sample times, shape (T,). Absolute time — never re-based to 0 for a
        sub-window, since a control input's phase depends on absolute time.
    states : np.ndarray
        States, shape (T, *state_shape).
    state_shape : tuple[int, ...]
        Shape of a single state. `(2,)` for the Duffing oscillator,
        `(C, ny, nx)` for a gridded PDE field.
    state_names : list[str], optional
        Names of the state components (only for small, non-gridded states).
    u : np.ndarray, optional
        Control input sampled on `t`, shape (T, n_control).
    u_fn : Callable[[float], np.ndarray], optional
        Control input as a function of absolute time, returning (n_control,).
    """

    t: np.ndarray
    states: np.ndarray
    state_shape: tuple[int, ...]
    state_names: Optional[list[str]] = None
    u: Optional[np.ndarray] = None
    u_fn: Optional[ControlFn] = None

    @property
    def n_time(self) -> int:
        return int(self.states.shape[0])

    @property
    def n_state(self) -> int:
        return int(np.prod(self.state_shape))

    @property
    def n_control(self) -> int:
        return 0 if self.u is None else int(self.u.shape[1])

    @property
    def is_gridded(self) -> bool:
        """True when a single state is a (C, ny, nx) field, i.e. plottable as an image."""
        return len(self.state_shape) == 3

    def time_slice(self, start: int, stop: Optional[int] = None) -> "Trajectory":
        """
        Sub-window by sample index. `t` keeps its absolute values and `u_fn` is
        carried over unchanged, so the control phase stays correct.
        """
        sl = slice(start, stop)
        return replace(
            self,
            t=self.t[sl],
            states=self.states[sl],
            u=None if self.u is None else self.u[sl],
        )

    def window(self, start: float, end: float) -> "Trajectory":
        """
        Sub-window by time, covering `start <= t <= end`. Bounds carry a small
        tolerance, so a bound that lands on the grid is not lost to floating-point
        error in `t`.
        """
        tol = 1e-6 * float(self.t[1] - self.t[0])
        i = int(np.searchsorted(self.t, float(start) - tol, side="left"))
        j = int(np.searchsorted(self.t, float(end) + tol, side="right"))
        if j - i < 2:
            raise ValueError(
                f"window [{start}, {end}] contains {j - i} samples; "
                f"trajectory spans t=[{self.t[0]}, {self.t[-1]}]"
            )
        return self.time_slice(i, j)


class DynamicalSystem(ABC):
    """
    A source of trajectories. Parameters are set in `__init__` (Hydra
    instantiates concrete subclasses via `_target_`), and `generate()` returns
    the sampled trajectory.

    `__init__` must accept `t0` (first sample time, where the initial state
    applies) and `t_end` (last sample time). The pipeline derives `t_end` from
    the train/test windows rather than reading it from the config.

    For more than one trajectory, `DatasetFactory` draws each initial state with
    `sample_initial_state` (and, for a system with an excitation input, each
    input with `sample_input`) and passes it to `generate`.
    """

    @abstractmethod
    def generate(self, x0: Optional[np.ndarray] = None) -> Trajectory:
        """
        Produce one trajectory from the initial state `x0` at `t0`, or from the
        system's configured initial state when `x0` is None.

        Systems with a control input also accept a keyword `u_fn` that replaces
        their configured open-loop input; `DatasetFactory` passes the one drawn by
        `sample_input`.
        """

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        """
        Draw a random initial state, in the form `generate(x0=...)` accepts. Needed
        only for multiple trajectories (`data.n_train > 1` or `data.n_test` set).
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot sample initial states, so it supports a single "
            "trajectory only (data.n_train=1, data.n_test=null)"
        )

    def sample_input(self, rng: np.random.Generator) -> Optional[ControlFn]:
        """
        Draw a random open-loop input for one trajectory, passed to
        `generate(x0, u_fn=...)`. None (the default) keeps the system's configured
        input for every trajectory.
        """
        return None

    def step(self, state: np.ndarray, u: np.ndarray, t: float, dt: float) -> np.ndarray:
        """
        Advance the plant from `state` at absolute time `t` to `t + dt` with the
        input `u` (n_control,) held constant: one zero-order-hold control interval.
        This is the closed-loop interface (see
        `romctl.control.closed_loop.simulate_closed_loop`).

        The plant owns its integrator: `dt` is the control interval, not a solver
        step. An ODE plant integrates adaptively over the interval (`ODESystem`).
        A PDE plant plugs in the same way. A pseudo-spectral solver takes its own
        `dt / dt_sim` internal steps with the actuator term frozen at `u`. An external
        code is run for one chunk, or restarted from the previous chunk's dump, with
        `u` written into its source or boundary settings. The state returned is what
        the closed loop records and hands to the controller, e.g. a `(C, ny, nx)`
        field; a controller that works in reduced coordinates encodes it itself.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement step(), so it cannot run in closed loop"
        )

    def __str__(self) -> str:
        """
        The true equations, logged next to the fitted ones for comparison by eye.
        Subclasses with a known closed form should spell it as PySINDy would.
        """
        return type(self).__name__


class ODESystem(DynamicalSystem):
    """
    A system given by an ODE `x' = rhs(t, x, u)` on a flat state, integrated with
    `scipy.integrate.solve_ivp`. Provides open-loop integration under a known
    input (`integrate`) and the closed-loop `step`.

    Subclasses implement `rhs` and set `t0`, `t_end`, `dt`, `n_control` and the
    solver settings `method`, `rtol`, `atol`.
    """

    t0: float
    t_end: float
    dt: float
    n_control: int
    method: str
    rtol: float
    atol: float

    @abstractmethod
    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Time derivative at time `t`, state `x` (n_state,) and input `u` (n_control,)."""

    def sample_times(self) -> np.ndarray:
        """Sample grid `t0, t0 + dt, ..., t_end`."""
        n = int(round((self.t_end - self.t0) / self.dt)) + 1
        return self.t0 + self.dt * np.arange(n, dtype=float)

    def integrate(
        self, x0: np.ndarray, t: np.ndarray, u_fn: Optional[ControlFn] = None
    ) -> np.ndarray:
        """
        States at the absolute times `t`, shape (T, n_state), from `x0` at `t[0]`
        under the open-loop input `u_fn` (zero input when None).

        A `PiecewiseConstantInput` is integrated one constant piece at a time with
        the input frozen on each. Across a switch an adaptive solver would
        otherwise take a step that straddles the jump, or evaluate its last stage
        just past it, and pay for it in accuracy or step rejections.
        """
        t = np.asarray(t, dtype=float)
        x = np.asarray(x0, dtype=float)
        if u_fn is None:
            u_fn = PiecewiseConstantInput([t[0]], np.zeros((1, self.n_control)))
        if isinstance(u_fn, PiecewiseConstantInput):
            edges = u_fn.switch_times_in(t[0], t[-1])
            pieces = [(a, b, u_fn(a)) for a, b in zip(edges[:-1], edges[1:])]
        else:
            pieces = [(t[0], t[-1], None)]

        out = np.empty((t.size, x.size))
        out[0] = x
        for a, b, u in pieces:

            def fun(s, y, u=u):
                return self.rhs(s, y, u_fn(s) if u is None else u)

            idx = np.nonzero((t > a) & (t <= b))[0]
            t_eval = t[idx]
            if t_eval.size == 0 or t_eval[-1] < b:
                t_eval = np.append(t_eval, b)  # the next piece starts from the state at b
            sol = solve_ivp(
                fun, (a, b), x, t_eval=t_eval, method=self.method, rtol=self.rtol, atol=self.atol
            )
            if not sol.success:
                raise RuntimeError(f"{type(self).__name__} integration failed: {sol.message}")
            out[idx] = sol.y[:, : idx.size].T
            x = sol.y[:, -1]
        return out

    def step(self, state: np.ndarray, u: np.ndarray, t: float, dt: float) -> np.ndarray:
        u = np.asarray(u, dtype=float).reshape(self.n_control)
        sol = solve_ivp(
            lambda s, y: self.rhs(s, y, u),
            (t, t + dt),
            np.asarray(state, dtype=float),
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
        )
        if not sol.success:
            raise RuntimeError(f"{type(self).__name__} step failed at t={t}: {sol.message}")
        return sol.y[:, -1]


class PiecewiseConstantInput:
    """
    A zero-order-hold input, callable as a `u_fn`: `values[i]` is held on
    `[times[i], times[i+1])`. Outside the sampled range the first or last value
    is held (clamped, never extrapolated).

    Its switch times are known, so `ODESystem.integrate` can integrate between
    them rather than across a jump.
    """

    def __init__(self, times: np.ndarray, values: np.ndarray):
        self.times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
        self.values = values[:, None] if values.ndim == 1 else values
        if self.values.shape[0] != self.times.shape[0]:
            raise ValueError(
                f"values has {self.values.shape[0]} samples but times has {self.times.shape[0]}"
            )
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be strictly increasing")

    def __call__(self, tq: float) -> np.ndarray:
        i = np.searchsorted(self.times, tq, side="right") - 1
        return self.values[int(np.clip(i, 0, self.times.shape[0] - 1))]

    def switch_times_in(self, start: float, end: float) -> np.ndarray:
        """`start`, the switch times strictly inside `(start, end)`, and `end`."""
        inner = self.times[(self.times > start) & (self.times < end)]
        return np.concatenate([[start], inner, [end]])


def sampled_control_fn(t: np.ndarray, u: np.ndarray) -> PiecewiseConstantInput:
    """
    Build a `u_fn` from a sampled control input, for sources whose control is
    measured rather than known in closed form. Uses zero-order hold. Clamps to
    endpoints when `t` is outside sampled range.
    """
    return PiecewiseConstantInput(t, u)
