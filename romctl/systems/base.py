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
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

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
    `sample_initial_state` and passes it to `generate`.
    """

    @abstractmethod
    def generate(self, x0: Optional[np.ndarray] = None) -> Trajectory:
        """
        Produce one trajectory from the initial state `x0` at `t0`, or from the
        system's configured initial state when `x0` is None.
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

    def __str__(self) -> str:
        """
        The true equations, logged next to the fitted ones for comparison by eye.
        Subclasses with a known closed form should spell it as PySINDy would.
        """
        return type(self).__name__


def sampled_control_fn(t: np.ndarray, u: np.ndarray) -> ControlFn:
    """
    Build a `u_fn` from a sampled control input, for sources whose control is
    measured rather than known in closed form. Uses zero-order hold. Clamps to
    endpoints when `t` is outside sampled range.
    """
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    if u.shape[0] != t.shape[0]:
        raise ValueError(f"u has {u.shape[0]} samples but t has {t.shape[0]}")

    def fn(tq: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(t, tq, side="right") - 1, 0, t.shape[0] - 1))
        return u[i]

    return fn
