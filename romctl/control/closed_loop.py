"""
Closed-loop simulation: a controller acting on a plant through zero-order hold.

    for k = 0, 1, ..., T-2:
        u_k     = controller(t_k, x_k)
        x_{k+1} = system.step(x_k, u_k, t_k, t_{k+1} - t_k)   # u_k held on [t_k, t_{k+1})

The plant is any `DynamicalSystem` that implements `step`; the controller is any
callable `(t, state) -> u`. Neither knows about the other, so the same loop runs
an ODE plant (`ODESystem.step` integrates adaptively over the interval), a PDE
solver advanced in chunks, or an external code restarted once per control interval
(see `DynamicalSystem.step`). The input really is piecewise constant, which is what
a digital controller applies, and what an MPC model predicting with zero-order hold
assumes.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from romctl.systems.base import DynamicalSystem, Trajectory, sampled_control_fn

Controller = Callable[[float, np.ndarray], np.ndarray]


def zero_controller(n_control: int) -> Controller:
    """A controller that always returns zero input."""
    zero = np.zeros(n_control)

    def controller(t: float, state: np.ndarray) -> np.ndarray:
        return zero

    return controller


def simulate_closed_loop(
    system: DynamicalSystem,
    x0: np.ndarray,
    controller: Controller,
    t: np.ndarray,
    state_names: Optional[Sequence[str]] = None,
) -> Trajectory:
    """
    Run `controller` on `system` over the control grid `t` (absolute times).

    At each `t_k` the controller sees the state `x_k` and its output `u_k` is held
    over `[t_k, t_{k+1})`. The result is an ordinary `Trajectory`: states at the
    grid times, `u[k] = u_k` aligned with `t` as SINDy expects, and
    `u_fn = sampled_control_fn(t, u)`, which reproduces the applied input exactly.
    `u[-1]` is the controller's output at the final state, never applied, so that
    every sample has an input. Closed-loop data can be fit like open-loop data,
    although feedback makes the input correlated with the state (keep a dither on
    the input if the data is for identification).

    Replaying `u_fn` open loop (`ODESystem.integrate`, or `generate(x0, u_fn=...)`)
    reproduces the closed-loop states up to solver tolerance.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t must be a strictly increasing grid of at least two times")
    x = np.asarray(x0, dtype=float)
    states, inputs = [x], []
    for k in range(t.size):
        u = np.atleast_1d(np.asarray(controller(t[k], x), dtype=float))
        inputs.append(u)
        if k + 1 < t.size:
            x = np.asarray(system.step(x, u, t[k], t[k + 1] - t[k]), dtype=float)
            states.append(x)
    states = np.stack(states)
    u = np.stack(inputs)
    return Trajectory(
        t=t,
        states=states,
        state_shape=states.shape[1:],
        state_names=None if state_names is None else list(state_names),
        u=u,
        u_fn=sampled_control_fn(t, u),
    )
