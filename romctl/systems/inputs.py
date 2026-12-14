"""
Open-loop excitation inputs for identification.

SINDYc can only separate the effect of the input from the autonomous dynamics if
the input is persistently exciting: it must vary enough, and independently enough
of the state, over the training data. A single-frequency drive is not (its effect
can be absorbed into the state terms it correlates with); it is for validation
only. Two standard choices:

- `random_steps`: values drawn uniformly from `[-amplitude, amplitude]`, held for
  `hold` time units each. Zero-order hold, like a digital actuator, and a
  `PiecewiseConstantInput`, so integrators split at the switches. A finite-difference
  derivative taken across a switch mixes two inputs, so keep `hold` many samples long.
- `multisine`: a sum of `n_freqs` sines with random frequencies in
  `[f_min, f_max]` and random phases, scaled so that `|u| <= amplitude`. Smooth,
  so derivatives are clean.

Each draw takes its randomness from the generator it is given, so per-trajectory
inputs are reproducible from the same seeds as the initial states.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from romctl.systems.base import ControlFn, PiecewiseConstantInput

EXCITATION_KINDS = ("steps", "multisine")
_EXCITATION_KEYS = {
    "steps": {"amplitude", "hold"},
    "multisine": {"amplitude", "n_freqs", "f_min", "f_max"},
}


def random_steps(
    rng: np.random.Generator,
    t0: float,
    t_end: float,
    n_control: int,
    amplitude: float,
    hold: float,
) -> PiecewiseConstantInput:
    """Uniform random values on `[-amplitude, amplitude]`, switched every `hold` from `t0`."""
    if hold <= 0:
        raise ValueError(f"hold must be positive, got {hold}")
    n = int(np.ceil((t_end - t0) / hold)) + 1
    times = t0 + hold * np.arange(n)
    return PiecewiseConstantInput(times, rng.uniform(-amplitude, amplitude, size=(n, n_control)))


class Multisine:
    """
    u_j(t) = sum_k a_k sin(2 pi f_jk t + phi_jk), with sum_k a_k = amplitude, so
    |u_j| <= amplitude. Evaluated at absolute time.
    """

    def __init__(self, freqs: np.ndarray, phases: np.ndarray, amplitude: float):
        self.freqs = np.asarray(freqs, dtype=float)  # (n_control, n_freqs)
        self.phases = np.asarray(phases, dtype=float)
        self.amplitude = float(amplitude)

    def __call__(self, t: float) -> np.ndarray:
        n_freqs = self.freqs.shape[1]
        s = np.sin(2 * np.pi * self.freqs * t + self.phases)
        return self.amplitude / n_freqs * s.sum(axis=1)


def multisine(
    rng: np.random.Generator,
    n_control: int,
    amplitude: float,
    n_freqs: int = 5,
    f_min: float = 0.05,
    f_max: float = 1.0,
) -> Multisine:
    """Random frequencies uniform in `[f_min, f_max]` (cycles per time unit), random phases."""
    if not 0 < f_min <= f_max:
        raise ValueError(f"need 0 < f_min <= f_max, got f_min={f_min}, f_max={f_max}")
    freqs = rng.uniform(f_min, f_max, size=(n_control, n_freqs))
    phases = rng.uniform(0, 2 * np.pi, size=(n_control, n_freqs))
    return Multisine(freqs, phases, amplitude)


def make_excitation(
    spec: Mapping, rng: np.random.Generator, t0: float, t_end: float, n_control: int
) -> ControlFn:
    """
    Draw an excitation from a config mapping: `{kind: steps, amplitude, hold}` or
    `{kind: multisine, amplitude, n_freqs, f_min, f_max}`. Keys that belong to the
    other kind are ignored, so one config block can hold both and switch with
    `kind` alone; any other key raises.
    """
    params = dict(spec)
    kind = params.pop("kind", None)
    if kind not in EXCITATION_KINDS:
        raise ValueError(f"excitation kind {kind!r} is unknown; expected one of {EXCITATION_KINDS}")
    unknown = set(params) - set().union(*_EXCITATION_KEYS.values())
    if unknown:
        raise ValueError(f"unknown excitation keys {sorted(unknown)}")
    params = {k: v for k, v in params.items() if k in _EXCITATION_KEYS[kind]}
    if kind == "steps":
        return random_steps(rng, t0, t_end, n_control, **params)
    return multisine(rng, n_control, **params)
