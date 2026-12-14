"""
Dataset construction: instantiate the configured system, generate its
trajectories, and cut the train and test windows out of them.

Train on [train.start, train.end], forecast over [test.start, test.end]. Both are
in time units rather than step counts — a window of N steps is meaningless without
dt, and a training window shorter than a forcing period cannot distinguish the
control input from a constant term.

Two ways to split train from test:

- Same trajectories (`n_test: null`, the default): `n_train` trajectories, each
  cut into a training window and a later test window. The windows may be
  separated by a gap but must not overlap: error over fitted samples is an
  in-sample number, not a forecast. `test: null` asks for exactly that, over the
  training windows, as a sanity check.
- Held-out trajectories (`n_test` set): `n_train` training and `n_test` test
  trajectories from different initial states. The train window cuts the former
  and the test window the latter; the windows may overlap in time, since the
  trajectories are different.

With a single trajectory (`n_train: 1, n_test: null`) the system starts from its
configured initial state. Otherwise every initial state is drawn with
`DynamicalSystem.sample_initial_state`, from independent streams per split, so
the test set does not change when `n_train` does, and the first `n` training
trajectories are the same for every `n_train >= n`. A system with an excitation
input (`DynamicalSystem.sample_input`) draws each trajectory's input from the
same stream, after its initial state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from romctl.systems.base import DynamicalSystem, Trajectory

log = logging.getLogger(__name__)

# SeedSequence stream ids for the two splits.
_TRAIN_STREAM, _TEST_STREAM = 0, 1


@dataclass(frozen=True)
class Window:
    """
    Inclusive time window `[start, end]`, named after its key under `data`.
    Validated against the rest of the config in romctl/config.py.
    """

    name: str
    start: float
    end: float

    @classmethod
    def from_cfg(cls, name: str, cfg: DictConfig) -> "Window":
        return cls(name, float(cfg.start), float(cfg.end))

    def cut(self, traj: Trajectory) -> Trajectory:
        try:
            return traj.window(self.start, self.end)
        except ValueError as e:
            raise ValueError(f"data.{self.name}: {e}") from e


@dataclass(frozen=True)
class Dataset:
    """
    Train and test windows of the generated trajectories. All keep absolute time
    and their full-trajectory `u_fn`. `test is train` for an in-sample check.
    """

    system: DynamicalSystem
    train: list[Trajectory]
    test: list[Trajectory]
    held_out: bool


class DatasetFactory:
    """Builds a `Dataset` from the `data` config node."""

    # Keys under `data` that describe the experiment rather than the system: read
    # here and withheld from the system's __init__.
    EXPERIMENT_KEYS = ("train", "test", "n_train", "n_test", "trajectory_seed")

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.t0 = float(cfg.t0)
        self.train = Window.from_cfg("train", cfg.train)
        self.test: Optional[Window] = (
            None if cfg.test is None else Window.from_cfg("test", cfg.test)
        )
        self.n_train = int(cfg.get("n_train", 1))
        n_test = cfg.get("n_test", None)
        self.n_test: Optional[int] = None if n_test is None else int(n_test)
        self.trajectory_seed = int(cfg.get("trajectory_seed", 0))

    @property
    def held_out(self) -> bool:
        return self.n_test is not None

    @property
    def t_end(self) -> float:
        """
        End of the last window. A gap between the windows is still integrated,
        since the forecast starts from the true state.
        """
        return self.train.end if self.test is None else max(self.train.end, self.test.end)

    def _generate(self, system: DynamicalSystem, stream: int, n: int) -> list[Trajectory]:
        trajs = []
        for i in range(n):
            rng = np.random.default_rng([self.trajectory_seed, stream, i])
            x0 = system.sample_initial_state(rng)
            # Drawn after x0 from the same stream, so initial states don't depend on
            # whether the system has an excitation input.
            u_fn = system.sample_input(rng)
            trajs.append(system.generate(x0) if u_fn is None else system.generate(x0, u_fn=u_fn))
        return trajs

    def build(self) -> Dataset:
        system_cfg = OmegaConf.masked_copy(
            self.cfg, [k for k in self.cfg if k not in self.EXPERIMENT_KEYS]
        )
        system = hydra.utils.instantiate(system_cfg, t_end=self.t_end)
        log.info("True system:\n%s", system)

        n_total = self.n_train + (self.n_test or 0)
        log.debug("Generating %d trajectories with %s...", n_total, type(system).__name__)
        if self.n_train == 1 and not self.held_out:
            train_trajs = [system.generate()]
        else:
            train_trajs = self._generate(system, _TRAIN_STREAM, self.n_train)

        train = [self.train.cut(tr) for tr in train_trajs]
        # Forecasts start from the true state at the first test time and run over the
        # window's absolute times, so a control input keeps its correct phase.
        if self.held_out:
            test = [self.test.cut(tr) for tr in self._generate(system, _TEST_STREAM, self.n_test)]
        elif self.test is None:
            test = train
        else:
            test = [self.test.cut(tr) for tr in train_trajs]

        log.info(
            "Dataset: %d train / %d test trajectories (%s)",
            len(train),
            len(test),
            "held-out" if self.held_out else "same trajectories",
        )
        return Dataset(system=system, train=train, test=test, held_out=self.held_out)
