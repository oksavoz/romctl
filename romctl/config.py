"""
Validate config file
"""

import logging

from omegaconf import DictConfig

from romctl.sindy import OPTIMIZERS
from romctl.visuals import ANIMATION_FORMATS, ANIMATION_STYLES

log = logging.getLogger(__name__)


def validate_config(cfg: DictConfig):
    _validate_data(cfg.data)
    _validate_reduction(cfg.reduction)
    _validate_sindy(cfg.sindy)
    _validate_outputs(cfg.outputs)

    if cfg.reduction.enabled and cfg.reduction.center and not cfg.sindy.library.include_bias:
        log.warning(
            "reduction.center=true but sindy.library.include_bias=false: a mean-shifted "
            "polynomial model generally needs a constant term (see romctl/pod.py)"
        )


def _validate_data(cfg: DictConfig):
    t0 = float(cfg.t0)
    train_start, train_end = float(cfg.train.start), float(cfg.train.end)

    if train_end <= train_start:
        raise ValueError(f"data.train.end={train_end} must be after data.train.start={train_start}")
    if train_start < t0:
        raise ValueError(f"data.train.start={train_start} is before data.t0={t0}")

    n_train = cfg.get("n_train", 1)
    n_test = cfg.get("n_test", None)
    if not isinstance(n_train, int) or n_train < 1:
        raise ValueError(f"data.n_train={n_train} must be a positive integer")
    if n_test is not None and (not isinstance(n_test, int) or n_test < 1):
        raise ValueError(f"data.n_test={n_test} must be a positive integer or null")
    held_out = n_test is not None

    if cfg.test is None:
        if held_out:
            raise ValueError(
                "data.n_test is set (held-out test trajectories) but data.test is null; "
                "give a test window, or set data.n_test=null for an in-sample check"
            )
        return
    test_start, test_end = float(cfg.test.start), float(cfg.test.end)
    if test_end <= test_start:
        raise ValueError(f"data.test.end={test_end} must be after data.test.start={test_start}")
    if test_start < t0:
        raise ValueError(f"data.test.start={test_start} is before data.t0={t0}")
    # Held-out test trajectories are different from the training ones, so the
    # windows may overlap in time.
    if not held_out and test_start < train_end:
        raise ValueError(
            f"data.test.start={test_start} overlaps the training window, which ends "
            f"at data.train.end={train_end}; set data.test=null for an in-sample check, or "
            "data.n_test to test on held-out trajectories"
        )


def _validate_reduction(cfg: DictConfig):
    if not cfg.enabled:
        return
    if (cfg.rank is None) == (cfg.energy_fraction is None):
        raise ValueError("set exactly one of reduction.rank and reduction.energy_fraction")
    if cfg.rank is not None and cfg.rank <= 0:
        raise ValueError(f"reduction.rank={cfg.rank} must be positive")
    if cfg.energy_fraction is not None and not (0.0 < float(cfg.energy_fraction) <= 1.0):
        raise ValueError(f"reduction.energy_fraction={cfg.energy_fraction} must be in (0, 1]")


def _validate_sindy(cfg: DictConfig):
    name = str(cfg.optimizer).lower()
    if name not in OPTIMIZERS:
        raise ValueError(
            f"sindy.optimizer={name!r} is unknown; expected one of {sorted(OPTIMIZERS)}"
        )
    if name not in cfg.optimizers:
        raise ValueError(
            f"sindy.optimizer={name!r} has no parameter block; add sindy.optimizers.{name} "
            "(it may be empty to use the pysindy defaults)"
        )
    if name == "trapping_sr3":
        if cfg.use_control:
            raise ValueError(
                "sindy.optimizer=trapping_sr3 does not support a control input; "
                "set sindy.use_control=false"
            )
        if cfg.library.degree != 2:
            raise ValueError(
                f"sindy.optimizer=trapping_sr3 requires a quadratic library; "
                f"sindy.library.degree={cfg.library.degree} must be 2"
            )


def _validate_outputs(cfg: DictConfig):
    if cfg.format not in ANIMATION_FORMATS:
        raise ValueError(
            f"outputs.format={cfg.format!r} is unknown; expected one of {ANIMATION_FORMATS}"
        )
    if cfg.style not in ANIMATION_STYLES:
        raise ValueError(
            f"outputs.style={cfg.style!r} is unknown; expected one of {ANIMATION_STYLES}"
        )
