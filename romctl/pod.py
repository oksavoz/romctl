"""
POD utilities based on SVD, and the optional reduction between the state space
and the space SINDy fits in.

`compute_pod` computes a POD basis from a snapshot matrix and returns:
- Truncated left singular vectors U_r
- Singular values s
- Time coefficients A such that X ≈ U_r @ A

`build_reduction` wraps it behind one interface (`Reduction`), so the pipeline
body stays linear:

- POD  : mean-centre (optionally), project onto the leading POD modes.
- none : identity. SINDy fits the raw state.

Centring is deliberately tied to POD and never applied on the identity path: a
shift x = y + m destroys sparsity in a polynomial model (x^3 expands to
y^3 + 3my^2 + 3m^2y + m^3) and introduces a constant term, so the raw-state fit
that is supposed to recover the true equations must not be shifted. When
centring *is* applied, the feature library generally needs a bias term
(sindy.library.include_bias); the pipeline warns if it is off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from omegaconf import DictConfig


@dataclass(frozen=True)
class PODResult:
    """
    Result of a POD computation.

    Attributes
    ----------
    U : np.ndarray
        POD spatial modes of shape (n_state, r).
    s : np.ndarray
        Singular values of length min(n_state, M).
    A : np.ndarray
        POD coefficients of shape (r, M) satisfying X ≈ U @ A.
    r : int
        Selected rank.
    energy_fraction : float
        Fraction of snapshot energy captured by the selected rank.
    """

    U: np.ndarray
    s: np.ndarray
    A: np.ndarray
    r: int
    energy_fraction: float


def select_rank(
    s: np.ndarray,
    rank: Optional[int],
    energy_fraction: Optional[float],
) -> int:
    """
    Select POD rank from singular values.

    Parameters
    ----------
    s : np.ndarray
        Singular values.
    rank : int, optional
        Fixed rank selection.
    energy_fraction : float, optional
        Target cumulative energy fraction in (0, 1].

    Exactly one of `rank` and `energy_fraction` must be given, in range; this is
    checked against the config in romctl/config.py.

    Returns
    -------
    int
        Selected rank r.
    """
    if rank is not None:
        return min(rank, s.shape[0])

    ef = float(energy_fraction)
    energy = s**2
    cum = np.cumsum(energy)
    total = cum[-1]
    if total <= 0:
        return 1

    r = int(np.searchsorted(cum / total, ef, side="left") + 1)
    return max(1, min(r, s.shape[0]))


def compute_pod(
    X: np.ndarray,
    rank: Optional[int],
    energy_fraction: Optional[float],
) -> PODResult:
    """
    Compute POD via SVD on the snapshot matrix X.

    Convention:
        X has shape (n_state, M)
        X ≈ U_r @ A
    where:
        U_r has shape (n_state, r)
        A has shape (r, M)

    Parameters
    ----------
    X : np.ndarray
        Snapshot matrix of shape (n_state, M).
    rank : int, optional
        Fixed rank r.
    energy_fraction : float, optional
        Target cumulative energy fraction.

    Returns
    -------
    PODResult
        POD basis and coefficients.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D of shape (n_state, M)")

    U, s, Vt = np.linalg.svd(X, full_matrices=False)

    r = select_rank(s, rank=rank, energy_fraction=energy_fraction)
    U_r = U[:, :r]

    # X ≈ U_r @ (diag(s_r) @ Vt_r)
    s_r = s[:r]
    Vt_r = Vt[:r, :]
    A = s_r[:, None] * Vt_r

    energy = s**2
    captured = float(np.sum(energy[:r]))
    total = float(np.sum(energy))
    frac = 0.0 if total <= 0 else captured / total

    return PODResult(U=U_r, s=s, A=A, r=r, energy_fraction=frac)


def project_onto_pod(
    U: np.ndarray,
    X: np.ndarray,
    mean_state: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Project snapshots onto a POD basis. Inverse of `reconstruct_from_pod`.

    Parameters
    ----------
    U : np.ndarray
        POD basis of shape (n_state, r).
    X : np.ndarray
        Snapshot matrix of shape (n_state, M).
    mean_state : np.ndarray, optional
        Mean state vector of shape (n_state,). Subtracted first if provided.

    Returns
    -------
    np.ndarray
        Coefficients of shape (r, M).
    """
    if mean_state is not None:
        X = X - mean_state[:, None]
    return U.T @ X


def reconstruct_from_pod(
    U: np.ndarray,
    A: np.ndarray,
    mean_state: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Reconstruct snapshots from POD basis and coefficients.

    Parameters
    ----------
    U : np.ndarray
        POD basis of shape (n_state, r).
    A : np.ndarray
        Coefficients of shape (r, M).
    mean_state : np.ndarray, optional
        Mean state vector of shape (n_state,). Added back if provided.

    Returns
    -------
    np.ndarray
        Reconstructed snapshot matrix of shape (n_state, M).
    """
    X_hat = U @ A
    if mean_state is not None:
        X_hat = X_hat + mean_state[:, None]
    return X_hat


@dataclass(frozen=True)
class Reduction:
    """
    A fitted reduction: POD when `U` is set, identity otherwise.

    Attributes
    ----------
    latent_dim : int
        r, the dimension SINDy fits in (n_state for the identity).
    U : np.ndarray, optional
        POD basis of shape (n_state, r). None for the identity.
    mean_state : np.ndarray, optional
        Mean state of shape (n_state,), subtracted by `encode`. None if not centred.
    energy_fraction : float, optional
        Snapshot energy captured by the basis. None for the identity.
    """

    latent_dim: int
    U: Optional[np.ndarray] = None
    mean_state: Optional[np.ndarray] = None
    energy_fraction: Optional[float] = None

    @property
    def centered(self) -> bool:
        """Whether `encode` subtracts a mean state."""
        return self.mean_state is not None

    def encode(self, X: np.ndarray) -> np.ndarray:
        """(n_state, M) snapshot matrix -> (r, M) latent coefficients."""
        return X if self.U is None else project_onto_pod(self.U, X, self.mean_state)

    def decode(self, A: np.ndarray) -> np.ndarray:
        """(r, M) latent coefficients -> (n_state, M) snapshot matrix."""
        return A if self.U is None else reconstruct_from_pod(self.U, A, self.mean_state)

    @property
    def info(self) -> dict:
        """Serialisable description, recorded in metrics.json."""
        if self.U is None:
            return {"kind": "none", "latent_dim": self.latent_dim}
        return {
            "kind": "pod",
            "latent_dim": self.latent_dim,
            "energy_fraction": float(self.energy_fraction),
            "centered": self.centered,
        }


def build_reduction(X: np.ndarray, cfg: DictConfig) -> Reduction:
    """
    Build a reduction fitted on the snapshot matrix `X` of shape (n_state, M).
    """
    if not cfg.enabled:
        return Reduction(latent_dim=int(X.shape[0]))

    mean_state = np.mean(X, axis=1) if cfg.center else None
    X_fit = X if mean_state is None else X - mean_state[:, None]

    pod = compute_pod(X_fit, rank=cfg.rank, energy_fraction=cfg.energy_fraction)
    return Reduction(
        latent_dim=pod.r,
        U=pod.U,
        mean_state=mean_state,
        energy_fraction=pod.energy_fraction,
    )
