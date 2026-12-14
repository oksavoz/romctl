"""
Dynamic mode decomposition with control (Proctor, Brunton & Kutz 2016): the best
linear one-step map x_{k+1} = A x_k + B u_k (+ c) in least squares over snapshot
pairs. The linear baseline for control: LQR on DMDc is what an identified
nonlinear model has to beat.

The pairs must be one control interval apart, with `u_k` the input held over that
interval; subsample finer data to the control grid first. Pairs are formed within
each trajectory only. The optional constant `c` absorbs a constant forcing, whose
equilibrium is away from the origin.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from romctl.control.discrete import AffineModel


def fit_dmdc(
    x: Sequence[np.ndarray],
    u: Sequence[np.ndarray],
    dt: float,
    affine: bool = True,
    rank: Optional[int] = None,
) -> AffineModel:
    """
    Fit [A B c] to snapshot pairs.

    Parameters
    ----------
    x, u : sequences of arrays, shapes (T_i, n_x) and (T_i, n_u)
        States and inputs of each trajectory, sampled every `dt`.
    dt : float
        Sample spacing, which becomes the model's control interval.
    affine : bool
        Include the constant term c.
    rank : int, optional
        Truncate the SVD of the regressor [X; U; 1] to this rank, as in DMDc.
        None keeps the full least-squares solution.
    """
    rows_in, rows_out = [], []
    for xi, ui in zip(x, u):
        xi, ui = np.asarray(xi, dtype=float), np.asarray(ui, dtype=float)
        if ui.ndim == 1:
            ui = ui[:, None]
        cols = [xi[:-1], ui[:-1]] + ([np.ones((len(xi) - 1, 1))] if affine else [])
        rows_in.append(np.hstack(cols))
        rows_out.append(xi[1:])
    Omega, Y = np.vstack(rows_in), np.vstack(rows_out)
    U, s, Vt = np.linalg.svd(Omega, full_matrices=False)
    r = len(s) if rank is None else int(rank)
    G = (Vt[:r].T / s[:r]) @ (U[:, :r].T @ Y)  # (n_in, n_x)
    n_x, n_u = x[0].shape[1], rows_in[0].shape[1] - x[0].shape[1] - int(affine)
    A, B = G[:n_x].T, G[n_x : n_x + n_u].T
    c = G[-1] if affine else np.zeros(n_x)
    return AffineModel(A, B, c, dt)
