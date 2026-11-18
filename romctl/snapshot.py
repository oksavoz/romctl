import numpy as np


def states_to_snapshot_matrix(states: np.ndarray) -> np.ndarray:
    """
    Flatten a time series of states into a snapshot matrix.

    Parameters
    ----------
    states : np.ndarray, shape (T, *state_shape)
        e.g. (T, 2) for a two-state ODE, (T, C, ny, nx) for a gridded field.

    Returns
    -------
    np.ndarray, shape (n_state, T) where n_state = prod(state_shape)
    """
    T = states.shape[0]
    return states.reshape(T, -1).T


def snapshot_matrix_to_states(X: np.ndarray, state_shape: tuple[int, ...]) -> np.ndarray:
    """
    Parameters
    ----------
    X : np.ndarray, shape (n_state, T)
    state_shape : tuple[int, ...]
        Shape of a single state, e.g. (2,) or (C, ny, nx).

    Returns
    -------
    np.ndarray, shape (T, *state_shape)
    """
    return X.T.reshape(-1, *state_shape)
