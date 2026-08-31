import numpy as np


def fields_to_snapshot_matrix(fields: np.ndarray) -> np.ndarray:
    """
    Parameters
    ----------
    fields : np.ndarray, shape (T, C, ny, nx)

    Returns
    -------
    np.ndarray, shape (n_state, T) where n_state = C * ny * nx
    """
    T = fields.shape[0]
    return fields.reshape(T, -1).T


def snapshot_matrix_to_fields(X: np.ndarray, T: int, C: int, ny: int, nx: int) -> np.ndarray:
    """
    Parameters
    ----------
    X : np.ndarray, shape (n_state, T)

    Returns
    -------
    np.ndarray, shape (T, C, ny, nx)
    """
    return X.T.reshape(T, C, ny, nx)
