import numpy as np


def get_bar_description(beta, num_polyads, grad_norm=None, det=None):
    """
    Return a string description for the progress bar.
    Shows beta[0], gradient norm, and hessian determinant if provided.
    """
    desc = f"{num_polyads} polyads | beta[0]: {beta[0]:.3f}"
    if grad_norm is not None:
        desc += f" | grad_norm: {grad_norm:.2e}"
    if det is not None:
        desc += f" | det: {det:.2e}"
    return desc


def _get_keys_values(Y):
    """Sort and extract keys and values from Y array."""
    D = Y.shape[1] - 1
    Y_sorted = Y[np.lexsort([Y[:,d] for d in range(D-1, -1, -1)])]

    i_1s = np.unique(Y_sorted[:,0])
    keys = [Y_sorted[ Y_sorted[:,0] == i_1 , 1:D] for i_1 in i_1s]
    values = [Y_sorted[ Y_sorted[:,0] == i_1 , D] for i_1 in i_1s]
    return i_1s, keys, values


def _eval_trials(trials, keys):
    """Number of trials N_i at each row of keys, for scalar, array or callable trials."""
    if callable(trials):
        return np.array([trials(key) for key in keys], dtype=np.float64)
    trials = np.asarray(trials, dtype=np.float64)
    if trials.ndim == 0:
        return np.full(len(keys), trials)
    return trials[tuple(np.asarray(keys, dtype=np.int64).T)]


def _eval_cells(eval_X, kwargs, batched, cells, p=None, finite=True):
    """
    Covariates of some cells, from the function given by the user.

    Parameters
    ----------
    batched : bool
        Whether eval_X receives an array of cells, one per row, instead of a single cell.
    cells : np.ndarray
        Indices of the cells (shape: [n, D]).
    p : int, optional
        Number of covariates. By default, as many as eval_X returns.
    finite : bool, optional
        Whether NaN and infinite values give an error.

    Returns
    -------
    np.ndarray
        Covariates in double precision (shape: [n, p]).
    """
    n = len(cells)
    if batched:
        parts = []
        for start in range(0, n, 1000000):  # in parts, to limit what eval_X keeps in memory
            part = cells[start:start + 1000000]
            x = np.asarray(eval_X(part.copy(), **kwargs), dtype=np.float64)
            if x.shape == (len(part),) and p in (None, 1):  # a single covariate
                x = x[:, None]
            if x.ndim != 2 or len(x) != len(part) or x.shape[1] != (x.shape[1] if p is None else p):
                raise ValueError(f"With eval_X_batched=True, eval_X receives an array with one cell per row and "
                                 f"must return one row of covariates per cell. For {len(part)} cells it returned "
                                 f"an array of shape {x.shape}" + ("." if p is None else
                                 f" instead of {(len(part), p)}."))
            parts.append(x)
        values = np.concatenate(parts)
    else:
        rows = []
        for cell in cells:
            x = np.asarray(eval_X(cell.copy(), **kwargs), dtype=np.float64).ravel()
            if p is not None and x.size != p:
                raise ValueError(f"eval_X returned {x.size} values for the cell {tuple(cell.tolist())}, "
                                 f"but there are {p} coefficients.")
            rows.append(x)
        values = np.array(rows)
    if finite and not np.isfinite(values).all():
        k = np.flatnonzero(~np.isfinite(values).all(axis=1))[0]
        raise ValueError(f"eval_X returned a value that is NaN or infinite for the cell "
                         f"{tuple(cells[k].tolist())}: {values[k].tolist()}.")
    return values
