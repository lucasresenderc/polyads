import numpy as np
import pandas as pd
from .losses import SUPPORTED_LOSSES, resolve_loss
from .utils import _eval_trials


def _check_codes(df, index_columns):
    """The index columns must hold the integer codes 0, 1, ..., and each cell must have one row."""
    for column in index_columns:
        codes = df[column]
        if not pd.api.types.is_numeric_dtype(codes) or pd.api.types.is_bool_dtype(codes):
            raise TypeError(f"The column {column!r} must contain integer codes 0, 1, 2, ..., not names or "
                            f"dates. To create them: df[{column!r}], names = pd.factorize(df[{column!r}]).")
        if codes.isnull().any() or not np.isfinite(codes).all():
            raise ValueError(f"The column {column!r} contains NaN or infinite values.")
        if (codes != np.floor(codes)).any():
            raise ValueError(f"The column {column!r} contains codes that are not integers, "
                             f"such as {codes[codes != np.floor(codes)].iloc[0]}.")
        if (codes < 0).any():
            raise ValueError(f"The column {column!r} contains negative codes. pd.factorize() gives the code "
                             f"-1 to missing names: remove those rows first.")
        if (codes >= 2**31).any():
            raise ValueError(f"The column {column!r} contains codes above 2**31 - 1. "
                             f"Use the codes 0, 1, 2, ...")
    repeated = df.duplicated(index_columns)
    if repeated.any():
        cell = tuple(int(code) for code in df.loc[repeated.values, index_columns].iloc[0])
        raise ValueError(f"{int(repeated.sum())} rows repeat a cell that already has a row, such as {cell}. "
                         f"Each cell needs a single row. If its rows should be added up, use "
                         f"df.groupby({index_columns}, as_index=False).sum().")


def _check_array_covers(array, name, df, index_columns, allow_length_one):
    """Every code in the data must be a position of the array."""
    for d, column in enumerate(index_columns):
        largest = int(df[column].max())
        if largest >= array.shape[d] and not (allow_length_one and array.shape[d] == 1):
            raise ValueError(f"The column {column!r} contains the code {largest}, but {name} has length "
                             f"{array.shape[d]} along that index (axis {d}). Codes start at zero, so the "
                             f"largest one allowed is {array.shape[d] - 1}.")


def _validate_fit_inputs(df, beta_init, eval_X, X, loss, index_columns, value_column, trials=None):
    """
    Validate inputs for PolyadEstimator.fit.
    Raises ValueError or TypeError with clear messages if invalid.
    """
    cfg = resolve_loss(loss)

    # DataFrame check
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not isinstance(index_columns, list) or not index_columns:
        raise ValueError("index_columns must be a non-empty list of column names.")
    if len(index_columns) < 2:
        raise ValueError("index_columns must have at least 2 columns.")
    all_columns = set(df.columns)
    if not set(index_columns).issubset(all_columns):
        raise ValueError(f"Some index_columns {index_columns} are not in DataFrame columns {list(df.columns)}.")
    if value_column not in all_columns:
        raise ValueError(f"value_column '{value_column}' is not in DataFrame columns {list(df.columns)}.")
    if value_column in index_columns:
        raise ValueError("value_column cannot be one of the index_columns.")

    # Keep only relevant columns
    df = df[list(index_columns) + [value_column]].copy()

    _check_codes(df, list(index_columns))

    # Check for NaN or infinite values and negative values
    if not pd.api.types.is_numeric_dtype(df[value_column]):
        raise TypeError(f"The column {value_column!r} must contain numbers.")
    if df[value_column].isnull().any():
        raise ValueError(f"The column {value_column!r} contains NaN values.")
    if not np.isfinite(df[value_column]).all():
        raise ValueError(f"The column {value_column!r} contains infinite values.")
    if (df[value_column] < 0).any():
        raise ValueError(f"The column {value_column!r} contains negative values.")

    values = df[value_column].values

    if cfg["family"] == "qmle" and cfg["extensive_margin"]:
        if not np.all(np.equal(np.mod(values, 1), 0)):
            raise ValueError("bernoulli loss requires integer-valued outcomes.")
        if (values > 1).any():
            raise ValueError("bernoulli loss requires outcomes in {0, 1}.")
    elif cfg["dtype"] == np.int32:
        if not np.all(np.equal(np.mod(values, 1), 0)):
            raise ValueError("df contains non-integer values.")
    elif cfg["family"] == "gmm":
        pass

    # Only keep rows with nonzero values in the value column
    df = df[df[value_column] != 0].copy()
    if df.empty:
        raise ValueError(f"No row has a positive value in the column {value_column!r}, "
                         f"so there is nothing to estimate.")
    df[value_column] = df[value_column].astype(cfg["dtype"])

    if loss == "binomial":
        if trials is None:
            raise ValueError("binomial loss requires trials (scalar, array or callable).")
        if not callable(trials):
            array = np.asarray(trials, dtype=np.float64)
            if not np.isfinite(array).all() or (array < 0).any():
                raise ValueError("trials must be finite and non-negative.")
            if array.ndim > 0:
                if array.ndim != len(index_columns):
                    raise ValueError(f"trials has shape {array.shape}, but must have one axis for each of "
                                     f"the {len(index_columns)} indices.")
                _check_array_covers(array, "trials", df, index_columns, allow_length_one=False)
        if (df[value_column].values > _eval_trials(trials, df[list(index_columns)].values)).any():
            raise ValueError("binomial loss requires outcomes no larger than trials.")

    # beta_init check; None is replaced later by zeros, one per covariate
    if beta_init is None:
        pass
    elif np.isscalar(beta_init):
        beta_init = np.array([beta_init], dtype=np.float64)
    elif isinstance(beta_init, list):
        beta_init = np.array(beta_init, dtype=np.float64)
    elif isinstance(beta_init, np.ndarray):
        beta_init = np.array(beta_init, dtype=np.float64)
    else:
        raise TypeError("beta_init must be a numpy array, list, or scalar.")
    if beta_init is not None and beta_init.ndim != 1:
        raise ValueError("beta_init must be a 1D vector.")

    # X check
    if X is not None:
        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a numpy ndarray if provided.")
        if np.any(np.isnan(X)) or np.any(~np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values.")

    # eval_X check
    if eval_X is not None and not callable(eval_X):
        raise TypeError("eval_X must be callable if provided.")

    if loss not in SUPPORTED_LOSSES:
        raise ValueError(f"loss must be one of {SUPPORTED_LOSSES}, got '{loss}'")

    return df, beta_init
