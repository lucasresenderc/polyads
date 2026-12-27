import time
import numpy as np
import pandas as pd
from .polyad_eval import (
    _evaluate_polyad_losses, _evaluate_polyad_gmm,
    _evaluate_loss, _compute_polyad_pairwise_covariance
)
from .pooling import find_polyads, cross_covariance
from .utils import get_bar_description
from .losses import resolve_loss


# Some linear algebra libraries raise floating point flags with ordinary matrices. Results that are not
# finite are detected in _invertible.
_quiet = np.errstate(divide="ignore", over="ignore", invalid="ignore")


@_quiet
def _determinant(matrix: np.ndarray) -> float:
    return np.linalg.det(matrix)


@_quiet
def _separate_coefficients(polyads: list, levels: np.ndarray) -> bool:
    """
    Whether the contrasts of the covariates over the polyads can tell all the coefficients apart.

    It fails if a covariate cancels in every polyad, up to the rounding of 32-bit numbers, or if the
    contrasts are collinear. The answer does not depend on the units of the covariates.
    """
    n = sum(s.size for s in polyads)
    products = sum(s.X_xis.T @ s.X_xis for s in polyads) / n
    spread = np.sqrt(np.diag(products))
    if (spread <= 1e-5 * levels).any():
        return False
    return np.linalg.eigvalsh(products / np.outer(spread, spread))[0] > 1e-10


@_quiet
def _invertible(jacobian: np.ndarray, symmetric: bool) -> bool:
    """Whether a Newton step can be taken, for covariates of size about one."""
    if not np.isfinite(jacobian).all():
        return False
    if not symmetric:
        return np.linalg.svd(jacobian, compute_uv=False)[-1] > 1e-8
    diagonal = np.diag(jacobian)
    if (diagonal <= 1e-8).any():
        return False
    sizes = np.sqrt(diagonal)
    return np.linalg.eigvalsh(jacobian / np.outer(sizes, sizes))[0] > 1e-10


@_quiet
def _newton_step(
    beta: np.ndarray,
    jacobian: np.ndarray,
    vector: np.ndarray,
    max_step: float,
    invertible: bool,
) -> tuple:
    """
    Take one damped Newton step: beta <- beta - clip(G^{-1} vector, max_step).
    """
    update_direction = np.linalg.solve(jacobian, vector) if invertible else vector
    update_norm = np.linalg.norm(update_direction)
    if update_norm > max_step:
        update_direction = update_direction / update_norm * max_step
        update_norm = max_step
    return beta - update_direction, update_norm


@_quiet
def _sandwich_variance(
    p: int,
    polyads: list,
    plug_in: list,
    jacobian: np.ndarray,
) -> np.ndarray:
    """
    Covariance of the score sandwiched by the inverse Jacobian/Hessian.

    polyads holds one PolyadSet per comparison and plug_in the scalar score of its polyads. The
    covariance adds up the pairs within each comparison and those between comparisons.
    """
    num_polyads = sum(s.size for s in polyads)
    covariance_matrix = 0.0
    for s, values in zip(polyads, plug_in):
        covariance_matrix = covariance_matrix + _compute_polyad_pairwise_covariance(
            s.K, p, num_polyads, s.codes, s.cells, s.n_cells, values, s.X_xis)
    if len(polyads) > 1:
        scores = [s.X_xis.astype(np.float64) * values[:, None] for s, values in zip(polyads, plug_in)]
        covariance_matrix = covariance_matrix + cross_covariance(polyads, scores) / num_polyads**2
    inv_jacobian = np.linalg.inv(jacobian)
    return inv_jacobian @ covariance_matrix @ inv_jacobian.T


# Main fitting routine for PolyadEstimator
def _fit_polyad_estimator(
    beta: np.ndarray,
    df: pd.DataFrame,
    X,
    max_iter: int = 100,
    tol: float = 1e-4,
    max_step: float = 1.0,
    use_tqdm: bool = False,
    loss: str = "poisson_multiclass",
    max_n_polyads: int = 1e7,
    trials=None,
    comparisons: list = None,
    X_positions: list = None,
) -> dict:
    """
    Fit the polyad model using iterative optimization.

    Parameters
    ----------
    beta : np.ndarray
        Initial parameter vector for the model.
    df : pd.DataFrame
        One row per link: the index columns, then the outcome.
    X : np.ndarray or callable
        Covariates: an array with one axis per index and a last axis for the covariates, or a
        function that receives the cells (shape: [n, D]) and p, and returns an array [n, p].
    max_iter : int, optional
        Maximum number of optimization iterations (default: 100).
    tol : float, optional
        The search stops when the length of a step falls below it (default: 1e-4). Steps are measured
        after dividing each covariate by a power of 8 that makes its size about one.
    max_step : float, optional
        Maximum allowed step size for parameter updates (default: 1.0).
    use_tqdm : bool, optional
        Whether to display a progress bar using tqdm (default: False).
    loss : str, optional
        Loss function name. Supported: 'poisson_binary', 'poisson_multiclass',
        'poisson_binary_balanced', 'bernoulli', 'binomial', 'gmm_unleveled', 'gmm_leveled'.
        (default: 'poisson_multiclass')
    max_n_polyads : int, optional
        Maximum number of polyads to consider (default: 1e7).
    trials : int, np.ndarray or callable, optional
        Known number of trials N_i, used only by the 'binomial' loss.
    comparisons : list, optional
        Groups of index positions that move together, one tuple of groups per comparison, as given
        by choose_comparisons. By default each index is its own group.
    X_positions : list, optional
        Set of index positions with which each covariate varies (default: all).

    Returns
    -------
    dict
        Dictionary containing the results of the optimization, including:
        - 'beta': Final parameter vector
        - 'converged': Whether convergence was achieved
        - 'loss': Final loss value
        - 'score': Gradient at solution
        - 'hessian': Hessian matrix at solution
        - 'det': Determinant of Hessian
        - 'singular': Whether the coefficients could not be told apart
        - 'limit_reached': Whether the search for polyads stopped at max_n_polyads
        - 'iterations': Number of iterations performed
        - 'var': Estimated parameter covariance matrix
        - 'n_polyads': Number of polyads used
        - 'time': Total runtime in seconds
    """

    num_pos_edges = len(df)
    if use_tqdm:
        from tqdm import tqdm
        progress_bar = tqdm(total=max_iter, desc=f"Gathering polyads over {num_pos_edges}² pairs of edges")

    ts = time.time()
    D: int = len(df.columns) - 1  # Polyad dimension
    p: int = beta.size

    cfg = resolve_loss(loss)
    is_gmm = cfg["family"] == "gmm"

    if comparisons is None:
        comparisons = [tuple((d,) for d in range(D))]
    if X_positions is None:
        X_positions = [frozenset(range(D))] * p
    polyads, levels, limit_reached = find_polyads(
        df.iloc[:, :D].values.astype(np.int64), df.iloc[:, D].values, comparisons, X_positions,
        X, p, max_n_polyads, cfg["extensive_margin"],
        trials=trials if loss == "binomial" else None, keep_sums=is_gmm)
    # The binomial loss adds one dimension to each polyad: success or failure
    extra = 1 if loss == "binomial" else 0

    num_polyads: int = sum(s.size for s in polyads)
    weights = [s.size / num_polyads for s in polyads]  # objectives are means over all polyads

    if num_polyads == 0:
        if use_tqdm:
            progress_bar.close()
        return {
            "beta": beta,
            "converged": False,
            "loss": np.inf,
            "score": np.full(p, np.inf),
            "hessian": np.full((p, p), np.inf),
            "det": np.inf,
            "iterations": 0,
            "var": np.full((p, p), np.inf),
            "n_edges": num_pos_edges,
            "n_polyads": 0,
            "singular": False,
            "limit_reached": limit_reached,
            "time": time.time() - ts
        }

    # Covariates are divided by a power of 8, so that their size is about one and neither the steps nor
    # the checks depend on their units. Division by a power of 8 is exact, and results are scaled back.
    scale = 8.0**np.round(np.log2(np.where(levels > 0, levels, 1.0)) / 3)
    if (scale != 1).any():
        for q in polyads:
            q.X_xis /= scale
            if is_gmm:
                q.S_plus /= scale
                q.S_minus /= scale
    beta = beta * scale
    separate = _separate_coefficients(polyads, levels / scale)
    if is_gmm:  # typical size of the moments, which depends on the units of the outcome
        size = sum(np.exp(np.log(q.Y_xis[:, q.signs == 1]).sum(axis=1)).sum()
                   + np.prod(q.Y_xis[:, q.signs == -1], axis=1).sum() for q in polyads) / num_polyads

    iteration = 0
    while True:
        iteration += 1

        # Per-polyad scores, and the mean loss, score and Hessian. For GMM, the moment and its Jacobian
        if is_gmm:
            parts = [_evaluate_polyad_gmm(
                q.K, q.Y_xis, q.S_plus, q.S_minus, q.X_xis, q.M_xis, beta, cfg["leveled"]) for q in polyads]
            score, hessian = (sum(w * part[k] for w, part in zip(weights, parts)) for k in range(2))
            plug_in = [part[2] for part in parts]
            invertible = separate and _invertible(hessian / size, symmetric=False)
        else:
            plug_in, parts = [], []
            for q in polyads:
                log_likelihoods, expectations, variances = _evaluate_polyad_losses(
                    q.K + extra, q.Y_xis, q.X_xis, q.m_xis, q.M_xis, beta, cfg["kernel"])
                parts.append(_evaluate_loss(p, q.X_xis, log_likelihoods, expectations, variances))
                plug_in.append(expectations)
            loss_val, score, hessian = (sum(w * part[k] for w, part in zip(weights, parts)) for k in range(3))
            invertible = separate and _invertible(hessian, symmetric=True)

        beta, update_norm = _newton_step(beta, hessian, score, max_step, invertible)

        if use_tqdm:
            progress_bar.update(1)
            progress_bar.set_description(get_bar_description(
                beta / scale, num_polyads, grad_norm=np.linalg.norm(score), det=_determinant(hessian)))

        converged = bool(invertible and update_norm < tol)
        if converged or not invertible or iteration >= max_iter:
            break

    var = np.full((p, p), np.inf)
    if invertible:
        if use_tqdm:
            progress_bar.set_description(f"Looping over {num_polyads} polyads to evaluate the variance")
        var = _sandwich_variance(p, polyads, plug_in, hessian) / np.outer(scale, scale)
    if use_tqdm:
        progress_bar.close()

    score = score * scale
    hessian = hessian * np.outer(scale, scale)
    det = _determinant(hessian)
    return {
        "beta": beta / scale,
        "converged": converged,
        "loss": np.linalg.norm(score)**2 if is_gmm else loss_val,
        "score": score,
        "hessian": hessian,
        "det": abs(det) if is_gmm else det,
        "singular": not invertible,
        "limit_reached": limit_reached,
        "iterations": iteration,
        "var": var,
        "n_edges": num_pos_edges,
        "n_polyads": num_polyads,
        "time": time.time() - ts
    }
