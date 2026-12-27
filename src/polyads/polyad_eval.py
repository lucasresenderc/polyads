import numpy as np
from ._compile import jit
from .losses import _compute_polyad_loss, _compute_polyad_gmm_moment
from .polyad_utils import _generate_polyad_sign_patterns


@jit
def _sum_over_cells(cells: np.ndarray, values: np.ndarray, signs: np.ndarray) -> tuple:
    """
    Sums of the covariates over the cells of each polyad with positive and with negative sign.

    Parameters
    ----------
    cells : np.ndarray
        Numbers of the cells of each polyad (shape: [n_polyads, 2**D]).
    values : np.ndarray
        Covariates of each cell (shape: [n_cells, p]).

    Returns
    -------
    tuple
        (S_plus, S_minus), of shape [n_polyads, p]. The contrast of a polyad is S_plus - S_minus.
    """
    p = values.shape[1]
    S_plus = np.zeros((cells.shape[0], p))
    S_minus = np.zeros((cells.shape[0], p))
    for i in range(cells.shape[0]):
        for c in range(cells.shape[1]):
            S = S_plus if signs[c] > 0 else S_minus
            for q in range(p):
                S[i, q] += values[cells[i, c], q]
    return S_plus, S_minus


@jit
def _evaluate_polyad_losses(
    D: int,
    Y_xis: np.ndarray,
    X_xis: np.ndarray,
    m_xis: np.ndarray,
    M_xis: np.ndarray,
    beta: np.ndarray,
    loss: str
) -> tuple:
    """
    Evaluate all polyads at a given parameter vector beta.

    Parameters
    ----------
    D : int
        Polyad dimension.
    Y_xis : np.ndarray
        Matrix of observed counts for each polyad (shape: [n_polyads, 2**D]).
    X_xis : np.ndarray
        Feature matrix for all polyads (shape: [n_polyads, p]).
    m_xis : np.ndarray
        Minimum positive counts for each polyad.
    M_xis : np.ndarray
        Minimum negative counts for each polyad.
    beta : np.ndarray
        Parameter vector.
    loss : str
        Loss function name. Supported: 'multiclass', 'binary', 'binary_balanced'

    Returns
    -------
    tuple
        (log_likelihoods, expectations, variances) for all polyads.
    """
    num_polyads = m_xis.size
    log_likelihoods = np.empty(num_polyads)
    expectations = np.empty(num_polyads)
    variances = np.empty(num_polyads)
    _, signs = _generate_polyad_sign_patterns(D)
    for i in range(num_polyads):
        log_likelihood, expectation, variance = _compute_polyad_loss(
            Y_xis[i], m_xis[i], M_xis[i], signs, X_xis[i] @ beta, loss
        )
        log_likelihoods[i] = log_likelihood
        expectations[i] = expectation
        variances[i] = variance
    return log_likelihoods, expectations, variances


@jit
def _evaluate_polyad_gmm(
    D: int,
    Y_xis: np.ndarray,
    S_plus: np.ndarray,
    S_minus: np.ndarray,
    X_xis: np.ndarray,
    M_xis: np.ndarray,
    beta: np.ndarray,
    leveled: bool,
) -> tuple:
    """
    Evaluate the aggregated GMM moment vector and its Jacobian at beta.

    s(beta) = mean_i X_xis[i] * g_i(beta)            (p-vector)
    G(beta) = mean_i outer(X_xis[i], dg_i(beta))     (p x p Jacobian)

    Returns
    -------
    tuple
        (s, G, g_is) where g_is holds the per-polyad scalar moment (used by
        the variance computation).
    """
    num_polyads = M_xis.size
    p = beta.size
    _, signs = _generate_polyad_sign_patterns(D)
    power_D = 2 ** D

    s = np.zeros(p)
    G = np.zeros((p, p))
    g_is = np.empty(num_polyads)

    for i in range(num_polyads):
        has_B = M_xis[i] != 0
        logA = 0.0
        logB = 0.0
        for c in range(power_D):
            if signs[c] > 0:
                logA += np.log(Y_xis[i, c])
            elif has_B:
                logB += np.log(Y_xis[i, c])

        g, dg = _compute_polyad_gmm_moment(
            logA, logB, has_B, S_plus[i], S_minus[i], beta, leveled
        )
        g_is[i] = g

        pw = i / (i + 1)
        cw = 1 / (i + 1)
        s = s * pw + X_xis[i] * g * cw
        G = G * pw + (X_xis[i][:, None] * dg[None, :]) * cw

    return s, G, g_is


@jit
def _exact_link_covariance(D: int, p: int, alternates: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """
    Sum of w_ab * outer(scores[a], scores[b]) over all pairs (a, b) of polyads through one
    link, where w_ab = 2^-(number of equal alternates).

    Few polyads are compared pair by pair. For many, the sum is reorganized so that its cost
    grows with the number of polyads instead of the number of pairs.

    Two polyads through a link that have k equal alternates share 2^k links, so w_ab makes
    each pair count once over all links. Writing 2^-1{equal} = 1 - 1{equal}/2 in each
    dimension and expanding the product over d gives

        w_ab = sum over subsets S of the dimensions of (-1/2)^|S| * 1{alternates equal in S},

    and for each S the sum over pairs is a sum of squares of group totals.

    Parameters
    ----------
    alternates : np.ndarray
        Second index of each polyad in each dimension (shape: [n, D]).
    scores : np.ndarray
        Contribution of each polyad to the score (shape: [n, p]).
    """
    n = scores.shape[0]
    cov_term = np.zeros((p, p))

    if n <= 2**(D + 1):
        for a in range(n):
            for b in range(a + 1):
                n_equal = 0
                for d in range(D):
                    n_equal += alternates[a, d] == alternates[b, d]
                for q in range(p):
                    for r in range(p):
                        cross = scores[a, q] * scores[b, r]
                        if b < a:
                            cross += scores[b, q] * scores[a, r]
                        cov_term[q, r] += cross / 2**n_equal
        return cov_term

    # labels[S] numbers the groups of polyads with equal alternates in S (bit d of S: dimension d)
    labels = np.zeros((2**D, n), dtype=np.int64)
    for S in range(2**D):
        n_groups = 1
        if S > 0:
            d = 0
            while S >> (d + 1):
                d += 1
            keys = labels[S - 2**d] * (np.int64(alternates[:, d].max()) + 1) + alternates[:, d]
            order = np.argsort(keys)
            for k in range(1, n):
                n_groups += keys[order[k]] != keys[order[k-1]]
                labels[S, order[k]] = n_groups - 1
        totals = np.zeros((n_groups, p))
        for k in range(n):
            for q in range(p):
                totals[labels[S, k], q] += scores[k, q]
        sign = 1.0
        for d in range(D):
            if (S >> d) & 1:
                sign *= -0.5
        for g in range(n_groups):
            for q in range(p):
                for r in range(p):
                    cov_term[q, r] += sign * totals[g, q] * totals[g, r]
    return cov_term


@jit
def _compute_polyad_pairwise_covariance(
    D: int,
    p: int,
    num_polyads: int,
    codes: np.ndarray,
    cells: np.ndarray,
    n_cells: int,
    expectations: np.ndarray,
    X_xis: np.ndarray,
) -> np.ndarray:
    """
    Exact covariance of the score: each pair of polyads sharing a cell counts once.

    Parameters
    ----------
    D : int
        Polyad dimension.
    p : int
        Features dimension.
    num_polyads : int
        Number of polyads by which the score is divided.
    codes : np.ndarray
        The two values of each polyad in each dimension (shape: [n_polyads, D, 2]).
    cells : np.ndarray
        Numbers of the cells of each polyad, from 0 to n_cells - 1 (shape: [n_polyads, 2**D]).
    expectations : np.ndarray
        Expected values for each polyad.
    X_xis : np.ndarray
        Feature matrix for all polyads (shape: [n_polyads, p]).

    Returns
    -------
    np.ndarray
        Covariance matrix (shape: [p, p]).
    """
    grid, _ = _generate_polyad_sign_patterns(D)
    n, n_corners = cells.shape

    # Polyads of each cell: rows[starts[c]:starts[c + 1]] holds polyad * n_corners + corner
    starts = np.zeros(n_cells + 1, dtype=np.int64)
    for i in range(n):
        for j in range(n_corners):
            starts[cells[i, j] + 1] += 1
    starts = np.cumsum(starts)
    free = starts.copy()
    rows = np.empty(n * n_corners, dtype=np.int64)
    for i in range(n):
        for j in range(n_corners):
            rows[free[cells[i, j]]] = i * n_corners + j
            free[cells[i, j]] += 1

    covariance_matrix = np.zeros((p, p))
    for cell in range(n_cells):
        start, end = starts[cell], starts[cell + 1]
        if start == end:
            continue
        scores = np.empty((end - start, p))
        alternates = np.empty((end - start, D), dtype=np.int64)
        for k in range(end - start):
            i, j = rows[start + k] // n_corners, rows[start + k] % n_corners
            for q in range(p):
                scores[k, q] = X_xis[i, q] * expectations[i]
            for d in range(D):
                alternates[k, d] = codes[i, d, 1 - grid[j, d]]
        covariance_matrix += _exact_link_covariance(D, p, alternates, scores)
    return covariance_matrix / num_polyads**2


@jit
def _evaluate_loss(
    p : int,
    X_xis: np.ndarray,
    log_likelihoods: np.ndarray,
    expectations: np.ndarray,
    variances: np.ndarray
) -> tuple:
    """
    Evaluate quadratic loss, gradient, and Hessian for the polyad model.

    Parameters
    ----------
    p : int
        Features dimension.
    X_xis : np.ndarray
        Feature matrix for all polyads (shape: [n_polyads, p]).
    log_likelihoods : np.ndarray
        Log-likelihoods for each polyad.
    expectations : np.ndarray
        Expected values for each polyad.
    variances : np.ndarray
        Variances for each polyad.

    Returns
    -------
    tuple
        (loss, gradient, hessian) for the model.
    """
    loss = 0
    gradient = np.zeros(p)
    hessian = np.zeros((p,p))
    for i, features in enumerate(X_xis):
        pw = i/(i + 1)
        cw = 1/(i + 1)
        loss = loss * pw + log_likelihoods[i] * cw
        gradient = gradient * pw + expectations[i] * features * cw
        hessian = hessian * pw + variances[i] * (features[None, :] * features[:, None]) * cw
    return loss, gradient, hessian
