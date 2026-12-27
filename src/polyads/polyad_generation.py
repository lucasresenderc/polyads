import numpy as np
from ._compile import jit
from .binary_search import _binary_search_edge_value
from .polyad_utils import _generate_polyad_sign_patterns


@jit
def _get_minima(
        D, power_D, grid, signs, key, Y_xi,
        keys_p,
        keys_q,
        value_p,
        value_q,
        edge_indices_i_1,
        edge_indices_i_1p,
        edge_values_i_1,
        edge_values_i_1p,
        extensive_margin,
    ) -> tuple:

    m_xi = min(value_p, value_q)
    for i in range(power_D//2, power_D):
        if signs[i] == 1:
            if (D%2 == 0 and i == power_D-1):
                Y_xi[i] = value_q
            else:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1p, edge_values_i_1p, key)
                if Y_xi[i] == 0:
                    return 0.0, 0.0
                m_xi = min(m_xi, Y_xi[i])

    for i in range(1, power_D//2):
        if signs[i] == 1:
            if (D%2 == 1 and i == power_D//2-1):
                Y_xi[i] = value_q
            else:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1, edge_values_i_1, key)
                if Y_xi[i] == 0:
                    return 0.0, 0.0
                m_xi = min(m_xi, Y_xi[i])

    Y_xi[0] = value_p

    if extensive_margin:
        M_xi = 0.0
        for i in range(1, power_D//2):
            if signs[i] == -1:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1, edge_values_i_1, key)
                M_xi = max(M_xi, Y_xi[i])
                if M_xi > 0:
                    return m_xi, M_xi

        for i in range(power_D//2, power_D):
            if signs[i] == -1:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1p, edge_values_i_1p, key)
                M_xi = max(M_xi, Y_xi[i])
                if M_xi > 0:
                    return m_xi, M_xi
    else:
        M_xi = -1.0
        for i in range(1, power_D//2):
            if signs[i] == -1:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1, edge_values_i_1, key)
                M_xi = min(M_xi, Y_xi[i]) if M_xi != -1.0 else Y_xi[i]

        for i in range(power_D//2, power_D):
            if signs[i] == -1:
                for d in range(D-1):
                    key[d] = keys_p[d] if grid[i][d+1] == 0 else keys_q[d]
                Y_xi[i] = _binary_search_edge_value(edge_indices_i_1p, edge_values_i_1p, key)
                M_xi = min(M_xi, Y_xi[i])

    return m_xi, M_xi


@jit
def _find_active_polyads(
    D: int,
    primary_indices: np.ndarray,
    edge_indices: np.ndarray,
    edge_values: np.ndarray,
    max_n_polyads: int,
    extensive_margin: bool = False,
) -> tuple:
    """
    Generate all active polyads for the model.
    """
    power_D = 2**D
    n_1 = primary_indices.size
    grid, signs = _generate_polyad_sign_patterns(D)
    key = np.empty(D-1, dtype=np.int32)
    Y_xi = np.empty(signs.size, dtype=np.float64)
    xis = np.empty((int(max_n_polyads), D, 2), dtype=np.int32)
    Y_xis = np.empty((int(max_n_polyads), signs.size), dtype=np.float64)
    m_xis = np.empty(int(max_n_polyads), dtype=np.float64)
    M_xis = np.empty(int(max_n_polyads), dtype=np.float64)

    i_current_polyad = 0
    for i_1 in range(n_1):
        for i_1p in range(n_1):
            if i_1p != i_1:
                p_max = edge_values[i_1].size
                q_max = p_max if D % 2 == 1 else edge_values[i_1p].size
                for p in range(p_max):
                    for q in range(q_max):
                        keys_p = edge_indices[i_1][p]
                        value_p = edge_values[i_1][p]
                        if D % 2 == 1:
                            keys_q = edge_indices[i_1][q]
                            value_q = edge_values[i_1][q]
                        else:
                            keys_q = edge_indices[i_1p][q]
                            value_q = edge_values[i_1p][q]

                        ordered_tetrad = np.all(keys_p < keys_q)
                        if ordered_tetrad:
                            m_xi, M_xi = _get_minima(
                                D, power_D, grid, signs, key, Y_xi,
                                keys_p,
                                keys_q,
                                value_p,
                                value_q,
                                edge_indices[i_1],
                                edge_indices[i_1p],
                                edge_values[i_1],
                                edge_values[i_1p],
                                extensive_margin,
                            )

                            if extensive_margin:
                                active = (m_xi > 0) and (M_xi == 0)
                            else:
                                active = (m_xi > 0) and (M_xi == 0 or (M_xi > 0 and i_1 < i_1p))
                            if active:
                                xis[i_current_polyad] = np.array([[primary_indices[i_1], primary_indices[i_1p]]] + [[keys_p[l], keys_q[l]] for l in range(D-1)])
                                Y_xis[i_current_polyad] = Y_xi
                                m_xis[i_current_polyad] = m_xi
                                M_xis[i_current_polyad] = M_xi
                                i_current_polyad += 1
                                if i_current_polyad == int(max_n_polyads):
                                    return xis, Y_xis, m_xis, M_xis
    return xis[:i_current_polyad].copy(), Y_xis[:i_current_polyad].copy(), m_xis[:i_current_polyad].copy(), M_xis[:i_current_polyad].copy()


def _add_binomial_slack(D: int, Y_xis: np.ndarray, N_xis: np.ndarray) -> tuple:
    """
    Turn count-active polyads into binomial-active ones.

    Moving r steps along a polyad sends Y_i to Y_i + r s_i and the slack
    N_i - Y_i to N_i - Y_i - r s_i, so the weight prod_i 1 / (Y_i! (N_i - Y_i)!)
    is the Poisson weight of a (D+1)-dimensional polyad whose extra dimension is
    success / failure. Its corners are [Y, N - Y] with signs [s, -s], which is
    the sign pattern generated for D+1.

    N_xis holds the number of trials at the cells of each polyad (shape: [n_polyads, 2**D]).

    Returns
    -------
    tuple
        (keep, Y_xis, m_xis, M_xis): the mask of polyads that stay active, and
        the 2**(D+1) corner values and orbit limits of those polyads.
    """
    _, signs = _generate_polyad_sign_patterns(D + 1)
    Y_xis = np.hstack([Y_xis, N_xis - Y_xis])
    m_xis = Y_xis[:, signs == 1].min(axis=1)
    M_xis = Y_xis[:, signs == -1].min(axis=1)
    keep = m_xis + M_xis > 0
    return keep, Y_xis[keep], m_xis[keep], M_xis[keep]
