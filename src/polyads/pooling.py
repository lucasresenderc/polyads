"""
Polyads of one or several comparisons (see comparisons.py), and the variance when they are pooled.
"""
import itertools
import warnings
import numpy as np
from numba.core.errors import NumbaPendingDeprecationWarning
from .polyad_generation import _find_active_polyads, _add_binomial_slack
from .polyad_eval import _sum_over_cells
from .polyad_utils import _generate_polyad_sign_patterns
from .utils import _eval_trials, _get_keys_values


class PolyadSet:
    """
    Active polyads of one comparison with K groups.

    xis : the two values of each of the D original indices (shape: [n, D, 2]).
    codes : the two values of each group, coded as integers (shape: [n, K, 2]).
    group_of : the group with which each original index moves (shape: [D]).
    cells : the numbers given by _number_cells to the 2**K cells of each polyad (shape: [n, 2**K]).
    signs : the signs of these cells (shape: [2**K]).
    """

    def __init__(self, K, xis, codes, group_of, Y_xis, m_xis, M_xis):
        self.K, self.xis, self.codes, self.group_of = K, xis, codes, group_of
        self.Y_xis, self.m_xis, self.M_xis = Y_xis, m_xis, M_xis
        self.cells, self.n_cells = None, None
        self.grid, self.signs = _generate_polyad_sign_patterns(K)

    @property
    def size(self):
        return self.m_xis.size

    def keep(self, mask):
        for name in ("xis", "codes", "Y_xis", "m_xis", "M_xis", "cells"):
            if getattr(self, name) is not None:
                setattr(self, name, getattr(self, name)[mask])


def _polyads_of_comparison(keys, values, groups, X_positions, max_n_polyads, extensive_margin):
    """
    Active polyads of one comparison, without those in which every covariate cancels, and whether the
    search stopped at max_n_polyads.
    """
    D, K = keys.shape[1], len(groups)
    fixed = [d for d in range(D) if not any(d in group for group in groups)]
    # Each group becomes one integer index. The fixed indices are coded with the first group.
    columns = [fixed + list(groups[0])] + [list(group) for group in groups[1:]]
    group_of = np.array([next(g for g, column in enumerate(columns) if d in column) for d in range(D)])
    tables, codes = zip(*(np.unique(keys[:, column], axis=0, return_inverse=True) for column in columns))
    rows = np.column_stack([code.ravel() for code in codes] + [values])
    if fixed:  # only cells with the same fixed indices are compared
        _, stratum = np.unique(keys[:, fixed], axis=0, return_inverse=True)
        stratum = stratum.ravel()
        order = np.argsort(stratum, kind="stable")
        parts = np.split(rows[order], np.flatnonzero(np.diff(stratum[order])) + 1)
    else:
        parts = [rows]

    found, room = [], int(max_n_polyads)
    for part in parts:
        if room == 0:
            break
        if len(part) < 2 and len(parts) > 1:
            continue
        primary, edge_indices, edge_values = _get_keys_values(part)
        with warnings.catch_warnings():  # Numba plans to change how it receives lists
            warnings.simplefilter("ignore", NumbaPendingDeprecationWarning)
            found.append(_find_active_polyads(
                K, primary, edge_indices, [v.astype(np.float64) for v in edge_values], room,
                extensive_margin=extensive_margin))
        room -= found[-1][0].shape[0]
    if not found:
        found = [(np.empty((0, K, 2), np.int32), np.empty((0, 2**K)), np.empty(0), np.empty(0))]
    codes, Y_xis, m_xis, M_xis = (np.concatenate(parts) if len(parts) > 1 else parts[0]
                                  for parts in zip(*found))

    xis = np.empty((len(codes), D, 2), dtype=np.int32)
    for g, column in enumerate(columns):
        for position, d in enumerate(column):
            xis[:, d, :] = tables[g][codes[:, g, :], position]
    polyads = PolyadSet(K, xis, codes, group_of, Y_xis, m_xis, M_xis)

    # A covariate survives only if every group changes at least one index with which it varies
    changes = xis[:, :, 0] != xis[:, :, 1]
    alive = np.zeros(len(xis), dtype=bool)
    for positions in X_positions:
        survives = np.ones(len(xis), dtype=bool)
        for group in groups:
            survives &= changes[:, sorted(positions.intersection(group))].any(axis=1)
        alive |= survives
    if not alive.all():
        polyads.keep(alive)
    return polyads, room == 0


def _number_cells(sets):
    """
    Number the distinct cells of the polyads 0, 1, 2, ..., with the same numbers in all sets.

    Each set receives the numbers of its cells. They are used to read the covariates and the trials of
    each cell once, to find repeated polyads, and to find the polyads that share a cell.

    Returns
    -------
    np.ndarray
        The indices of the cells, sorted (shape: [n_cells, D]).
    """
    low = np.min([s.xis.min(axis=(0, 2)) for s in sets if s.size], axis=0).astype(np.int64)
    high = np.max([s.xis.max(axis=(0, 2)) for s in sets if s.size], axis=0).astype(np.int64)
    span = high - low + 1
    n_rows = sum(s.size * 2**s.K for s in sets)
    n_possible = np.prod(span.astype(np.float64))
    small = np.int32 if n_rows < 2**31 else np.int64

    if n_possible >= 2**62:  # a cell has no single 64-bit code: compare the indices
        rows = np.concatenate([
            np.stack([s.xis[:, d, s.grid[:, g]] for d, g in enumerate(s.group_of)], axis=-1).reshape(-1, len(span))
            for s in sets]).astype(np.int64)
        table, numbers = np.unique(rows, axis=0, return_inverse=True)
    else:
        strides = np.append(np.cumprod(span[:0:-1])[::-1], 1)
        listed = n_possible <= max(2**24, 2 * n_rows)  # one position in memory for each possible cell
        codes = [np.empty((s.size, 2**s.K), dtype=np.int32 if listed and n_possible < 2**31 else np.int64)
                 for s in sets]
        for s, code in zip(sets, codes):
            for i in range(2**s.K):
                code[:, i] = sum((s.xis[:, d, s.grid[i, g]] - low[d]) * strides[d] for d, g in enumerate(s.group_of))
        if listed:
            present = np.zeros(int(n_possible), dtype=bool)
            for code in codes:
                present[code] = True
            found = np.flatnonzero(present)
            position = np.empty(len(present), dtype=small)
            position[found] = np.arange(len(found))
            numbers = [position[code] for code in codes]
        else:
            found, numbers = np.unique(np.concatenate([code.ravel() for code in codes]), return_inverse=True)
        table = found[:, None] // strides % span + low
    if not isinstance(numbers, list):
        numbers = np.split(numbers.ravel(), np.cumsum([s.size * 2**s.K for s in sets])[:-1])
    for s, number in zip(sets, numbers):
        s.cells, s.n_cells = number.reshape(-1, 2**s.K).astype(small, copy=False), len(table)
    return table


def _cell_hashes(sets):
    """A random 64-bit number for each cell, the same in all sets (list of arrays [n, 2**K])."""
    numbers = np.random.default_rng(0).integers(0, 2**63, size=sets[0].n_cells, dtype=np.uint64)
    return [numbers[s.cells] for s in sets]


def _drop_repeated(sets):
    """Keep the first copy of the polyads found by more than one comparison."""
    sides = [np.sort(np.stack([h[:, s.signs == 1].sum(axis=1), h[:, s.signs == -1].sum(axis=1)], axis=1), axis=1)
             for h, s in zip(_cell_hashes(sets), sets)]
    _, first = np.unique(np.concatenate(sides), axis=0, return_index=True)
    mask = np.zeros(sum(s.size for s in sets), dtype=bool)
    mask[first] = True
    for s, keep in zip(sets, np.split(mask, np.cumsum([s.size for s in sets])[:-1])):
        if not keep.all():
            s.keep(keep)


def _covariates_of(cells, X, p):
    """Covariates of the cells, from an array or a function of the cells (shape: [n_cells, p])."""
    if not isinstance(X, np.ndarray):
        return X(cells, p)
    return X[tuple(cells[:, d] if X.shape[d] > 1 else np.zeros(len(cells), dtype=np.int64)
                   for d in range(cells.shape[1]))].astype(np.float64)


def find_polyads(keys, values, comparisons, X_positions, X, p,
                 max_n_polyads, extensive_margin, trials=None, keep_sums=True):
    """
    Active polyads of all comparisons, with their features.

    X is an array or a function of the cells and p. It is read once for each distinct cell. Each set
    receives the contrasts X_xis and, if keep_sums, the sums S_plus and S_minus over the cells of each
    sign.

    Returns
    -------
    tuple
        (sets, levels, limit_reached): the polyads, the root mean square of each covariate over their
        cells, and whether the search stopped at max_n_polyads.
    """
    sets, room, limit_reached = [], int(max_n_polyads), False
    for groups in comparisons:
        if room > 0:
            polyads, stopped = _polyads_of_comparison(
                keys, values, groups, X_positions, room, extensive_margin)
            sets.append(polyads)
            limit_reached |= stopped
            room -= polyads.size
        else:
            limit_reached = True
    if sum(s.size for s in sets) == 0:
        return [], np.zeros(p), limit_reached
    cells = _number_cells(sets)
    if len(sets) > 1:
        _drop_repeated(sets)
    if trials is not None:
        n_trials = _eval_trials(trials, cells)
        for s in sets:
            keep, Y_xis, m_xis, M_xis = _add_binomial_slack(s.K, s.Y_xis, n_trials[s.cells])
            s.keep(keep)
            s.Y_xis, s.m_xis, s.M_xis = Y_xis, m_xis, M_xis
    sets = [s for s in sets if s.size > 0]
    if not sets:
        return [], np.zeros(p), limit_reached

    uses = sum(np.bincount(s.cells.ravel(), minlength=len(cells)) for s in sets)  # polyads of each cell
    covariates = np.zeros((len(cells), p))
    covariates[uses > 0] = _covariates_of(cells[uses > 0], X, p)
    for s in sets:
        S_plus, S_minus = _sum_over_cells(s.cells, covariates, s.signs)
        s.X_xis = S_plus - S_minus
        if keep_sums:
            s.S_plus, s.S_minus = S_plus, S_minus
    return sets, np.sqrt(uses @ covariates**2 / uses.sum()), limit_reached


def _shared_cell_weights(largest):
    """
    Weights c_1, c_2, ... with sum_m c_m binom(q, m) = 1 for q = 1, 2, 4, ..., largest.

    Two polyads share q cells, with q zero or a power of two, and so binom(q, m) sets of m cells.
    With these weights, each pair that shares a cell counts once.
    """
    from math import factorial
    sizes = [2**r for r in range(int(np.log2(largest)) + 1)]
    binom = [[np.prod(np.arange(q - m + 1, q + 1, dtype=float)) / factorial(m) if m <= q else 0.0
              for m in range(1, len(sizes) + 1)] for q in sizes]
    return np.linalg.solve(np.array(binom), np.ones(len(sizes)))


def cross_covariance(sets, scores):
    """
    Sum of outer(s_a, s_b) + outer(s_b, s_a) over the pairs of polyads from different comparisons that
    share at least one cell.

    Pairs are not listed. For each number m, the scores are added up over the polyads that contain the
    same m cells, and the squares of these totals are combined with the weights above.
    """
    p = scores[0].shape[1]
    hashes = _cell_hashes(sets)
    second_largest = sorted(s.K for s in sets)[-2]
    weights = _shared_cell_weights(2**second_largest)
    # Single cells: they are already numbered
    totals = [np.stack([sum(np.bincount(s.cells[:, i], weights=score[:, q], minlength=s.n_cells)
                            for i in range(2**s.K)) for q in range(p)], axis=1)
              for s, score in zip(sets, scores)]
    total = sum(totals)
    covariance = weights[0] * (total.T @ total - sum(part.T @ part for part in totals))
    for m, weight in enumerate(weights[1:], start=2):
        subsets = [list(itertools.combinations(range(h.shape[1]), m)) for h in hashes]
        n_rows = sum(h.shape[0] * len(c) for h, c in zip(hashes, subsets))
        n_parts = 1 + n_rows // 20000000  # sets of cells are handled in parts, to save memory
        for part in range(n_parts):
            keys, owner, origin = [], [], []
            for k, (h, choices) in enumerate(zip(hashes, subsets)):
                for choice in choices:
                    key = h[:, list(choice)].sum(axis=1)
                    rows = np.flatnonzero(key % np.uint64(n_parts) == part) if n_parts > 1 else np.arange(len(key))
                    keys.append(key[rows])
                    owner.append(rows)
                    origin.append(np.full(len(rows), k, dtype=np.int8))
            keys, owner, origin = (np.concatenate(x) for x in (keys, owner, origin))
            if not len(keys):
                continue
            order = np.lexsort((origin, keys))
            keys, owner, origin = keys[order], owner[order], origin[order]
            new_key = np.append(True, keys[1:] != keys[:-1])
            starts = np.flatnonzero(new_key | np.append(True, origin[1:] != origin[:-1]))
            row_scores = np.empty((len(keys), p))
            for k, s in enumerate(scores):
                row_scores[origin == k] = s[owner[origin == k]]
            by_origin = np.add.reduceat(row_scores, starts, axis=0)      # same cells, same comparison
            groups = np.flatnonzero(new_key[starts])
            total = np.add.reduceat(by_origin, groups, axis=0)           # same cells
            covariance += weight * (total.T @ total - by_origin.T @ by_origin)
    return covariance
