"""
Polyads of one or several comparisons (see comparisons.py), and the variance when they are pooled.
"""
import itertools
import numpy as np
from .polyad_generation import _find_active_polyads, _add_binomial_slack
from .polyad_eval import _compute_polyad_features_gmm
from .polyad_utils import _generate_polyad_sign_patterns
from .utils import _get_keys_values


class PolyadSet:
    """
    Active polyads of one comparison with K groups.

    xis : the two values of each of the D original indices (shape: [n, D, 2]).
    codes : the two values of each group, coded as integers (shape: [n, K, 2]).
    group_of : the group with which each original index moves (shape: [D]).
    """

    def __init__(self, K, xis, codes, group_of, Y_xis, m_xis, M_xis):
        self.K, self.xis, self.codes, self.group_of = K, xis, codes, group_of
        self.Y_xis, self.m_xis, self.M_xis = Y_xis, m_xis, M_xis

    @property
    def size(self):
        return self.m_xis.size

    def keep(self, mask):
        for name in ("xis", "codes", "Y_xis", "m_xis", "M_xis"):
            setattr(self, name, getattr(self, name)[mask])

    def corners(self):
        """Indices of the 2**K cells of each polyad, and their signs (shape: [n, 2**K, D] and [2**K])."""
        grid, signs = _generate_polyad_sign_patterns(self.K)
        return np.stack([self.xis[:, d, grid[:, g]] for d, g in enumerate(self.group_of)], axis=-1), signs


def _polyads_of_comparison(keys, values, groups, X_positions, max_n_polyads, extensive_margin):
    """Active polyads of one comparison, without those in which every covariate cancels."""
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
    return polyads


def _cell_hashes(sets):
    """A random 64-bit number for each cell, the same in all sets (list of arrays [n, 2**K]), and the signs."""
    corners, signs = zip(*(s.corners() for s in sets))
    D = corners[0].shape[-1]
    flat = np.concatenate([c.reshape(-1, D) for c in corners]).astype(np.int64)
    low = flat.min(axis=0)
    span = flat.max(axis=0) - low + 1
    if np.prod(span.astype(np.float64)) < 2**62:
        ids = np.zeros(len(flat), dtype=np.int64)
        for d in range(D):
            ids = ids * span[d] + flat[:, d] - low[d]
        cells, cell = np.unique(ids, return_inverse=True)
    else:
        cells, cell = np.unique(flat, axis=0, return_inverse=True)
    numbers = np.random.default_rng(0).integers(0, 2**63, size=len(cells), dtype=np.uint64)
    ends = np.cumsum([c.shape[0] * c.shape[1] for c in corners])[:-1]
    return [h.reshape(c.shape[:2]) for h, c in zip(np.split(numbers[cell.ravel()], ends), corners)], signs


def _drop_repeated(sets):
    """Keep the first copy of the polyads found by more than one comparison."""
    hashes, signs = _cell_hashes(sets)
    sides = [np.sort(np.stack([h[:, s == 1].sum(axis=1), h[:, s == -1].sum(axis=1)], axis=1), axis=1)
             for h, s in zip(hashes, signs)]
    _, first = np.unique(np.concatenate(sides), axis=0, return_index=True)
    mask = np.zeros(sum(s.size for s in sets), dtype=bool)
    mask[first] = True
    for s, keep in zip(sets, np.split(mask, np.cumsum([s.size for s in sets])[:-1])):
        if not keep.all():
            s.keep(keep)


def find_polyads(keys, values, comparisons, X_positions, eval_X, eval_kwargs, p,
                 max_n_polyads, extensive_margin, trials=None):
    """Active polyads of all comparisons, with their features S_plus, S_minus and X_xis."""
    sets, room = [], int(max_n_polyads)
    for groups in comparisons:
        if room > 0:
            sets.append(_polyads_of_comparison(keys, values, groups, X_positions, room, extensive_margin))
            room -= sets[-1].size
    if len(sets) > 1 and sum(s.size for s in sets) > 0:
        _drop_repeated(sets)
    for s in sets:
        if trials is not None:
            keep, Y_xis, m_xis, M_xis = _add_binomial_slack(s.K, s.xis, s.Y_xis, trials, s.group_of)
            s.keep(keep)
            s.Y_xis, s.m_xis, s.M_xis = Y_xis, m_xis, M_xis
        s.S_plus, s.S_minus = _compute_polyad_features_gmm(
            s.K, p, s.xis, eval_X, kwargs=eval_kwargs, group_of=s.group_of)
        s.X_xis = s.S_plus - s.S_minus
    return [s for s in sets if s.size > 0]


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

    Returns
    -------
    tuple
        (covariance, n_pairs), where n_pairs counts pairs once per shared cell.
    """
    p = scores[0].shape[1]
    hashes, _ = _cell_hashes(sets)
    second_largest = sorted(s.K for s in sets)[-2]
    weights = _shared_cell_weights(2**second_largest)
    covariance, n_pairs = np.zeros((p, p)), 0
    for m, weight in enumerate(weights, start=1):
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
            if m == 1:
                counts = np.diff(np.append(starts, len(keys))).astype(np.int64)
                n_pairs += int(((np.add.reduceat(counts, groups)**2).sum() - (counts**2).sum()) // 2)
    return covariance, n_pairs
