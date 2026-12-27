"""
Which polyads to use for a given set of fixed effects.

A comparison is a list of disjoint groups of indices. Its polyads take two values of each group, whose
indices move together, and hold the remaining indices fixed. With indices (i, j, t), the comparison
(i,t) | j uses the cells (i, j, t), (i', j, t'), (i, j', t) and (i', j', t').

A fixed effect cancels if some group contains none of its indices. A covariate survives if it varies
with at least one index of every group.
"""
import itertools
import numpy as np


def _as_positions(entry, indices, argument):
    """Positions in `indices` of one entry: a column name, or a tuple or list of column names."""
    names = entry if isinstance(entry, (tuple, list)) else (entry,)
    unknown = [name for name in names if name not in indices]
    if unknown:
        raise ValueError(f"{argument} contains {unknown[0]!r}, which is not one of the indices {list(indices)}.")
    return frozenset(indices.index(name) for name in names)


def _label(positions, indices):
    names = ",".join(str(indices[d]) for d in sorted(positions))
    return f"({names})" if len(positions) > 1 else names


def comparison_label(groups, indices):
    """Text such as '(i,t) | j' or 'i | j, same t'."""
    fixed = [str(name) for d, name in enumerate(indices) if not any(d in group for group in groups)]
    text = " | ".join(_label(group, indices) for group in groups)
    return text + (", same " + ", ".join(fixed) if fixed else "")


def effect_labels(effects, indices):
    """Text of each fixed effect, such as '(i,t)', without those contained in another one."""
    effects = list(dict.fromkeys(effects))
    return [_label(effect, indices) for effect in effects if not any(effect < other for other in effects)]


def parse_fixed_effects(fixed_effects, indices):
    """
    Index positions of each fixed effect; None gives every set of D - 1 indices.

    Effects of a single index are always included, because every polyad removes them.
    """
    D = len(indices)
    if fixed_effects is None:
        return [frozenset(g) for g in itertools.combinations(range(D), D - 1)]
    if not isinstance(fixed_effects, list):
        raise TypeError("fixed_effects must be a list with one entry per fixed effect, "
                        "e.g. [('i', 't'), 'j'].")
    effects = [_as_positions(entry, indices, "fixed_effects") for entry in fixed_effects]
    if any(len(effect) == D for effect in effects):
        raise ValueError("A fixed effect that contains all the indices leaves nothing to estimate.")
    return effects + [frozenset([d]) for d in range(D)]


def parse_X_indices(X_indices, indices, p):
    """Index positions with which each covariate varies, according to the user."""
    if not isinstance(X_indices, list):
        raise TypeError("X_indices must be a list with one entry per covariate, e.g. [('i', 'j'), 'i'].")
    if len(X_indices) != p:
        raise ValueError(f"X_indices has {len(X_indices)} entries, but there are {p} covariates.")
    return [_as_positions(entry, indices, "X_indices") for entry in X_indices]


def _varies_along(x, axis):
    """Whether the array x changes along an axis; stops at the first difference."""
    first = x.take(0, axis=axis)
    return any((x.take(k, axis=axis) != first).any() for k in range(1, x.shape[axis]))


def array_X_indices(X, declared, indices):
    """
    Index positions with which each covariate of the array X varies.

    X has one axis per index, of full length or of length 1, and a last axis for the covariates.
    `declared` holds the positions given by the user, or None. Raises an error if the two disagree.
    """
    D = len(indices)
    if declared is None:
        return [frozenset(d for d in range(D) if _varies_along(X[..., k], d)) for k in range(X.shape[-1])]
    for k, positions in enumerate(declared):
        for d in range(D):
            if d in positions and X.shape[d] == 1:
                raise ValueError(f"X_indices says that covariate {k} varies with {indices[d]!r}, "
                                 f"but X has length 1 along that index (axis {d}).")
            if d not in positions and _varies_along(X[..., k], d):
                raise ValueError(f"X_indices says that covariate {k} does not vary with {indices[d]!r}, "
                                 f"but its values in X change along that index (axis {d}).")
    return declared


def check_eval_X(evaluate, declared, indices, keys, n_checks=20):
    """
    Change the indices that a covariate should not depend on, in a few cells, and compare.

    evaluate receives the cells (shape: [n, D]) and returns their covariates (shape: [n, p]).
    """
    rng = np.random.default_rng(0)
    D = len(indices)
    levels = [np.unique(keys[:, d]) for d in range(D)]
    # In each block of D + 1 cells, the cell d + 1 differs from the first only in the index d
    cells = np.repeat(np.stack([rng.choice(level, n_checks) for level in levels], axis=1), D + 1, axis=0)
    for d in range(D):
        cells[d + 1::D + 1, d] = rng.choice(levels[d], n_checks)
    x = evaluate(cells.astype(np.int64)).reshape(n_checks, D + 1, len(declared))
    for k, positions in enumerate(declared):
        for d in range(D):
            if d not in positions and not np.array_equal(x[:, 0, k], x[:, d + 1, k], equal_nan=True):
                raise ValueError(f"X_indices says that covariate {k} does not vary with {indices[d]!r}, "
                                 f"but eval_X gives different values when that index changes.")


def _partial_partitions(D):
    """All lists of at least two disjoint groups of the indices 0, ..., D - 1."""
    def extend(d, groups):
        if d == D:
            if len(groups) >= 2:
                yield groups
            return
        yield from extend(d + 1, groups)  # d is held fixed
        for g in range(len(groups)):
            yield from extend(d + 1, groups[:g] + [groups[g] | {d}] + groups[g + 1:])
        yield from extend(d + 1, groups + [frozenset([d])])
    return extend(0, [])


def _cancels(groups, effects):
    """Whether every fixed effect misses at least one group."""
    return all(any(not (group & effect) for group in groups) for effect in effects)


def _survives(groups, positions):
    """Whether a covariate that varies with these indices does not cancel."""
    return all(group & positions for group in groups)


def check_absorbed(effects, X_positions, indices):
    """Raise an error if the fixed effects leave nothing to estimate for some covariate."""
    for k, positions in enumerate(X_positions):
        if not positions:
            raise ValueError(f"Covariate {k} is constant, so its coefficient cannot be estimated.")
        for effect in effects:
            if positions <= effect:
                note = (" Effects of a single index are always removed." if len(effect) == 1 else "")
                raise ValueError(
                    f"Covariate {k} varies only with {_label(positions, indices)} and is absorbed by "
                    f"the fixed effect {_label(effect, indices)}, so its coefficient cannot be estimated.{note}")


def parse_comparisons(comparisons, effects, X_positions, indices):
    """
    Check the comparisons given by the user: one list of groups, or a list of such lists.
    """
    example = "e.g. [('i', 't'), 'j'], or a list of such lists"
    if not isinstance(comparisons, list) or not comparisons:
        raise TypeError(f"comparisons must be a list of groups of indices, {example}.")
    if not any(isinstance(entry, list) for entry in comparisons):
        comparisons = [comparisons]
    parsed = []
    for entry in comparisons:
        if not isinstance(entry, list):
            raise TypeError(f"comparisons must be a list of groups of indices, {example}.")
        groups = [_as_positions(group, indices, "comparisons") for group in entry]
        if len(groups) < 2 or not all(groups) or sum(map(len, groups)) > len(frozenset().union(*groups)):
            raise ValueError("A comparison needs at least two groups, and no index can be in two groups.")
        groups = sorted(groups, key=min)
        label = comparison_label(groups, indices)
        for effect in effects:
            if all(group & effect for group in groups):
                raise ValueError(f"The comparison {label} does not remove the fixed effect "
                                 f"{_label(effect, indices)}, which has an index in every group.")
        if not any(_survives(groups, positions) for positions in X_positions):
            raise ValueError(f"Every covariate cancels in the comparison {label}, so it is useless.")
        groups = tuple(tuple(sorted(group)) for group in groups)
        if groups not in parsed:
            parsed.append(groups)
    for k, positions in enumerate(X_positions):
        if not any(_survives([frozenset(group) for group in groups], positions) for groups in parsed):
            raise ValueError(f"Covariate {k} varies only with {_label(positions, indices)} and cancels in "
                             f"every comparison given, so its coefficient cannot be estimated.")
    return parsed


def choose_comparisons(effects, X_positions, indices):
    """
    The comparisons to use: those that cancel the fixed effects, keep at least one covariate, and
    cannot be improved by merging two groups, by holding a group fixed, or by letting a fixed index
    move with a group.

    An improved comparison identifies at least as much, and its polyads need fewer links or are more
    numerous: those with an extra group are differences of two polyads without it. When a comparison
    is valid, so are all those that it improves on, so it is enough to look one step ahead.
    """
    D = len(indices)
    chosen = []
    for groups in _partial_partitions(D):
        if not _cancels(groups, effects):
            continue
        if not any(_survives(groups, positions) for positions in X_positions):
            continue
        fixed = set(range(D)).difference(*groups)
        better = [groups[:g] + [groups[g] | {d}] + groups[g + 1:] for d in fixed for g in range(len(groups))]
        if len(groups) > 2:
            better += [[groups[a] | groups[b]] + [groups[c] for c in range(len(groups)) if c not in (a, b)]
                       for a, b in itertools.combinations(range(len(groups)), 2)]
            better += [groups[:g] + groups[g + 1:] for g in range(len(groups))]
        if not any(_cancels(other, effects) for other in better):
            chosen.append(tuple(tuple(sorted(group)) for group in groups))
    return sorted(chosen, key=lambda groups: (len(groups), groups))
