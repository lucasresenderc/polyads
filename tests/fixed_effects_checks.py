"""
Checks of the arguments fixed_effects, X_indices and comparisons against direct computation.

Usage: python tests/fixed_effects_checks.py [rule] [objective] [variance] [inputs] [coverage]
"""
import contextlib
import io
import itertools
import sys
import numpy as np
import pandas as pd
from scipy.special import gammaln
from polyads.comparisons import _partial_partitions, choose_comparisons, comparison_label, parse_fixed_effects
from polyads.model import PolyadEstimator

NAMES = ["a", "b", "c", "d"]


def to_frame(Y):
    keys = np.nonzero(Y)
    return pd.DataFrame({**{NAMES[d]: k for d, k in enumerate(keys)}, "Y": Y[keys]})


def fit(Y, X, loss="poisson_multiclass", beta_init=None, max_iter=100, **kwargs):
    est = PolyadEstimator(loss=loss, max_iter=max_iter, tol=1e-6)
    with contextlib.redirect_stdout(io.StringIO()):
        return est.fit(to_frame(Y), NAMES[:Y.ndim], "Y", beta_init, X=X, **kwargs)


def network(rng, n_ds, effects, X_positions, beta, c, spread=0.5, trials=None):
    """Outcomes with the given fixed effects and covariates that vary only with the given indices."""
    shape = lambda g: [n if d in g else 1 for d, n in enumerate(n_ds)]
    X = np.stack([np.broadcast_to(rng.normal(size=shape(g)), n_ds) for g in X_positions], axis=-1)
    theta = sum(rng.normal(0, spread, size=shape(g)) for g in effects)
    eta = c + X @ beta + theta
    Y = rng.poisson(np.exp(eta)) if trials is None else rng.binomial(trials, 1 / (1 + np.exp(-eta)))
    return Y, X.astype(np.float32), theta


# ---------------------------------------------------------------- rule

def check_rule():
    """The one-step rule equals its definition: valid, useful, and not contained in a better one."""
    def covers(big, small):
        # small splits or fixes more: every group of big contains a group of small
        return all(any(s <= b for s in small) for b in big)

    subsets = [frozenset(g) for m in (1, 2, 3) for g in itertools.combinations(range(4), m)]
    rng, n = np.random.default_rng(0), 0
    for _ in range(300):
        effects = [subsets[k] for k in rng.choice(len(subsets), size=rng.integers(1, 6))]
        effects += [frozenset([d]) for d in range(4)]
        X = [g for g in subsets + [frozenset(range(4))] if not any(g <= e for e in effects)]
        X = [X[k] for k in rng.choice(len(X), size=2)]
        valid = [p for p in _partial_partitions(4)
                 if not any(all(group & e for group in p) for e in effects)]
        best = [p for p in valid if not any(set(q) != set(p) and covers(q, p) and not covers(p, q) for q in valid)]
        expected = {frozenset(p) for p in best if any(all(group & x for group in p) for x in X)}
        chosen = choose_comparisons(effects, X, NAMES)
        assert {frozenset(map(frozenset, p)) for p in chosen} == expected
        assert all(any(all(set(group) & x for group in p) for p in chosen) for x in X)  # X is identified
        n += 1
    print(f"rule: {n} random sets of fixed effects agree with the definition")


# ----------------------------------------------------------- objective

def brute_polyads(Y, comparisons, X, limit=None):
    """Every active polyad once, as (positive cells, negative cells), from the definition."""
    D, found = Y.ndim, {}
    for groups in comparisons:
        fixed = [d for d in range(D) if not any(d in g for g in groups)]
        values = [list(itertools.combinations(itertools.product(*[range(Y.shape[d]) for d in g]), 2))
                  for g in groups]
        for held in itertools.product(*[range(Y.shape[d]) for d in fixed]):
            for pairs in itertools.product(*values):
                sides = ([], [])
                for corner in itertools.product((0, 1), repeat=len(groups)):
                    cell = [0] * D
                    for d, v in zip(fixed, held):
                        cell[d] = v
                    for g, pair, bit in zip(groups, pairs, corner):
                        for d, v in zip(g, pair[bit]):
                            cell[d] = v
                    sides[sum(corner) % 2].append(tuple(cell))
                up = min(Y[z] for z in sides[1])
                down = min(Y[z] for z in sides[0])
                if limit is not None:
                    up = min([up] + [limit - Y[z] for z in sides[0]])
                    down = min([down] + [limit - Y[z] for z in sides[1]])
                contrast = sum(X[z] for z in sides[0]) - sum(X[z] for z in sides[1])
                if up + down > 0 and np.abs(contrast).max() > 1e-5:
                    found[frozenset(map(frozenset, sides))] = (sides, down, up)
    return list(found.values())


def brute_loss(Y, polyads, eta, limit=None):
    """Mean of -log P(Y | orbit) from the full model, fixed effects included."""
    total = 0.0
    for (plus, minus), down, up in polyads:
        cells = tuple(np.array(plus + minus).T)
        s = np.repeat([1, -1], [len(plus), len(minus)])
        orbit = [Y[cells] + r * s for r in range(-down, up + 1)]
        logp = [(z * eta[cells] - gammaln(z + 1) - (0 if limit is None else gammaln(limit - z + 1))).sum()
                for z in orbit]
        total += np.logaddexp.reduce(logp) - logp[down]
    return total / len(polyads)


DESIGNS = [  # shape, intercept, fixed effects, indices of each covariate
    ((5, 5, 3), -1.2, [("a", "c"), "b"], ["ab"]),
    ((5, 5, 3), -1.2, [("a", "c"), ("b", "c")], ["ab", "abc"]),
    ((5, 4, 3), -1.5, ["a", "b", "c"], ["ab"]),
    ((5, 4, 3), -1.5, ["a", "b", "c"], ["ab", "abc"]),
    ((5, 5, 3), 0.0, [("a", "b"), ("a", "c"), ("b", "c")], ["abc"]),
    ((4, 4), -0.5, ["a", "b"], ["ab"]),
    ((3, 3, 3, 3), -1.2, [("a", "b"), ("b", "c"), ("a", "c"), "d"], ["ad", "abc"]),
    ((3, 3, 3, 3), -1.5, [("a", "b"), ("c", "d")], ["ac", "abcd"]),
]


def setup(design, seed, trials=None):
    n_ds, c, fe, x = design
    effects = parse_fixed_effects(fe, NAMES[:len(n_ds)])
    X_positions = [frozenset(NAMES.index(z) for z in g) for g in x]
    beta = np.array([0.6, -0.4])[:len(x)]
    Y, X, theta = network(np.random.default_rng(seed), n_ds, effects, X_positions, beta, c, trials=trials)
    return Y, X, theta, beta, choose_comparisons(effects, X_positions, NAMES[:len(n_ds)])


def check_objective():
    for design in DESIGNS:
        for loss, trials in (("poisson_multiclass", None), ("binomial", 3), ("bernoulli", 1)):
            for seed in range(1, 50):  # the first network with active polyads
                Y, X, theta, beta, comparisons = setup(design, seed, trials)
                polyads = brute_polyads(Y, comparisons, X, trials)
                if polyads:
                    break
            kwargs = {"trials": trials} if loss == "binomial" else {}
            assert polyads, "this design has no active polyads"
            est = fit(Y, X, loss, beta, max_iter=1, fixed_effects=design[2], **kwargs)
            expected = brute_loss(Y, polyads, X @ beta + theta, trials)
            assert est.n_polyads_ == len(polyads), (design, loss, est.n_polyads_, len(polyads))
            np.testing.assert_allclose(est.loss_, expected, rtol=1e-5)
        print(f"objective: {str(design[2]):50s} {'; '.join(est.comparisons_):40s} "
              f"{est.n_polyads_} polyads, loss {est.loss_:.6f} (direct {expected:.6f})")


# ------------------------------------------------------------ variance

def check_variance():
    """Sandwich with the middle matrix added up over all pairs of polyads that share a cell."""
    # Pooled comparisons with four groups, which are never chosen by default
    a, b, c, d = NAMES
    four = ((3, 3, 3, 3), -0.8, [a, b, c, d], ["abc", "abcd"])
    given = [[[a, b, c, d], [(a, d), b, c], [a, (b, d), c]], [[a, b, c, d], [(a, d), (b, c)], [a, b, (c, d)]]]
    for design, chosen in [(design, None) for design in DESIGNS] + [(four, chosen) for chosen in given]:
        for loss in ("poisson_multiclass", "gmm_unleveled"):
            Y, X, theta, beta, comparisons = setup(design, 2)
            if chosen is not None:
                comparisons = [[[NAMES.index(name) for name in group] for group in groups] for groups in chosen]
            polyads = brute_polyads(Y, comparisons, X)
            est = fit(Y, X, loss, beta, max_iter=1, fixed_effects=design[2], comparisons=chosen)
            if not np.isfinite(est.var_).all():
                assert chosen is None
                continue
            assert est.n_polyads_ == len(polyads)
            scores, cells = [], []
            for (plus, minus), down, up in polyads:
                plus_i, minus_i = tuple(np.array(plus).T), tuple(np.array(minus).T)
                Sp, Sm = X[plus_i].sum(0).astype(float), X[minus_i].sum(0).astype(float)
                if loss == "gmm_unleveled":
                    g = np.prod(Y[plus_i]) * np.exp(-Sp @ beta) - np.prod(Y[minus_i]) * np.exp(-Sm @ beta)
                else:
                    r = np.arange(-down, up + 1)
                    logw = np.array([k * ((Sp - Sm) @ beta) - gammaln(Y[plus_i] + k + 1).sum()
                                     - gammaln(Y[minus_i] - k + 1).sum() for k in r])
                    w = np.exp(logw - logw.max())
                    g = (r * w).sum() / w.sum()
                scores.append((Sp - Sm) * g)
                cells.append(set(plus + minus))
            scores = np.array(scores)
            shared = np.array([[len(a & b) for b in cells] for a in cells])
            assert set(np.unique(shared)) <= {0, 1, 2, 4, 8, 16}
            middle = scores.T @ (shared > 0) @ scores / len(polyads)**2
            inverse = np.linalg.inv(est.hessian_)
            np.testing.assert_allclose(est.var_, inverse @ middle @ inverse.T, rtol=1e-3,
                                       atol=1e-4 * np.abs(est.var_).max())
            print(f"variance: {loss:19s} {'; '.join(est.comparisons_):40s} {len(polyads)} polyads, "
                  f"sharing {np.unique(shared[~np.eye(len(cells), dtype=bool)])} cells, equal")


# -------------------------------------------------------------- inputs

def error(call, kind=ValueError):
    try:
        call()
    except kind as e:
        return str(e)
    raise AssertionError("no error was raised")


def check_inputs():
    rng = np.random.default_rng(3)
    effects = [frozenset([0]), frozenset([1]), frozenset([2])]
    Y, X, _ = network(rng, (12, 12, 4), effects, [frozenset([0, 1])], np.array([0.5]), -2.0)
    fe = ["a", "b", "c"]
    same = lambda x, y: (np.testing.assert_allclose(x.beta_, y.beta_, rtol=1e-6),
                         np.testing.assert_allclose(x.var_, y.var_, rtol=1e-6))
    full = fit(Y, X, fixed_effects=fe)
    assert full.comparisons_ == ["a | (b,c)", "(a,c) | b"], full.comparisons_
    same(full, fit(Y, X[:, :, :1], fixed_effects=fe))                                    # axis of length 1
    same(full, fit(Y, X[:, :, :1], fixed_effects=fe, X_indices=[("a", "b")]))
    same(full, fit(Y, X, fixed_effects=fe, X_indices=[("b", "a")]))
    same(full, PolyadEstimator(tol=1e-6).fit(to_frame(Y), NAMES[:3], "Y", 0.0, X=X[..., 0], fixed_effects=fe,
                                             comparisons=[["a", ("b", "c")], [("a", "c"), "b"]]))

    seen = []

    def eval_X(key):
        seen.append(tuple(key))
        return X[tuple(key)]
    by_function = lambda **kw: PolyadEstimator(tol=1e-6).fit(to_frame(Y), NAMES[:3], "Y", [0.0], eval_X=eval_X, **kw)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        same(full, by_function(fixed_effects=fe, X_indices=[("a", "b")]))
        n_calls = len(seen)
        undeclared = by_function(fixed_effects=fe)
    assert {len(key) for key in seen} == {3}  # eval_X always receives every index
    assert "All of them are used" in out.getvalue() and "a | (b,c); (a,c) | b." in out.getvalue()
    np.testing.assert_allclose(undeclared.beta_, full.beta_, atol=1e-4)
    assert len(set(seen[n_calls:])) == len(seen) - n_calls  # each cell is read once, also with two comparisons

    # Default starting values: zeros, one per covariate of X or of eval_X at the origin
    two = np.concatenate([X, np.random.default_rng(5).normal(size=Y.shape + (1,))], axis=-1).astype(np.float32)
    keys = []

    def from_table(key, table):
        keys.append(tuple(key))
        return table[tuple(key)]
    options = dict(fixed_effects=[("a", "c"), "b"])
    given = fit(Y, two, beta_init=np.zeros(2), **options)
    same(given, fit(Y, two, **options))
    same(given, PolyadEstimator(tol=1e-6).fit(to_frame(Y), NAMES[:3], "Y", eval_X=from_table,
                                              eval_kwargs={"table": two}, **options))
    assert keys[0] == (0, 0, 0)
    alone = PolyadEstimator(tol=1e-6).fit(to_frame(Y), NAMES[:3], "Y", X=X[..., 0], **options)
    same(alone, fit(Y, X, beta_init=[0.0], **options))
    same(alone, PolyadEstimator(tol=1e-6).fit(  # eval_X may return a number
        to_frame(Y), NAMES[:3], "Y", eval_X=lambda key: X[tuple(key)][0], **options))

    # What the summary says about the model
    def summary(est):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            est.summary()
        return out.getvalue()
    text = summary(given)
    assert "Loss: poisson_multiclass\nFixed Effects: (a,c), b\nComparisons: (a,c) | b\n" in text
    assert "Pairs" not in text
    default = PolyadEstimator().fit(to_frame(Y), NAMES[:3], "Y", X=two[..., 1:], loss="gmm_unleveled")
    assert "Loss: gmm_unleveled\nFixed Effects: (a,b), (a,c), (b,c)\nComparisons: a | b | c\n" in summary(default)
    assert fit(Y, X, fixed_effects=["b"]).fixed_effects_ == ["b", "a", "c"]  # always removed
    assert fit(Y, X, fixed_effects=["a", ("a", "c")]).fixed_effects_ == ["(a,c)", "b"]

    # Choosing comparisons
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        one = by_function(fixed_effects=fe, comparisons=[("a", "c"), "b"], X_indices=[("a", "b")])
    assert one.comparisons_ == ["(a,c) | b"] and out.getvalue() == ""
    both = fit(Y, X, fixed_effects=fe, comparisons=[[("a", "c"), "b"], ["a", ("b", "c")]])
    same(full, both)
    # (a,c) | b is a two-way problem whose rows are the pairs (a, c)
    two_way = fit(Y.transpose(0, 2, 1).reshape(48, 12), X.transpose(0, 2, 1, 3).reshape(48, 12, 1))
    np.testing.assert_allclose(one.beta_, two_way.beta_, atol=1e-5)
    assert fit(Y, X, fixed_effects=fe, comparisons=["a", "b"]).comparisons_ == ["a | b, same c"]

    messages = [
        error(lambda: fit(Y, X)),
        error(lambda: fit(Y, X, fixed_effects=[("a", "b")])),
        error(lambda: fit(Y, X[:, :1], fixed_effects=fe, X_indices=[("a", "b")])),
        error(lambda: fit(Y, X, fixed_effects=fe, X_indices=["a"])),
        error(lambda: by_function(fixed_effects=fe, X_indices=["a"])),
        error(lambda: fit(Y, X, fixed_effects=["z"])),
        error(lambda: fit(Y, X, fixed_effects=("a", "c")), TypeError),
        error(lambda: fit(Y, X, fixed_effects=fe, X_indices=[("a", "b"), "a"])),
        error(lambda: fit(Y, X, fixed_effects=[("a", "c")], comparisons=["a", ("b", "c")])),
        error(lambda: fit(Y, X, fixed_effects=fe, comparisons=[("a", "b"), "c"])),
        error(lambda: fit(Y, X, fixed_effects=fe, comparisons=[("a", "b")])),
        error(lambda: fit(Y, X[:, :, :, 0:0], beta_init=[0.0], fixed_effects=fe)),
        error(lambda: fit(Y, X[:, :, :, 0:0], fixed_effects=fe)),
    ]
    print("inputs: all forms agree; errors read:")
    for message in messages:
        print("   ", message)


# ------------------------------------------------------------ coverage

def check_coverage(replications=150):
    """Estimates and 95% intervals when the outcome is Poisson."""
    for n_ds, c, fe, x in [((25, 25, 4), -3.0, [("a", "c"), "b"], ["ab"]),
                           ((25, 25, 4), -3.0, [("a", "c"), ("b", "c")], ["ab", "abc"]),
                           ((25, 25, 4), -3.3, ["a", "b", "c"], ["ab", "abc"]),
                           ((12, 12, 12, 4), -3.5, [("a", "b"), ("b", "c"), ("a", "c"), "d"], ["abc"])]:
        effects = parse_fixed_effects(fe, NAMES[:len(n_ds)])
        X_positions = [frozenset(NAMES.index(z) for z in g) for g in x]
        beta = np.array([1.0, -0.5])[:len(x)]
        b, se = [], []
        for seed in range(replications):
            Y, X, _ = network(np.random.default_rng(seed), n_ds, effects, X_positions, beta, c)
            est = fit(Y, X, fixed_effects=fe)
            b.append(est.beta_)
            se.append(np.sqrt(np.diag(est.var_)))
        b, se = np.array(b), np.array(se)
        cover = (np.abs(b - beta) < 1.96 * se).mean(axis=0)
        print(f"coverage: {'; '.join(est.comparisons_):28s} mean {b.mean(0).round(3)} sd {b.std(0, ddof=1).round(3)} "
              f"mean se {se.mean(0).round(3)} coverage {cover.round(2)}", flush=True)
        assert (np.abs(b.mean(0) - beta) < 4 * b.std(0, ddof=1) / np.sqrt(replications) + 0.03).all()
        assert (cover > 0.87).all()


if __name__ == "__main__":
    for part in sys.argv[1:] or ("rule", "objective", "variance", "inputs", "coverage"):
        globals()[f"check_{part}"]()
