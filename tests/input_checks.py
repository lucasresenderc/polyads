"""
Checks of what the package does with unsuitable data, with the units of the data, and with X and eval_X.

Usage: python tests/input_checks.py
"""
import contextlib
import io
import warnings
import numpy as np
import pandas as pd
import polyads
from polyads import PolyadEstimator, generate_data, generate_jochmans_panel

BETA = np.array([1.0, -0.5])
I = ["i_0", "i_1", "i_2"]
df, X = generate_data(seed=1, n_ds=(20, 20, 20), c=-3, shape=np.inf, beta=BETA)


def fit(data=df, indices=I, values="Y", options={}, **kwargs):
    if "eval_X" not in kwargs:
        kwargs.setdefault("X", X)
    return PolyadEstimator(**options).fit(data, indices, values, **kwargs)


def error(kind, text, call):
    try:
        call()
    except kind as e:
        assert text in str(e), str(e)
        print("   ", e)
        return
    raise AssertionError(f"no error: {text}")


def warned(text, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est = call()
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    if text is None:
        assert not caught, [str(w.message) for w in caught]
    else:
        assert any(text in message for message in messages), messages
        assert all(w.filename == __file__ for w in caught), [w.filename for w in caught]  # points at the caller
    return est


def summary(est):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        est.summary()
    return out.getvalue()


def replace(column, change):
    data = df.copy()
    data[column] = change(data[column])
    return data


def check_errors():
    print("errors read:")
    error(ValueError, "repeat a cell", lambda: fit(pd.concat([df, df.iloc[:3]])))
    error(TypeError, "pd.factorize", lambda: fit(replace("i_0", lambda i: "c" + i.astype(str))))
    error(TypeError, "pd.factorize", lambda: fit(replace("i_2", lambda i: pd.Timestamp("2020-01-01"))))
    error(ValueError, "negative codes", lambda: fit(replace("i_0", lambda i: i.where(i > 0, -1))))
    error(ValueError, "not integers", lambda: fit(replace("i_0", lambda i: i + 0.5)))
    error(ValueError, "NaN", lambda: fit(replace("i_0", lambda i: i.where(i > 0))))
    error(ValueError, "contains the code 2019", lambda: fit(replace("i_2", lambda i: i + 2000)))
    error(ValueError, "contains the code 19", lambda: fit(X=X[:15]))
    error(ValueError, "nothing to estimate", lambda: fit(df.iloc[:0]))
    error(ValueError, "nothing to estimate", lambda: fit(replace("Y", lambda y: 0)))
    error(TypeError, "must contain numbers", lambda: fit(replace("Y", lambda y: "a")))
    error(ValueError, "one name for each", lambda: fit(names=["distance"]))
    error(ValueError, "one name for each", lambda: fit(names="ab"))
    error(ValueError, "NaN or infinite for the cell", lambda: fit(
        eval_X=lambda key: [X[tuple(key)][0], -np.inf if key[0] == key[1] else 0.0]))
    error(ValueError, "returned 1 values", lambda: fit(eval_X=lambda key: X[tuple(key)][:1], beta_init=[0, 0]))
    error(ValueError, "one row of covariates per cell", lambda: fit(  # a function of one cell, declared as batched
        eval_X=lambda key: np.array([key[0][0], key[1][0]]), eval_X_batched=True, beta_init=[0, 0]))
    error(ValueError, "one row of covariates per cell", lambda: fit(
        eval_X=lambda cells: X[tuple(cells.T)].T, eval_X_batched=True, beta_init=[0, 0]))
    error(ValueError, "needs a function", lambda: fit(eval_X_batched=True))
    binomial = dict(loss="binomial")
    error(ValueError, "trials has length 15", lambda: fit(trials=np.full((15, 20, 20), 9), **binomial))
    error(ValueError, "one axis for each", lambda: fit(trials=np.full((20, 20), 9), **binomial))
    error(ValueError, "finite", lambda: fit(trials=np.nan, **binomial))


def check_warnings():
    est = warned(None, fit)
    assert est.converged_
    warned("did not converge", lambda: fit(options=dict(max_iter=2)))
    capped = warned("not a random sample", lambda: fit(options=dict(max_n_polyads=50)))
    assert capped.n_polyads_ == 50 and "Maximum number of polyads" in summary(capped)
    # The binomial loss drops some of the polyads found, and the limit must still be reported
    trials = int(df.Y.max())
    assert warned("not a random sample", lambda: fit(
        loss="binomial", trials=trials, options=dict(max_n_polyads=50))).n_polyads_ <= 50
    warned("No active polyads", lambda: fit(df.iloc[:2]))
    singular = warned("cannot be told apart", lambda: fit(X=np.concatenate([X, 2 * X[..., :1]], axis=-1)))
    assert "singular Hessian" in summary(singular) and np.isinf(singular.var_).all()
    # A covariate that cancels only up to rounding: x_ijt = a_it + b_jt with 32-bit numbers
    rng = np.random.default_rng(0)
    absorbed = (rng.normal(size=(20, 1, 20)) + rng.normal(size=(1, 20, 20)) + 7).astype(np.float32)[..., None]
    for loss in ("poisson_multiclass", "gmm_unleveled"):
        warned("cannot be told apart", lambda: fit(X=absorbed, loss=loss))
    panel, x = generate_jochmans_panel(seed=1, design=1, prob_non_zero=0.05)
    negative = warned("variance of a coefficient is negative", lambda: fit(
        panel, I[:2], X=x, loss="gmm_leveled"))
    assert "NaN because the estimated variance is negative" in summary(negative)

    with warnings.catch_warnings(record=True) as caught:  # the package leaves the user's filters alone
        warnings.simplefilter("always")
        warnings.warn("a", FutureWarning)
        assert len(caught) == 1
    print("warnings: given when needed, and only then")


def check_units():
    """Changing the units of a covariate or of the outcome changes the estimates in proportion."""
    for loss in ("poisson_multiclass", "bernoulli", "gmm_unleveled", "gmm_leveled"):
        # A network in which all the estimators converge
        data, x = generate_data(seed=7, n_ds=(20, 20, 20), c=-3, shape=np.inf, beta=BETA)
        if loss == "bernoulli":
            data["Y"] = 1
        options = dict(tol=1e-8)
        base = warned(None, lambda: fit(data, X=x, loss=loss, options=options))
        for unit in (1e-6, 1e-3, 30.0, 1e5):
            factor = np.array([unit, 1.0])
            est = warned(None, lambda: fit(data, X=x * factor, loss=loss, options=options))
            np.testing.assert_allclose(est.beta_ * factor, base.beta_, rtol=1e-6)
            np.testing.assert_allclose(est.var_ * np.outer(factor, factor), base.var_, rtol=1e-6)
            np.testing.assert_allclose(est.hessian_ / np.outer(factor, factor), base.hessian_, rtol=1e-5)
            if not loss.startswith("gmm"):
                np.testing.assert_allclose(est.loss_, base.loss_, rtol=1e-6)
            else:
                est = warned(None, lambda: fit(data.assign(Y=data.Y * unit), X=x, loss=loss, options=options))
                np.testing.assert_allclose(est.beta_, base.beta_, rtol=1e-6)
                np.testing.assert_allclose(est.var_, base.var_, rtol=1e-6)
    # Many covariates, each with little variation: the determinant is tiny, the problem is not singular
    many = np.random.default_rng(0).normal(size=(40, 40, 10)) * (np.random.default_rng(1).random((40, 40, 10)) < 0.05)
    Y = np.random.default_rng(2).poisson(0.3, size=(40, 40))
    keys = np.nonzero(Y)
    est = warned(None, lambda: fit(pd.DataFrame({"i_0": keys[0], "i_1": keys[1], "Y": Y[keys]}), I[:2], X=many))
    assert est.det_ < 1e-8 and np.isfinite(est.var_).all()
    print("units: estimates change in proportion")


def check_eval_X():
    """X, eval_X and its batched form give identical results, and each cell is read once."""
    n_trials = np.random.default_rng(3).integers(0, 9, size=X.shape[:3])
    n_trials[tuple(df[I].values.T)] += df["Y"].values
    models = [dict(loss=loss) for loss in ("poisson_multiclass", "gmm_leveled")]
    models += [dict(loss="binomial", trials=n_trials),
               dict(fixed_effects=I),                                           # five comparisons
               dict(fixed_effects=I, loss="gmm_unleveled"),
               dict(fixed_effects=[("i_0", "i_2"), "i_1"], comparisons=["i_0", "i_1"]),   # one index fixed
               dict(fixed_effects=I, X_indices=[tuple(I), tuple(I)])]
    for model in models:
        cells = {False: [], True: []}

        def one_cell(key, table):
            cells[False].append(tuple(key))
            x = table[tuple(key)]
            key[:] = -1  # changes made by the user's function do not matter
            return x

        def many_cells(keys, table):
            cells[True].extend(map(tuple, keys))
            assert keys.ndim == 2 and keys.shape[1] == 3
            x = table[keys[:, 0], keys[:, 1], keys[:, 2]]
            keys[:] = -1
            return x
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            by_array = fit(**model)
            others = {batched: fit(eval_X=f, eval_X_batched=batched, eval_kwargs={"table": X},
                                   beta_init=[0, 0], **model) for batched, f in ((False, one_cell), (True, many_cells))}
            trials = model.get("trials")
            if trials is not None:
                others["trials"] = fit(loss="binomial", trials=lambda key: trials[tuple(key)])
        for est in others.values():
            for name in ("beta_", "var_", "score_", "hessian_", "n_polyads_", "iterations_"):
                np.testing.assert_array_equal(getattr(est, name), getattr(by_array, name))
        assert cells[False] == cells[True]
        if "X_indices" not in model:  # which reads some cells again to check it
            assert len(set(cells[True])) == len(cells[True])
    # A single covariate may be returned as a vector, and the number of covariates is found alone
    single = fit(X=X[..., 0])
    for f in (lambda c: X[c[:, 0], c[:, 1], c[:, 2], 0], lambda c: X[c[:, 0], c[:, 1], c[:, 2], :1]):
        np.testing.assert_array_equal(fit(eval_X=f, eval_X_batched=True).beta_, single.beta_)
    np.testing.assert_array_equal(
        fit(eval_X=lambda c: X[tuple(c.T)], eval_X_batched=True, X_indices=[tuple(I), tuple(I)]).beta_, fit().beta_)
    error(ValueError, "does not vary with", lambda: fit(
        eval_X=lambda c: X[tuple(c.T)], eval_X_batched=True, X_indices=[tuple(I), tuple(I[:2])], fixed_effects=I))
    print("eval_X: same results as X, and each cell is read once")


def check_forms():
    base = fit(names=["distance", "border"], options=dict(tol=1e-10))
    assert base.converged_ and base.names_ == ["distance", "border"]
    assert "distance  " in summary(base) and "border  " in summary(base)
    for loss in ("poisson_multiclass", "gmm_leveled"):
        by_array = fit(loss=loss)
        for est in (fit(loss=loss, eval_X=lambda key: X[tuple(key)]), fit(loss=loss, indices=tuple(I))):
            np.testing.assert_allclose(est.beta_, by_array.beta_, rtol=1e-12)
            np.testing.assert_allclose(est.var_, by_array.var_, rtol=1e-12)
        assert by_array.names_ == [0, 1]
    zeros = pd.concat([df, pd.DataFrame({"i_0": [0], "i_1": [0], "i_2": [0], "Y": [0]})])  # an explicit zero
    assert not ((df[I] == 0).all(axis=1)).any()
    assert (fit(zeros).beta_ == fit().beta_).all()
    assert polyads.__version__
    print("forms: X, eval_X, tuples and names agree")


if __name__ == "__main__":
    check_errors()
    check_warnings()
    check_units()
    check_eval_X()
    check_forms()
