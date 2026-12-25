"""
Checks of the binomial loss against brute force, Bernoulli and Poisson.
"""
import itertools
import numpy as np
from scipy.stats import binom
from src.polyads.data import generate_data
from src.polyads.model import PolyadEstimator

BETA = np.array([1.0, -0.5])


def brute_force_loss(Y, N, X, beta, fixed_effects):
    """Mean of -log P(Y | orbit) over every active polyad, from binomial pmfs."""
    D = Y.ndim
    P = 1 / (1 + np.exp(-(X @ beta + fixed_effects)))
    losses = []
    for pairs in itertools.product(*[itertools.combinations(range(n), 2) for n in Y.shape]):
        corners = list(itertools.product((0, 1), repeat=D))
        idx = tuple(np.array([pairs[d][c[d]] for c in corners]) for d in range(D))
        s = np.array([(-1) ** sum(c) for c in corners])
        y, n, p = Y[idx], N[idx], P[idx]
        orbit = [y + r * s for r in range(-n.max(), n.max() + 1)]
        orbit = [z for z in orbit if (z >= 0).all() and (z <= n).all()]
        if len(orbit) > 1:
            logp = np.array([binom.logpmf(z, n, p).sum() for z in orbit])
            losses.append(np.logaddexp.reduce(logp) - binom.logpmf(y, n, p).sum())
    return np.mean(losses), len(losses)


def fit(df, X, loss, beta_init=BETA, max_iter=100, **kwargs):
    cols = df.columns.tolist()
    est = PolyadEstimator(loss=loss, max_iter=max_iter, tol=1e-6)
    return est.fit(df, cols[:-1], cols[-1], beta_init, X=X, **kwargs)


def to_frame(Y):
    import pandas as pd
    keys = np.where(Y > 0)
    return pd.DataFrame({**{f"i_{d}": k for d, k in enumerate(keys)}, "Y": Y[keys]})


if __name__ == "__main__":
    # The loss at BETA equals brute force whatever the fixed effects (D = 2, 3, 4)
    for n_ds, c in [((7, 8), -0.5), ((5, 5, 4), -0.5), ((5, 4, 4, 4), 1.0)]:
        rng = np.random.default_rng(0)
        N = rng.integers(0, 7, size=n_ds)
        Y, X, linpred, _ = generate_data(0, n_ds, c, np.inf, BETA, return_full=True,
                                         y_mode="binomial", trials=N)
        est = fit(to_frame(Y), X, "binomial", max_iter=1, trials=N)
        est_f = fit(to_frame(Y), X, "binomial", max_iter=1, trials=lambda key: N[tuple(key)])
        for effects in (0.0, linpred - X @ BETA):
            loss, n_active = brute_force_loss(Y, N, X, BETA, effects)
            assert n_active == est.n_polyads_ == est_f.n_polyads_
            np.testing.assert_allclose([est.loss_, est_f.loss_], loss, rtol=1e-6)
        print(f"D={len(n_ds)}: {n_active} active polyads, loss {est.loss_:.6f} = brute force {loss:.6f}")

    # One trial gives the Bernoulli estimator, many trials the Poisson one
    df, X = generate_data(1, (25, 25, 25), -2, np.inf, BETA, y_mode="bernoulli")
    a, b = fit(df, X, "bernoulli"), fit(df, X, "binomial", trials=1)
    assert a.n_polyads_ == b.n_polyads_
    np.testing.assert_allclose(a.beta_, b.beta_, rtol=1e-5)
    np.testing.assert_allclose(a.var_, b.var_, rtol=1e-4)
    print("N=1 matches bernoulli:", a.beta_, b.beta_)

    df, X = generate_data(1, (25, 25, 25), -3, np.inf, BETA)
    a, b = fit(df, X, "poisson_multiclass"), fit(df, X, "binomial", trials=10**7)
    assert a.n_polyads_ == b.n_polyads_
    np.testing.assert_allclose(a.beta_, b.beta_, rtol=1e-4)
    print("N=1e7 matches poisson:", a.beta_, b.beta_)
