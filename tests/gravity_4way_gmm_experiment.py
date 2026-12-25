"""
Four-way gravity-style DGP: compare Poisson polyads vs GMM (leveled / unleveled)
at beta_init in {0, true beta}.
"""
import numpy as np
import pandas as pd
from src.polyads.model import PolyadEstimator

N_CITIES = 300
N_SECTORS = 3
S_0 = 1
N_TS = 5
T_0 = 3
R = 5
BETA_TRUE = 20.0
C = -7.0
SEED = 1


def run_dgp(seed):
    rng = np.random.default_rng(seed)
    n_cities, n_sectors, n_ts = N_CITIES, N_SECTORS, N_TS
    s_0, t_0, r, beta, c = S_0, T_0, R, BETA_TRUE, C

    cities_imp = np.arange(n_cities)
    cities_exp = np.arange(n_cities)
    sectors = np.arange(n_sectors)
    ts = np.arange(n_ts)

    X = np.abs(cities_imp[:, None] - cities_exp[None, :])
    X = (X <= r)
    X = (
        X[:, :, None, None]
        * (sectors[None, None, :, None] >= s_0)
        * (ts[None, None, None, :] >= t_0)
        * rng.uniform(size=(n_cities, n_cities, n_sectors, n_ts))
    )

    theta_1 = rng.normal(size=(n_cities, n_sectors, n_ts))
    theta_2 = rng.normal(size=(n_cities, n_sectors, n_ts))
    theta_3 = rng.normal(size=(n_cities, n_cities, n_ts))
    theta_4 = rng.normal(size=(n_cities, n_cities, n_sectors))

    lam = np.exp(
        X * beta + c
        + theta_1[None, :, :, :]
        + theta_2[:, None, :, :]
        + theta_3[:, :, None, :]
        + theta_4[:, :, :, None]
    )
    Y = rng.poisson(lam)

    g1, g2, g3, g4 = np.where(Y > 0)
    df = pd.DataFrame({
        "g1": g1, "g2": g2, "g3": g3, "g4": g4,
        "y": Y[g1, g2, g3, g4],
    })
    return df, X.astype(np.float32), len(df), Y.size


def fit_once(df, X, loss, beta_init, warmup=True):
    cols = ["g1", "g2", "g3", "g4"]
    if warmup:
        w = PolyadEstimator(max_n_polyads=10, use_tqdm=False, loss=loss)
        w.fit(df, cols, "y", beta_init.copy(), X=X)

    est = PolyadEstimator(use_tqdm=False, loss=loss)
    est.fit(df, cols, "y", beta_init.copy(), X=X)
    se = np.sqrt(est.var_[0, 0]) if np.isfinite(est.var_[0, 0]) else np.nan
    return {
        "loss": loss,
        "beta_init": float(beta_init[0]),
        "beta_hat": float(est.beta_[0]),
        "se": float(se),
        "bias": float(est.beta_[0] - BETA_TRUE),
        "converged": est.converged_,
        "iter": est.iterations_,
        "det": est.det_,
        "n_edges": est.n_edges_,
        "n_polyads": est.n_polyads_,
        "score_norm": float(np.linalg.norm(est.score_)),
    }


if __name__ == "__main__":
    df, X, n_edges, n_cells = run_dgp(SEED)
    print(f"seed={SEED}, cells={n_cells:,}, positive edges={n_edges:,}, "
          f"density={100 * n_edges / n_cells:.2f}%")
    print(f"true beta={BETA_TRUE}, c={C}\n")

    configs = [
        ("poisson_multiclass", "Poisson polyads (control)"),
        ("gmm_unleveled", "GMM unleveled"),
        ("gmm_leveled", "GMM leveled"),
    ]
    inits = [("zero", np.zeros(1, dtype=np.float32)), ("true", np.array([BETA_TRUE], dtype=np.float32))]

    header = f"{'Estimator':<28} {'init':>5} {'beta_hat':>8} {'se':>8} {'bias':>8} {'conv':>5} {'iter':>4} {'|score|':>10} {'polyads':>10}"
    print(header)
    print("-" * len(header))

    for loss, label in configs:
        for init_name, beta_init in inits:
            r = fit_once(df, X, loss, beta_init)
            print(
                f"{label:<28} {init_name:>5} {r['beta_hat']:8.3f} {r['se']:8.3f} "
                f"{r['bias']:8.3f} {str(r['converged']):>5} {r['iter']:4d} "
                f"{r['score_norm']:10.2e} {r['n_polyads']:10d}"
            )
        print()
