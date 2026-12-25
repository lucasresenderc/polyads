#!/usr/bin/env python3
"""
Replication script for jss_polyads.tex. Install the package first (pip install .),
then, from the repository root:

    python paper/jss_polyads.py                    # everything
    python paper/jss_polyads.py listings checks    # selected parts
    python paper/jss_polyads.py --quick            # small version, for testing the script

Each part writes to paper/results/, and jss_polyads.tex picks those files up when it
is compiled again. --quick writes to paper/results_quick/, which the paper ignores.

Part           Paper          Output
listings       Section 4      listing_{poisson,bernoulli,binomial,gmm}.txt
case_study     Section 5      case_study.tex, case_study.txt (trip counts), listing_case.txt
                              downloads 13 public files to paper/data/ on the first run
checks         Section 6.1    checks.tex
mc_poisson     Section 6.2    mc_poisson.tex
mc_logit       Section 6.2    mc_logit.tex
scaling        Section 6.3    scaling.tex  (PPML needs pyfixest, also in case_study)
variance       Section 6.4    variance.tex
"""
import argparse
import contextlib
import io
import itertools
import platform
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom, poisson

from polyads import PolyadEstimator, generate_data, generate_jochmans_panel

BETA = np.array([1.0, -0.5])
PARTS = ("listings", "case_study", "checks", "mc_poisson", "mc_logit", "scaling", "variance")


def fit(df, X, loss, beta_init=None, trials=None, **options):
    columns = df.columns.tolist()
    beta_init = np.zeros(X.shape[-1]) if beta_init is None else beta_init
    return PolyadEstimator(loss=loss, **options).fit(
        df, columns[:-1], columns[-1], beta_init, X=X, trials=trials)


def table(rows):
    return "".join(" & ".join(row) + r" \\" + "\n" for row in rows)


def code(loss):
    return r"\code{" + loss.replace("_", r"\_") + "}"


# ---------------------------------------------------------------- Section 4: listings

def listing_poisson():
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-4, shape=np.inf, beta=BETA)
    est = PolyadEstimator(loss="poisson_multiclass")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", np.zeros(2), X=X)
    est.summary()


def listing_bernoulli():
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-3.5, shape=np.inf, beta=BETA,
                          y_mode="bernoulli")
    est = PolyadEstimator(loss="bernoulli")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", np.zeros(2), X=X)
    est.summary()


def listing_binomial():
    trials = np.random.default_rng(1).integers(1, 10, size=(40, 40, 40))
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-5, shape=np.inf, beta=BETA,
                          y_mode="binomial", trials=trials)
    est = PolyadEstimator(loss="binomial")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", np.zeros(2), X=X, trials=trials)
    est.summary()


def listing_gmm():
    df, X = generate_jochmans_panel(seed=1, design=1, n=50, m=50, prob_non_zero=0.05)
    est = PolyadEstimator(loss="gmm_unleveled")
    est.fit(df, ["i_0", "i_1"], "Y", np.zeros(1), X=X)
    est.summary()


def listings(out, quick):
    for listing in (listing_poisson, listing_bernoulli, listing_binomial, listing_gmm):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            listing()
        (out / f"{listing.__name__}.txt").write_text(buffer.getvalue().expandtabs(4))


# ------------------------------------------------------------- Section 5: case study

# Healthy Ride (Pittsburgh) rentals and station list of 2018 Q4, Western Pennsylvania
# Regional Data Center, CC BY
WPRDC = "https://data.wprdc.org/datastore/dump/{}?format=csv"
STATIONS = "ee68b39f-acd0-4499-8554-07cdbd3f787c"
RENTALS = {
    "2015Q4": "7fe58023-39be-4fa5-a7b7-27d7b0e077a7",
    "2016Q1": "92a1a819-2750-4625-88e3-48cf3dd87794",
    "2016Q2": "ebd54bd3-6e46-4941-af21-65bdc3fb4ced",
    "2016Q3": "2617daa2-4f89-4e2c-9be9-98254f1d8352",
    "2016Q4": "c2608a60-9282-4e3d-b45d-a0306b75a3c9",
    "2017Q1": "102b0be5-aa3f-48b5-9306-e628ae1ae44d",
    "2017Q2": "2c29e217-935d-4d66-909f-9f1b060ed36c",
    "2017Q3": "7c5a30a3-797d-4861-b979-6bb4298b7d0d",
    "2017Q4": "fc3bf582-3ea1-497b-bb0e-8a92d985f28b",
    "2018Q1": "f8e0d66b-3958-4c8c-97d0-4351b9dfb222",
    "2018Q2": "030d12a3-fda6-4f2c-a508-ff23a4ecf195",
    "2018Q3": "24c8a7c0-ea06-441e-b07f-950547194c1b",
}


def read_wprdc(name, resource):
    """Read one file, downloading it to paper/data/ the first time."""
    path = Path(__file__).parent / "data" / f"{name}.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        request = urllib.request.Request(WPRDC.format(resource), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            path.write_bytes(response.read())
    return pd.read_csv(path)


def bike_trips():
    """Trips and trips of at most 15 minutes by origin, destination and quarter, and distances in km."""
    rentals = pd.concat([read_wprdc(quarter, resource).assign(quarter=t)
                         for t, (quarter, resource) in enumerate(RENTALS.items())])
    # The 50 stations of the first year, without 1018, which was closed for part of the period
    codes = {str(station): k for k, station in enumerate(s for s in range(1000, 1050) if s != 1018)}
    # Station numbers are read as 1000 or 1000.0, depending on whether a file has missing values
    for column, station in (("i", "From station id"), ("j", "To station id")):
        rentals[column] = rentals[station].astype(str).str.replace(".0", "", regex=False).map(codes)
    rentals = rentals.dropna(subset=["i", "j"]).astype({"i": int, "j": int})
    rentals["short"] = rentals["Tripduration"] <= 15 * 60

    trips, short = np.zeros((2, len(codes), len(codes), len(RENTALS)), dtype=int)
    index = tuple(rentals[["i", "j", "quarter"]].values.T)
    np.add.at(trips, index, 1)
    np.add.at(short, index, rentals["short"].values)

    stations = read_wprdc("stations", STATIONS)
    stations = stations.assign(k=stations["Station #"].astype(str).map(codes)).dropna(subset=["k"])
    position = np.radians(stations.sort_values("k")[["Latitude", "Longitude"]].values.astype(float))
    lat, lon = position.T
    distance = 6371 * np.hypot(lat[:, None] - lat, (lon[:, None] - lon) * np.cos(lat.mean()))
    return trips, short, distance


def long_format(Y):
    keys = np.nonzero(Y)
    return pd.DataFrame({"i": keys[0], "j": keys[1], "t": keys[2], "trips": Y[keys]})


def case_study(out, quick):
    trips, short, distance = bike_trips()
    S = 12 if quick else len(distance)
    trips, short, distance = trips[:S, :S], short[:S, :S], distance[:S, :S]

    # Covariates: (distance, round trip) x (last four of eight quarters)
    X = np.zeros((S, S, 8, 2))
    X[:, :, 4:, 0] = distance[:, :, None]
    X[:, :, 4:, 1] = np.eye(S)[:, :, None]
    after, before = slice(4, 12), slice(0, 8)  # quarters around October 2017 and October 2016
    df = long_format(trips[..., after])

    def listing():
        est = PolyadEstimator(loss="poisson_multiclass")
        est.fit(df, ["i", "j", "t"], "trips", np.zeros(2), X=X)
        est.summary()
        return est

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        main = listing()
    (out / "listing_case.txt").write_text(buffer.getvalue().expandtabs(4))

    fits = [
        ("Trips", "poisson_multiclass", main),
        ("Trips", "gmm_unleveled", fit(df, X, "gmm_unleveled")),
        (r"Trips $\leq 15$ min", "binomial",
         fit(long_format(short[..., after]), X, "binomial", trials=trips[..., after])),
        ("Trips, placebo", "poisson_multiclass",
         fit(long_format(trips[..., before]), X, "poisson_multiclass")),
        (r"Trips $\leq 15$ min, placebo", "binomial",
         fit(long_format(short[..., before]), X, "binomial", trials=trips[..., before])),
    ]

    def cells(beta, se):
        return [f"${b:.3f}$ ({s:.3f})" for b, s in zip(beta, se)]

    rows = [[label, code(loss)] + cells(est.beta_, np.sqrt(np.diag(est.var_)))
            + [f"{est.n_polyads_:,}" if est.converged_ else "not converged"]
            for label, loss, est in fits]
    ppml = ppml_fit(df, X.shape[:-1], X)
    if ppml is not None:
        rows.insert(2, ["Trips", r"PPML (\pkg{pyfixest})"] + cells(ppml.coef(), ppml.se()) + ["--"])
    (out / "case_study.tex").write_text(table(rows))

    lines = ["quarter  trips  links  share of trips up to 15 minutes"]
    for t, quarter in enumerate(RENTALS):
        lines.append(f"{quarter}  {trips[..., t].sum():6d}  {(trips[..., t] > 0).sum():5d}  "
                     f"{short[..., t].sum() / trips[..., t].sum():.3f}")
    lines.append(f"links 2016Q4-2018Q3: {len(df)} of {X[..., 0].size} cells")
    lines.append(f"share of these links with a single trip: {(df['trips'] == 1).mean():.3f}")
    (out / "case_study.txt").write_text("\n".join(lines) + "\n")


# ------------------------------------------------- Section 6.1: checks by brute force

def brute_force(Y, N, logpmf):
    """Mean of -log P(Y | orbit) over all active polyads, from the probability function."""
    D = Y.ndim
    corners = np.array(list(itertools.product((0, 1), repeat=D)))
    s = (-1) ** corners.sum(axis=1)
    losses = []
    for pairs in itertools.product(*[itertools.combinations(range(n), 2) for n in Y.shape]):
        idx = tuple(np.array(pairs)[d, corners[:, d]] for d in range(D))
        y, upper = Y[idx], N[idx]
        orbit = [y + r * s for r in range(-Y.max(), Y.max() + 1)]
        orbit = [z for z in orbit if (z >= 0).all() and (z <= upper).all()]
        if len(orbit) > 1:
            logp = np.array([logpmf(z, idx).sum() for z in orbit])
            losses.append(np.logaddexp.reduce(logp) - logpmf(y, idx).sum())
    return np.mean(losses), len(losses)


def checks(out, quick):
    rows = []
    for loss, n_ds, c in itertools.product(
            ("poisson_multiclass", "bernoulli", "binomial"), ((8, 9), (6, 6, 5)), (-0.5,)):
        mode = loss.split("_")[0]
        trials = np.random.default_rng(1).integers(0, 7, size=n_ds) if mode == "binomial" else None
        Y, X, linpred, _ = generate_data(1, n_ds, c, np.inf, BETA, return_full=True,
                                         y_mode=mode, trials=trials)
        keys = np.where(Y > 0)
        df = pd.DataFrame({**{f"i_{d}": k for d, k in enumerate(keys)}, "Y": Y[keys]})
        if mode == "poisson":
            N, logpmf = np.full(n_ds, np.inf), lambda z, i: poisson.logpmf(z, np.exp(linpred[i]))
        else:
            N = np.ones(n_ds, dtype=int) if trials is None else trials
            logpmf = lambda z, i: binom.logpmf(z, N[i], 1 / (1 + np.exp(-linpred[i])))
        # One Newton iteration reports the loss at beta_init
        est = fit(df, X, loss, beta_init=BETA, trials=trials, max_iter=1)
        value, n_active = brute_force(Y, N, logpmf)
        rows.append([code(loss), str(len(n_ds)), str(n_active), str(est.n_polyads_),
                     f"{value:.8f}", f"{est.loss_:.8f}"])
    (out / "checks.tex").write_text(table(rows))


# ------------------------------------------------------- Sections 6.2 and 6.4: Monte Carlo

def replicate(job):
    """Simulate one panel and fit it with each (loss, estimator options) pair."""
    seed, n_side, c, y_mode, trials, fits = job
    n_ds = (n_side,) * 3
    if trials == "varying":
        trials = np.random.default_rng(10**6 + seed).integers(1, 10, size=n_ds)
    df, X = generate_data(seed, n_ds, c, np.inf, BETA, y_mode=y_mode, trials=trials)
    results = []
    for loss, options in fits:
        est = fit(df, X, loss, trials=trials if loss == "binomial" else None, **options)
        results.append((est.beta_, np.sqrt(np.diag(est.var_)), est.converged_, est.time_))
    return results


def simulate(pool, n_rep, *design):
    """Per fit: estimates [R, p], standard errors [R, p], convergence [R] and time [R]."""
    reps = pool.map(replicate, [(seed, *design) for seed in range(1, n_rep + 1)])
    return [[np.array(v) for v in zip(*fits)] for fits in zip(*reps)]


def coverage(beta, se):
    return (np.abs(beta - BETA) <= 1.96 * se).mean(axis=0)


def summary_cells(beta, se, converged, _):
    mean, sd, cover = beta.mean(axis=0), beta.std(axis=0, ddof=1), coverage(beta, se)
    cells = [f"${mean[j]:.3f}$ ({sd[j]:.3f}) [{cover[j]:.2f}]" for j in range(BETA.size)]
    return cells + [str(int(converged.sum()))]


def mc_poisson(out, quick, processes):
    losses = ("poisson_multiclass", "poisson_binary", "gmm_unleveled", "gmm_leveled")
    n_rep, n_side, c = (4, 20, -3) if quick else (100, 100, -5)
    with Pool(processes) as pool:
        runs = simulate(pool, n_rep, n_side, c, "poisson", None, [(loss, {}) for loss in losses])
    (out / "mc_poisson.tex").write_text(
        table([code(loss)] + summary_cells(*run) for loss, run in zip(losses, runs)))


def mc_logit(out, quick, processes):
    n_rep, n_side = (4, 12) if quick else (100, 20)
    designs = (
        ("$N_i = 1$", -2, "bernoulli", None, ("bernoulli",)),
        ("$N_i = 5$", -3, "binomial", 5, ("binomial", "poisson_multiclass")),
        ("$N_i$ varying", -3, "binomial", "varying", ("binomial",)),
    )
    rows = []
    with Pool(processes) as pool:
        for label, c, y_mode, trials, losses in designs:
            runs = simulate(pool, n_rep, n_side, c, y_mode, trials, [(loss, {}) for loss in losses])
            rows += [[label, code(loss)] + summary_cells(*run) for loss, run in zip(losses, runs)]
    (out / "mc_logit.tex").write_text(table(rows))


def variance(out, quick, processes):
    thresholds = (0.0, 0.1, 1.0)  # with D = 3, anything from 1/3 on is the projection
    n_rep, n_side, c = (4, 20, -3) if quick else (100, 40, -3.5)
    fits = [("poisson_multiclass", {"variance_threshold": t}) for t in thresholds]
    with Pool(processes) as pool:
        runs = simulate(pool, n_rep, n_side, c, "poisson", None, fits)
    rows = []
    for t, (beta, se, _, seconds) in zip(thresholds, runs):
        ratio, cover = se.mean(axis=0) / beta.std(axis=0, ddof=1), coverage(beta, se)
        rows.append([f"{t:.1f}", f"{ratio[0]:.2f}", f"{ratio[1]:.2f}",
                     f"{cover[0]:.2f}", f"{cover[1]:.2f}", f"{np.median(seconds):.2f}"])
    (out / "variance.tex").write_text(table(rows))


# ------------------------------------------------------------------ Section 6.3: scaling

def ppml_fit(df, n_ds, X):
    """PPML on all n cells with pyfixest, clustered by the first D - 1 dimensions,
    or None if pyfixest is not installed."""
    try:
        import pyfixest
    except ImportError:
        return None
    D = len(n_ds)
    index = np.indices(n_ds).reshape(D, -1)
    data = pd.DataFrame({"x0": X[..., 0].ravel(), "x1": X[..., 1].ravel(), "Y": 0})
    data.loc[np.ravel_multi_index(tuple(df.iloc[:, :D].values.T), n_ds), "Y"] = df.iloc[:, D].values
    for d in range(D):
        data[f"f{d}"] = np.ravel_multi_index(
            tuple(index[k] for k in range(D) if k != d), tuple(n_ds[k] for k in range(D) if k != d))
    return pyfixest.fepois("Y ~ x0 + x1 | " + " + ".join(f"f{d}" for d in range(D)), data=data,
                           vcov={"CRV1": f"f{D - 1}"})


def scaling(out, quick):
    # About 1e6 cells throughout; a two-way panel has ~|E|^2 / 2 active polyads, hence fewer edges
    designs = (((1000, 1000), (250, 500, 1000)), ((100, 100, 100), (2000, 4000, 8000, 16000)))
    if quick:
        designs = (((100, 100), (100,)), ((30, 30, 30), (500,)))
    rows = []
    for n_ds, targets in designs:
        for k, target in enumerate((targets[0],) + targets):
            # E[exp(linpred - c)] = exp(|beta|^2 / 2 + D 0.25^2 / 2) for the simulated features
            c = np.log(target / np.prod(n_ds)) - (BETA @ BETA + len(n_ds) * 0.25**2) / 2
            df, X = generate_data(1, n_ds, c, np.inf, BETA)
            est = fit(df, X, "poisson_multiclass")
            start = time.time()
            try:
                ppml = ppml_fit(df, n_ds, X)
            except ValueError as error:  # pyfixest raises this when it does not converge
                if "converge" not in str(error):
                    raise
                ppml = "failed"
            seconds = time.time() - start
            if k > 0:  # the first fit only compiles
                if ppml in (None, "failed"):
                    ppml_cells = ["--" if ppml is None else "no convergence", "--"]
                else:
                    ppml_cells = [f"${ppml.coef().iloc[0]:.3f}$ ({ppml.se().iloc[0]:.3f})", f"{seconds:.2f}"]
                rows.append([str(len(n_ds)), f"{est.n_edges_:,}", f"{est.n_polyads_:,}",
                             f"${est.beta_[0]:.3f}$ ({np.sqrt(est.var_[0, 0]):.3f})", f"{est.time_:.2f}"]
                            + ppml_cells)
    (out / "scaling.tex").write_text(table(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", default=[], help=f"any of {PARTS}; default all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()

    out = Path(__file__).parent / ("results_quick" if args.quick else "results")
    out.mkdir(exist_ok=True)
    for part in args.parts or PARTS:
        start = time.time()
        if part in ("mc_poisson", "mc_logit", "variance"):
            globals()[part](out, args.quick, args.processes)
        else:
            globals()[part](out, args.quick)
        print(f"{part}: {time.time() - start:.0f} s", flush=True)

    versions = (f"Python {platform.python_version()}, NumPy {np.__version__}, "
                f"pandas {pd.__version__}, SciPy {scipy.__version__}, Numba {numba.__version__}, "
                f"{platform.platform()}")
    (out / "session.txt").write_text(versions + "\n")
    print(versions)
