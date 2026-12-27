#!/usr/bin/env python3
"""
Replication script for jss_polyads.tex. Install the package first (pip install .),
then, from the repository root:

    python paper/jss_polyads.py                    # everything
    python paper/jss_polyads.py listings case_study    # selected parts
    python paper/jss_polyads.py --quick            # small version, for testing the script

Each part writes to paper/results/, and jss_polyads.tex picks those files up when it
is compiled again. --quick writes to paper/results_quick/, which the paper ignores.

Part           Paper          Output
listings       Sections 3-4    listing_*.txt, except listing_case.txt
case_study     Section 5      case_study.tex, case_study.txt (trip counts), listing_case.txt
                              downloads 13 public files to paper/data/ on the first run
mc_poisson     Section 6.1    mc_poisson.tex
mc_logit       Section 6.1    mc_logit.tex
mc_effects     Section 6.1    mc_effects.tex
scaling        Section 6.2    scaling_runs.csv (one line per fit), scaling_estimates.tex,
                              scaling.pdf; needs pyfixest, matplotlib, and Stata with ppmlhdfe.
                              Takes about two days; continues where it stopped, so delete
                              scaling_runs.csv to start again
"""
import argparse
import contextlib
import io
import itertools
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import textwrap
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
PARTS = ("listings", "case_study", "mc_poisson", "mc_logit", "mc_effects", "scaling")


def fit(df, X, loss, beta_init=None, trials=None, **options):
    columns = df.columns.tolist()
    return PolyadEstimator(loss=loss, **options).fit(
        df, columns[:-1], columns[-1], beta_init, X=X, trials=trials)


def table(rows):
    return "".join(" & ".join(row) + r" \\" + "\n" for row in rows)


def code(loss):
    return r"\code{" + loss.replace("_", r"\_") + "}"


# ----------------------------------------------------------- Sections 3 and 4: listings

def listing_poisson():
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-4, shape=np.inf, beta=BETA)
    est = PolyadEstimator(loss="poisson_multiclass")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", X=X)
    est.summary()


def listing_bernoulli():
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-3.5, shape=np.inf, beta=BETA,
                          y_mode="bernoulli")
    est = PolyadEstimator(loss="bernoulli")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", X=X)
    est.summary()


def listing_binomial():
    trials = np.random.default_rng(1).integers(1, 10, size=(40, 40, 40))
    df, X = generate_data(seed=1, n_ds=(40, 40, 40), c=-5, shape=np.inf, beta=BETA,
                          y_mode="binomial", trials=trials)
    est = PolyadEstimator(loss="binomial")
    est.fit(df, ["i_0", "i_1", "i_2"], "Y", X=X, trials=trials)
    est.summary()


def listing_gmm():
    df, X = generate_jochmans_panel(seed=1, design=1, n=50, m=50, prob_non_zero=0.05)
    est = PolyadEstimator(loss="gmm_unleveled")
    est.fit(df, ["i_0", "i_1"], "Y", X=X)
    est.summary()


def compute_features(indices, D_cities, patient_city, doctor_city):
    i, j, t = indices
    city_i = patient_city[i]
    city_j = doctor_city[j]
    return np.array([
        D_cities[city_i, city_j] * (t >= 4)
    ])


def listing_large():
    # Visits of 500 patients to 60 doctors in 8 years. Both live in 20 cities, up to about 4 hours apart
    rng = np.random.default_rng(1)
    position = rng.uniform(0, 3, size=(20, 2))
    D_cities = np.linalg.norm(position[:, None] - position[None], axis=-1)
    patient_city, doctor_city = rng.integers(20, size=500), rng.integers(20, size=60)
    distance = D_cities[patient_city][:, doctor_city]
    theta = rng.normal(scale=0.25, size=(500, 60, 1))
    alpha = rng.normal(scale=0.25, size=(500, 1, 8))
    gamma = rng.normal(scale=0.25, size=(1, 60, 8))
    after = np.arange(8) >= 4
    Y = rng.poisson(np.exp(-3 - 0.5 * distance[..., None] * after + theta + alpha + gamma))
    i, j, t = np.nonzero(Y)
    df = pd.DataFrame({"i": i, "j": j, "t": t, "Y": Y[i, j, t]})
    est = PolyadEstimator()
    est.fit(
        df,
        ["i", "j", "t"],
        "Y",
        eval_X=compute_features,
        eval_kwargs={
            "D_cities": D_cities,
            "patient_city": patient_city,
            "doctor_city": doctor_city,
        },
    )
    est.summary()


def trips():
    """The simulated trips of Section 3.5."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 40, 1, 1))
    a = rng.normal(scale=0.25, size=(40, 1, 40))
    g = rng.normal(scale=0.25, size=(1, 40, 1))
    Y = rng.poisson(np.exp(-5 - 1.0 * x[..., 0] + a + g))
    i, j, t = np.nonzero(Y)
    return pd.DataFrame({"i": i, "j": j, "t": t, "Y": Y[i, j, t]}), x


def listing_effects():
    df, x = trips()
    est = PolyadEstimator(loss="poisson_multiclass")
    est.fit(df, ["i", "j", "t"], "Y", X=x, fixed_effects=[("i", "t"), "j"])
    est.summary()


def print_wrapped(text):
    for line in text.splitlines():
        print(textwrap.fill(line, 72))


def print_error(call):
    try:
        call()
    except ValueError as error:
        print_wrapped(f"ValueError: {error}")


def listing_absorbed():
    df, x = trips()
    print_error(lambda: PolyadEstimator().fit(df, ["i", "j", "t"], "Y", X=x))


def listing_several():
    df, x = trips()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):  # the message comes before the search, so a short one is enough
        PolyadEstimator(max_n_polyads=1000, max_iter=1).fit(
            df, ["i", "j", "t"], "Y", X=x, fixed_effects=["i", "j", "t"])
    print_wrapped(buffer.getvalue())


def listing_comparisons():
    df, x = trips()
    est = PolyadEstimator()
    est.fit(df, ["i", "j", "t"], "Y", X=x,
            fixed_effects=[("i", "t"), "j"], comparisons=["i", "j"])
    est.summary()


def listing_invalid():
    df, x = trips()
    print_error(lambda: PolyadEstimator().fit(
        df, ["i", "j", "t"], "Y", X=x,
        fixed_effects=[("i", "t"), "j"], comparisons=["i", ("j", "t")]))


def listing_attributes():
    df, x = trips()
    est = PolyadEstimator()
    est.fit(df, ["i", "j", "t"], "Y", X=x,
            fixed_effects=[("i", "t"), "j"], comparisons=["i", "j"])
    for expression in ("est.beta_", "np.sqrt(np.diag(est.var_))", "est.n_polyads_",
                       "est.fixed_effects_", "est.comparisons_"):
        print(f">>> {expression}\n{eval(expression)!r}")


def listing_nopolyads():
    df = pd.DataFrame({"i": [0, 0], "j": [0, 1], "Y": [3, 1]})
    X = np.random.default_rng(1).normal(size=(2, 2, 1))
    est = PolyadEstimator()
    est.fit(df, ["i", "j"], "Y", X=X)
    est.summary()


def listing_singular():
    df, x = trips()
    est = PolyadEstimator()
    est.fit(df, ["i", "j", "t"], "Y", X=np.concatenate([x, 2 * x], axis=-1),
            fixed_effects=[("i", "t"), "j"], comparisons=["i", "j"])
    est.summary()


LISTINGS = (listing_large, listing_effects, listing_absorbed, listing_several, listing_comparisons,
            listing_invalid, listing_attributes, listing_nopolyads, listing_singular,
            listing_poisson, listing_bernoulli, listing_binomial, listing_gmm)


def listings(out, quick):
    for listing in LISTINGS:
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
        est.fit(df, ["i", "j", "t"], "trips", X=X)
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
    ppml = ppml_fit(ppml_data(df, X.shape[:-1], X))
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


# ---------------------------------------------------------------- Section 6.1: Monte Carlo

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


# Fixed effects, their label, comparisons (None: chosen by the package) and their label
EFFECTS = (
    ([("i", "t"), "j"], r"$\alpha_{it}+\gamma_j$", None, r"$(i,t)\mid j$"),
    ([("i", "t"), ("j", "t")], r"$\alpha_{it}+\gamma_{jt}$", None, r"$i\mid j$, same $t$"),
    (["i", "j", "t"], r"$\alpha_i+\gamma_j+\delta_t$", None, r"$(i,t)\mid j$ and $i\mid(j,t)$"),
    (["i", "j", "t"], "", [("i", "t"), "j"], r"$(i,t)\mid j$"),
    (["i", "j", "t"], "", ["i", "j"], r"$i\mid j$, same $t$"),
)


def replicate_effects(job):
    """One network whose covariate varies only with i and j, with true coefficient 1."""
    seed, k, n_ds, c = job
    effects, _, comparisons, _ = EFFECTS[k]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(*n_ds[:2], 1, 1))
    eta = c + x[..., 0]
    for effect in effects:
        eta = eta + rng.normal(scale=0.5, size=[n if name in effect else 1 for name, n in zip("ijt", n_ds)])
    Y = rng.poisson(np.exp(eta))
    keys = np.nonzero(Y)
    df = pd.DataFrame({**dict(zip("ijt", keys)), "Y": Y[keys]})
    with contextlib.redirect_stdout(io.StringIO()):  # the message about several comparisons
        est = PolyadEstimator().fit(df, ["i", "j", "t"], "Y", X=x,
                                    fixed_effects=effects, comparisons=comparisons)
    return est.beta_[0], np.sqrt(est.var_[0, 0]), est.n_edges_, est.n_polyads_, est.time_


def mc_effects(out, quick, processes):
    n_rep, n_ds, intercepts = (4, (12, 12, 4), (-2, -1)) if quick else (100, (30, 30, 4), (-4.5, -3))
    rows = []
    with Pool(processes) as pool:
        for k, (_, effects, _, comparison) in enumerate(EFFECTS):
            row = [effects, comparison]
            for c in intercepts:
                beta, se, links, polyads, seconds = np.array(
                    pool.map(replicate_effects, [(seed, k, n_ds, c) for seed in range(1, n_rep + 1)])).T
                cover = (np.abs(beta - 1) <= 1.96 * se).mean()
                row += [f"{np.median(polyads):,.0f}",
                        f"{beta.mean():.3f} ({beta.std(ddof=1):.3f}) [{cover:.2f}]"]
                print(f"mc_effects: {k}, c = {c}: {np.median(links):.0f} links, "
                      f"{np.isfinite(se).sum()} of {n_rep} with an estimate, {np.median(seconds):.2f} s")
            rows.append(row)
    (out / "mc_effects.tex").write_text(table(rows))


# ------------------------------------------------------------------ Section 6.2: scaling

def ppml_data(df, n_ds, X):
    """All n cells with their covariates, one column per fixed effect, and the zeros filled in."""
    D = len(n_ds)
    index = np.indices(n_ds).reshape(D, -1)
    data = pd.DataFrame({f"x{k}": X[..., k].ravel() for k in range(X.shape[-1])})
    data["Y"] = 0
    data.loc[np.ravel_multi_index(tuple(df.iloc[:, :D].values.T), n_ds), "Y"] = df.iloc[:, D].values
    for d in range(D):
        data[f"f{d}"] = np.ravel_multi_index(
            tuple(index[k] for k in range(D) if k != d), tuple(n_ds[k] for k in range(D) if k != d))
    return data


def ppml_fit(data):
    """PPML with pyfixest, clustered by the first D - 1 dimensions, or None if not installed."""
    try:
        import pyfixest
    except ImportError:
        return None
    x, f = ([c for c in data.columns if c.startswith(letter)] for letter in "xf")
    return pyfixest.fepois(f"Y ~ {' + '.join(x)} | {' + '.join(f)}", data=data, vcov={"CRV1": f[-1]})


# Sparse networks as in Resende et al. (2025): |E| = C sqrt(n), with n growing.
# For each D: true beta, number of values of i_1 (and i_2) for each n, values of C
SPARSE = {
    2: (1, (450, 900, 1800), (0.125, 0.25, 0.5, 1)),
    3: (1, (200, 400, 800), (1, 2, 4, 8, 16)),
    4: (20, (116, 232, 463), (1, 2, 4, 8, 16)),
}
SPARSE_QUICK = {2: (1, (60, 90), (0.5, 1)), 3: (1, (40, 60), (4, 8)), 4: (20, (30, 40), (4, 8))}


def sparse_designs(quick):
    """All (D, side, C) to be timed."""
    if quick:
        return [(D, side, C) for D, (_, sides, constants) in SPARSE_QUICK.items()
                for side in sides for C in constants]
    return [(D, side, C) for D, (_, sides, constants) in SPARSE.items() for side in sides
            for C in constants]


def sparse_network(D, side, C, seed):
    """Poisson network with about C sqrt(n) links; the intercept is set to reach that number."""
    rng = np.random.default_rng(seed)
    noise = lambda *shape: rng.normal(0, 0.25, shape)
    if D == 2:    # the first period of the three-way design
        w, v = noise(side, 1), noise(1, side)
        x = w + v + noise(side, side)
        eta = x + w + v
    elif D == 3:  # Section 6.1 of the arXiv paper: five periods, covariate correlated over time
        u, w, v = noise(side, side, 1), noise(side, 1, 5), noise(1, side, 5)
        x = np.zeros((side, side, 5))
        for t in range(5):
            x[:, :, t] = x[:, :, t - 1] / 2 + w[:, :, t] + v[:, :, t] + noise(side, side)
        eta = x + u + w + v
    else:         # Appendix C of the arXiv paper: cities x cities x 3 sectors x 5 periods, local shocks
        n_ds = (side, side, 3, 5)
        i, j, k, t = np.ogrid[:side, :side, :3, :5]
        x = (abs(i - j) <= 5) * (k >= 1) * (t >= 3) * rng.uniform(size=n_ds)
        eta = 20 * x
        for d in range(4):
            eta = eta + rng.normal(size=tuple(1 if e == d else m for e, m in enumerate(n_ds)))
    mean = np.exp(eta - eta.max())
    low, high = -60.0, 60.0  # bisection on the intercept: E|E| = sum of P(Y_i > 0)
    for _ in range(50):
        c = (low + high) / 2
        if -np.expm1(-np.exp(c) * mean).sum() < C * np.sqrt(mean.size):
            low = c
        else:
            high = c
    return rng.poisson(np.exp(c) * mean), x[..., None].astype(np.float32)


STATA_LIMIT = 120   # seconds allowed for one ppmlhdfe fit
STATA_SCREEN = 160  # the same when three fits share the machine, which makes each up to 25% slower
STATA_PROGRAM = """args D
set processors 1
local fe f0
forvalues d = 1/`=`D' - 1' {
    local fe `fe' f`d'
}
use "warm_up.dta", clear
capture ppmlhdfe Y x0, absorb(`fe') vce(cluster f`=`D' - 1')
use "network.dta", clear
timer clear
timer on 1
capture noisily ppmlhdfe Y x0, absorb(`fe') vce(cluster f`=`D' - 1')
local rc = _rc
timer off 1
quietly timer list 1
local seconds = r(t1)
local b nan
local se nan
if `rc' == 0 & e(converged) == 1 {
    local b = _b[x0]
    local se = _se[x0]
}
file open h using "result.txt", write replace
file write h "`seconds' `b' `se' `rc'"
file close h
"""


def find_stata():
    """Stata executable: the variable STATA, the command path, or the usual place on a Mac."""
    names = [os.environ.get("STATA"), "stata-mp", "stata-se", "stata",
             "/Applications/Stata/StataMP.app/Contents/MacOS/stata-mp"]
    return next((shutil.which(name) for name in names if name and shutil.which(name)), None)


def stata_fit(stata, D, side, C, seed, limit=STATA_LIMIT):
    """One ppmlhdfe fit in its own Stata process, stopped after `limit` seconds."""
    data = {}
    for name, design in (("warm_up", (D, 40, 4 if D > 2 else 1, 0)), ("network", (D, side, C, seed))):
        Y, X = sparse_network(*design)
        keys = np.nonzero(Y)
        df = pd.DataFrame({**{f"i_{d}": keys[d] for d in range(D)}, "Y": Y[keys]})
        data[name] = ppml_data(df, Y.shape, X)
    with tempfile.TemporaryDirectory() as folder:
        for name, frame in data.items():
            frame.to_stata(Path(folder) / f"{name}.dta", write_index=False)
        (Path(folder) / "fit.do").write_text(STATA_PROGRAM)
        process = subprocess.Popen([stata, "-q", "-b", "do", "fit.do", str(D)], cwd=folder,
                                   stdout=subprocess.DEVNULL)
        # The limit is on the timed fit; the allowance covers starting Stata and the warm-up
        try:
            process.wait(limit + 10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            seconds, beta, se, status = STATA_LIMIT, "nan", "nan", "time limit"
        result = Path(folder) / "result.txt"
        if process.returncode in (-9, None):
            pass
        elif not result.exists():
            seconds, beta, se, status = "nan", "nan", "nan", "no result from Stata"
        else:
            seconds, beta, se, rc = result.read_text().split()
            status = "ok" if beta != "nan" else f"error {rc}"
            if status == "ok" and float(se) == 0:  # reported as converged, but not an estimate
                status = "zero standard error"
            if float(seconds) > limit:
                seconds, beta, se, status = STATA_LIMIT, "nan", "nan", "time limit"
    return [D, Y.size, C, seed, len(df), "ppmlhdfe", seconds, beta, se, "", status]


def timed_fit(method, df, n_ds, X):
    """Seconds, estimate, standard error, number of polyads and status of one fit in this process."""
    data = ppml_data(df, n_ds, X) if method == "pyfixest" else None
    beta, se, polyads, status = np.nan, np.nan, "", "ok"
    start = time.perf_counter()
    if method == "pyfixest":
        try:
            est = ppml_fit(data)
            beta, se = est.coef().iloc[0], est.se().iloc[0]
        except Exception as error:  # pyfixest found no solution; the reason is kept
            status = str(error).split(".")[0].replace(",", ";").replace("\n", " ")[:80]
    else:
        est = fit(df, X, "poisson_multiclass")
        beta, se, polyads = est.beta_[0], np.sqrt(est.var_[0, 0]), est.n_polyads_
        if not est.converged_ or not np.isfinite(se):
            status = "no estimate"
    return f"{time.perf_counter() - start:.5f}", beta, se, polyads, status


def scaling_worker(path, quick, seeds):
    """Time the three programs on every sparse network, and add one line per fit to a CSV file.

    Every recorded time is that of a fit that runs alone. The programs take turns on each network, and
    each replication covers all networks, so that they meet the same conditions. Many four-way fits of
    ppmlhdfe do not end within the limit. To save time, these designs are first tried three at a time
    with a higher limit. Those that exceed it are recorded as "time limit"; the others are timed alone.

    Lines already in the file are kept, so an interrupted run continues where it stopped.
    """
    import csv
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    warnings.filterwarnings("ignore")
    header = "D n C seed links method seconds beta se polyads status".split()
    done = set()
    if path.exists():
        lines = pd.read_csv(path)
        done = set(zip(lines.D, lines.n, lines.C, lines.seed, lines.method))
    else:
        path.write_text(",".join(header) + "\n")
    stata = find_stata()
    if stata is None:
        print("Stata not found: ppmlhdfe is not run")

    def network(D, side, C, seed):
        Y, X = sparse_network(D, side, C, seed)
        keys = np.nonzero(Y)
        return pd.DataFrame({**{f"i_{d}": keys[d] for d in range(D)}, "Y": Y[keys]}), Y.shape, X

    for D in (2, 3, 4):  # compile, and load pyfixest
        small = network(D, 40, 4 if D > 2 else 1, 0)
        for method in ("polyads", "pyfixest"):
            timed_fit(method, *small)
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)

        def record(line):
            writer.writerow(line)
            file.flush()

        for seed in range(1, seeds + 1):
            missing = lambda design, method: (
                design[0], int(design[1]**2 * {2: 1, 3: 5, 4: 15}[design[0]]), design[2], seed, method) not in done
            slow = [design for design in sparse_designs(quick)
                    if stata and design[0] == 4 and design[2] >= 4 and missing(design, "ppmlhdfe")]
            with ThreadPoolExecutor(3) as pool:
                for design, line in zip(slow, pool.map(lambda design: stata_fit(
                        stata, *design, seed, limit=STATA_SCREEN), slow)):
                    if line[-1] == "time limit":
                        record(line)
                        done.add((line[0], line[1], line[2], seed, "ppmlhdfe"))
            for design in sparse_designs(quick):
                methods = [method for method in ("polyads", "pyfixest") if missing(design, method)]
                if methods:
                    df, n_ds, X = network(*design, seed)
                    for method in methods:
                        record([design[0], int(np.prod(n_ds)), design[2], seed, len(df), method,
                                *timed_fit(method, df, n_ds, X)])
                    del df, X
                if stata and missing(design, "ppmlhdfe"):
                    record(stata_fit(stata, *design, seed))
            print(f"replication {seed} of {seeds}: {time.strftime('%d %b %H:%M')}", flush=True)


def scaling(out, quick):
    threads = ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    # A separate process, because the number of threads is fixed at start
    subprocess.run([sys.executable, __file__, "--scaling-worker", str(out / "scaling_runs.csv"),
                    "--seeds", "2" if quick else "100"] + ["--quick"] * quick,
                   env={**os.environ, **{name: "1" for name in threads}}, check=True)
    scaling_tables(out)


def scaling_tables(out):
    """Table of estimates and figure of times, from the replications that are complete."""
    runs = pd.read_csv(out / "scaling_runs.csv")
    fits = runs.groupby("seed").size()
    runs = runs[runs.seed.isin(fits.index[fits == fits.max()])]
    print(f"Section 6.2 uses {runs.seed.nunique()} replications")
    names = ("polyads", "ppmlhdfe", "pyfixest")
    cells = runs.groupby(["D", "n", "C", "method"])
    seconds = cells.seconds.median()
    solved = cells.status.apply(lambda status: (status == "ok").mean())
    sizes = {D: sorted(runs[runs.D == D].n.unique()) for D in (2, 3, 4)}
    constants = {D: sorted(runs[runs.D == D].C.unique()) for D in sizes}

    rows = []
    for D in sizes:
        for C in constants[D]:
            key = (D, sizes[D][-1], C)
            texts, errors, counts = [], [], []
            for name in names:
                data = cells.get_group((*key, name))
                good = data[data.status == "ok"].beta
                texts.append(f"{good.mean():.2f} ({good.std(ddof=1):.2f})" if len(good) > 1 else "--")
                errors.append(np.sqrt(((good - SPARSE[D][0])**2).mean()) if len(good) == len(data) else np.nan)
                counts.append(str(len(good)))
            # Bold the smallest error and those within 5% of it, among the programs without failed fits
            best = min((error for error in errors if not np.isnan(error)), default=np.nan)
            texts = [r"\textbf{" + text + "}" if error <= 1.05 * best else text
                     for text, error in zip(texts, errors)]
            data = cells.get_group((*key, "polyads"))
            rows.append([str(D), f"{C:g}", f"{data.links.median():,.0f}", f"{data.polyads.astype(float).median():,.0f}"]
                        + [cell for pair in zip(texts, counts) for cell in pair])
    (out / "scaling_estimates.tex").write_text(table(rows))
    scaling_figure(out, names, sizes, constants, seconds, solved)


def scaling_figure(out, names, sizes, constants, seconds, solved):
    """Median seconds against C: one column per number of dimensions, one row per number of cells."""
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    styles = {"polyads": ("#257de0", "o"), "ppmlhdfe": ("#f47230", "s"), "pyfixest": ("#00b894", "^")}
    settings = {"font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
                "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8.5,
                "text.color": ink, "pdf.fonttype": 42}
    with plt.rc_context(settings):
        n_rows = max(map(len, sizes.values()))
        figure, axes = plt.subplots(n_rows, len(sizes), figsize=(6.3, 1.12 * n_rows + 0.65), sharey=True,
                                    sharex="col", gridspec_kw=dict(hspace=0.14, wspace=0.07), squeeze=False)
        for column, D in zip(axes.T, sizes):
            for ax, n in zip(column, sizes[D]):
                for name in reversed(names):  # polyads on top
                    color, marker = styles[name]
                    y = [seconds[D, n, C, name] for C in constants[D]]
                    ax.plot(constants[D], y, color=color, linewidth=1.5, solid_capstyle="round", zorder=3)
                    for C, value in zip(constants[D], y):
                        complete = solved[D, n, C, name] == 1
                        ax.plot(C, value, marker=marker, markersize=4.6, zorder=4, markeredgewidth=1.1,
                                markeredgecolor=color, markerfacecolor=color if complete else "white")
                ax.axhline(STATA_LIMIT, color="#9a9a9a", linewidth=0.8, dashes=(5, 3), zorder=1)
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.set_ylim(0.006, 400)
                ax.margins(x=0.09)
                ax.xaxis.set_major_locator(FixedLocator(constants[D]))
                ax.set_xticks(constants[D], [f"{C:g}" for C in constants[D]])
                ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_minor_locator(NullLocator())
                for height in (0.01, 0.1, 1, 10):
                    ax.axhline(height, color=grid, linewidth=0.6, zorder=0)
                ax.tick_params(length=0, labelsize=7.5, labelcolor=muted, pad=3)
                for side in ax.spines.values():
                    side.set_visible(False)
                ax.spines["bottom"].set(visible=True, color="#b0b0b0", linewidth=0.7)
            column[0].set_title(["Two", "Three", "Four"][D - 2] + " dimensions", fontsize=9.5, color=ink, pad=6)
        for ax, n in zip(axes[:, -1], sizes[2]):
            ax.annotate(f"{n / 1e6:.1f} million cells", (1.03, 0.5), xycoords="axes fraction", rotation=270,
                        va="center", ha="left", fontsize=8.5, color=ink)
        axes[0, 0].annotate("120-second limit", (0.02, STATA_LIMIT), xycoords=("axes fraction", "data"),
                            xytext=(0, 2), textcoords="offset points", fontsize=6.5, color=muted)
        figure.subplots_adjust(left=0.085, right=0.955, bottom=0.1, top=0.862)
        figure.text(0.012, 0.49, "Median seconds per fit", rotation=90, va="center", fontsize=8.5)
        figure.text(0.52, 0.008, r"Density $C=|\mathcal{E}|/\sqrt{n}$", ha="center", fontsize=8.5)
        handles = [Line2D([], [], color=color, marker=marker, markersize=4.6, linewidth=1.5, label=name)
                   for name, (color, marker) in styles.items()]
        handles.append(Line2D([], [], linestyle="", marker="o", markersize=4.6, markerfacecolor="white",
                              markeredgewidth=1.1, markeredgecolor=muted, label="some fits gave no estimate"))
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.0), ncol=4, fontsize=8.5,
                      frameon=False, handlelength=1.8, columnspacing=2)
        figure.savefig(out / "scaling.pdf")
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", default=[], help=f"any of {PARTS}; default all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--scaling-worker", help=argparse.SUPPRESS)
    parser.add_argument("--seeds", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scaling_worker:  # started by scaling(), with a fixed number of threads
        scaling_worker(Path(args.scaling_worker), args.quick, args.seeds)
        sys.exit()

    out = Path(__file__).parent / ("results_quick" if args.quick else "results")
    out.mkdir(exist_ok=True)
    for part in args.parts or PARTS:
        start = time.time()
        if part in ("mc_poisson", "mc_logit", "mc_effects"):
            globals()[part](out, args.quick, args.processes)
        else:
            globals()[part](out, args.quick)
        print(f"{part}: {time.time() - start:.0f} s", flush=True)

    versions = (f"Python {platform.python_version()}, NumPy {np.__version__}, "
                f"pandas {pd.__version__}, SciPy {scipy.__version__}, Numba {numba.__version__}, "
                f"{platform.platform()}")
    (out / "session.txt").write_text(versions + "\n")
    print(versions)
