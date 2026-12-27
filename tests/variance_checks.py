"""
Exact variance: the package (sums over groups of polyads) against the original
implementation (loop over all pairs of polyads sharing a link), kept here.

    python tests/variance_checks.py            # correctness, all settings
    python tests/variance_checks.py --timing   # speed on simulated polyads
    python tests/variance_checks.py --bikes    # both on the bike trips of the paper (ten minutes)
"""
import argparse
import importlib.util
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
from numba import jit

import polyads.fitter as fitter
from polyads import PolyadEstimator, generate_data
from polyads.polyad_eval import _compute_polyad_pairwise_covariance as package_version
from polyads.polyad_utils import _generate_polyad_sign_patterns
from polyads.pooling import PolyadSet, _number_cells

warnings.filterwarnings("ignore")


@jit(nopython=True)
def pairwise_reference(
    D: int,
    p: int,
    num_polyads: int,
    polyad_permutations: np.ndarray,
    permutation_group_ends: np.ndarray,
    expectations: np.ndarray,
    X_xis: np.ndarray,
) -> np.ndarray:
    """
    Compute covariance matrix for polyad parameter estimates.

    Parameters
    ----------
    D : int
        Polyad dimension.
    p : int
        Features dimension.
    polyad_permutations : np.ndarray
        Array of all polyad permutations (shape: [n_permutations, 2*D + 1]).
    permutation_group_ends : np.ndarray
        Indices marking the end of each permutation group.
    expectations : np.ndarray
        Expected values for each polyad.
    X_xis : np.ndarray
        Feature matrix for all polyads (shape: [n_polyads, p]).

    Returns
    -------
    np.ndarray
        Covariance matrix (shape: [p, p]).
    """
    covariance_matrix = np.zeros((p, p))
    start = 0
    for i, end in enumerate(permutation_group_ends):
        cov_term = np.zeros((p,p))
        for i_p in range(start, end):
            # add it with itself
            cov_term += (X_xis[polyad_permutations[i_p, 2*D]][None, :] * X_xis[polyad_permutations[i_p, 2*D]][:, None]) * (expectations[polyad_permutations[i_p, 2*D]] * expectations[polyad_permutations[i_p, 2*D]]) / 2**D
            for i_pp in range(i_p + 1, end):
                # count twice the distance because we are only looping over half the matrix
                w = expectations[polyad_permutations[i_p, 2*D]] * expectations[polyad_permutations[i_pp, 2*D]] / 2 ** np.sum(polyad_permutations[i_p, D:2*D] == polyad_permutations[i_pp, D:2*D])
                cov_term += w * (X_xis[polyad_permutations[i_p, 2*D]][None, :] * X_xis[polyad_permutations[i_pp, 2*D]][:, None])
                cov_term += w * (X_xis[polyad_permutations[i_pp, 2*D]][None, :] * X_xis[polyad_permutations[i_p, 2*D]][:, None])
        covariance_matrix = i/(i+1) * covariance_matrix + 1/(i+1) * cov_term

        start = end
    
    return (len(permutation_group_ends)/num_polyads**2) * covariance_matrix


@jit(nopython=True)
def permutations(
    D: int,
    xis: np.ndarray
) -> np.ndarray:
    """
    Obtain all permutations (links) for polyads of dimension D.
    """
    grid, _ = _generate_polyad_sign_patterns(D)
    num_polyads = xis.shape[0]
    polyad_permutations = np.empty( (2**D*num_polyads, 2*D + 1), dtype=np.int32 )
    i_perm = 0
    for i, polyad_index in enumerate(xis):
        for j in range(2**D):
            polyad_permutations[i_perm, 2*D] = i
            for d in range(D):
                polyad_permutations[i_perm, d] = polyad_index[d][1] + grid[j][d] * (polyad_index[d][0] - polyad_index[d][1])
                polyad_permutations[i_perm, D+d] = polyad_index[d][0] + grid[j][d] * (polyad_index[d][1] - polyad_index[d][0])
            i_perm += 1
    return polyad_permutations


def permutation_groups(D: int, xis: np.ndarray) -> tuple:
    """
    Sort polyad permutations into link groups.
    """
    xi_permutations = permutations(D, xis)
    xi_permutations = xi_permutations[np.lexsort([xi_permutations[:, i] for i in range(D)])]
    permutation_group_ends = np.append(
        1 + np.where(
            np.sum(np.abs(xi_permutations[1:, :D] - xi_permutations[:-1, :D]), axis=1) > 0
        )[0],
        xi_permutations.shape[0],
    )
    return xi_permutations, permutation_group_ends


def shared_cells(D, xis):
    """The cells of the polyads, numbered by the package."""
    polyads = PolyadSet(D, xis, xis, np.arange(D), None, np.empty(len(xis)), None)
    _number_cells([polyads])
    return polyads.cells, polyads.n_cells


def reference(D, p, n, codes, cells, n_cells, u, X):
    """The original implementation, which finds the shared cells by itself, called as the package's."""
    return pairwise_reference(D, p, n, *permutation_groups(D, codes), u, X)


def random_polyads(rng, D, n_values, n):
    """Distinct polyads in the package's format: xis[k, d] = (index, alternate)."""
    xis = np.sort(np.array([[rng.choice(v, 2, replace=False) for v in n_values] for _ in range(n)]), axis=2)
    return np.unique(xis.reshape(n, -1), axis=0).reshape(-1, D, 2).astype(np.int32)


SINGLE = {}  # largest error of each implementation when X is in single precision


def relative_gap(a, b):
    scale = np.abs(b).max()
    return 0.0 if scale == 0 and np.abs(a).max() == 0 else np.abs(a - b).max() / scale


def compare(xis, u, X):
    D, p, n = xis.shape[1], X.shape[1], len(xis)
    # The package stores X in single precision, and the reference also multiplies it in single
    # precision, which limits it to about 7 digits. In double precision both must agree fully.
    args = (D, p, n, xis, *shared_cells(D, xis), u)
    exact = reference(*args, X.astype(np.float64))
    for name, kernel in (("reference", reference), ("package", package_version)):
        gap = relative_gap(kernel(*args, X), exact)
        SINGLE[name] = max(SINGLE.get(name, 0), gap)
    return relative_gap(package_version(*args, X.astype(np.float64)), exact)


def check_kernel():
    """Random polyads: dimensions, covariates, sizes and overlap, six draws of each."""
    rng, worst, count = np.random.default_rng(0), {}, 0
    for D, p, side, n in itertools.product((2, 3, 4, 5), (1, 2, 5), (2, 3, 6, 40), (1, 2, 30, 400)):
        xis = random_polyads(rng, D, [side] * D, n)
        for _ in range(6):
            u, X = rng.normal(size=len(xis)), rng.normal(size=(len(xis), p)).astype(np.float32)
            worst[D] = max(worst.get(D, 0), compare(xis, u, X))
            count += 1
    for D, gap in worst.items():
        print(f"random polyads, D={D}: largest relative gap {gap:.1e}")
    return count, max(worst.values())


def check_hard_cases():
    rng = np.random.default_rng(1)
    base = random_polyads(rng, 3, [6, 6, 6], 500)
    X = rng.normal(size=(len(base), 2)).astype(np.float32)
    ones = np.ones((len(base), 2), dtype=np.float32)
    wide = random_polyads(rng, 3, [5, 5, 5], 300)
    wide_index = np.array([0, 1, 2**31 - 3, 2**31 - 2, 2**31 - 1])[wide].astype(np.int32)
    # Every polyad has the same first pair, second pair, or both: the heaviest overlap
    nested = random_polyads(rng, 3, [2, 2, 60], 1500)
    uneven = random_polyads(rng, 4, [2, 50, 3, 7], 800)
    cases = {
        "all contributions equal": (base, np.ones(len(base)), ones),
        "all contributions zero": (base, np.zeros(len(base)), X),
        "contributions from 1e-8 to 1e8": (base, 10.0 ** rng.uniform(-8, 8, len(base)), X),
        "alternating signs": (base, (-1.0) ** np.arange(len(base)), ones),
        "indices up to 2^31 - 1": (wide_index, rng.normal(size=len(wide)), X[:len(wide)]),
        "indices up to 2^19": (wide_index // 2**12 + wide, rng.normal(size=len(wide)), X[:len(wide)]),
        "maximal overlap": (nested, rng.normal(size=len(nested)), rng.normal(size=(len(nested), 3)).astype(np.float32)),
        "very uneven dimensions, D=4": (uneven, rng.normal(size=len(uneven)), rng.normal(size=(len(uneven), 2)).astype(np.float32)),
    }
    gaps = []
    for name, (xis, u, x) in cases.items():
        gaps.append(compare(xis, u, x))
        print(f"{name}: largest relative gap {gaps[-1]:.1e}")
    return len(cases), max(gaps)


def reference_in_double(*args):
    return reference(*args[:-1], args[-1].astype(np.float64))


def fit_both(df, X, loss, trials):
    D, results = df.shape[1] - 1, []
    for kernel in (package_version, reference_in_double):
        fitter._compute_polyad_pairwise_covariance = kernel
        est = PolyadEstimator(loss=loss)
        columns = df.columns.tolist()
        est.fit(df, columns[:-1], columns[-1], np.zeros(X.shape[-1]), X=X, trials=trials)
        results.append(est)
    fitter._compute_polyad_pairwise_covariance = package_version
    return results


def check_fits():
    """Complete fits with every loss, for D = 2, 3 and 4."""
    beta, count, worst = np.array([1.0, -0.5]), 0, 0
    sizes = {2: ((15, 18), -2.0), 3: ((14, 12, 13), -2.0), 4: ((7, 6, 6, 7), 0.0)}
    losses = {
        "poisson_multiclass": "poisson", "poisson_binary": "poisson", "poisson_binary_balanced": "poisson",
        "bernoulli": "bernoulli", "binomial": "binomial", "gmm_unleveled": "poisson", "gmm_leveled": "poisson",
    }
    for (D, (n_ds, c)), (loss, mode) in itertools.product(sizes.items(), losses.items()):
        if (D, loss) == (4, "bernoulli"):  # needs 8 links and 8 empty cells: few polyads qualify
            n_ds = (10, 10, 10, 10)
        trials = np.random.default_rng(2).integers(0, 6, size=n_ds) if mode == "binomial" else None
        df, X = generate_data(3, n_ds, c, np.inf, beta, y_mode=mode, trials=trials)
        new, old = fit_both(df, X, loss, trials)
        assert np.array_equal(new.beta_, old.beta_)
        assert np.isfinite(old.var_).all(), (D, loss)
        gap = relative_gap(new.var_, old.var_)
        count += 1
        worst = max(worst, gap)
        print(f"fit, D={D}, {loss}: {new.n_polyads_} polyads, relative gap {gap:.1e}")
    return count, worst


def timing():
    """Same polyads, both implementations, best of three runs."""
    rng = np.random.default_rng(4)
    print("D   polyads         pairs   per link   pairwise (s)   groups (s)   ratio   relative gap")
    for D, sides in ((2, (300, 40, 12)), (3, (60, 14, 8)), (4, (14, 7, 5))):
        for side, n in itertools.product(sides, (1000, 10000)):
            xis = random_polyads(rng, D, [side] * D, n)
            u, X = rng.normal(size=len(xis)), rng.normal(size=(len(xis), 2)).astype(np.float32)
            perms, ends = permutation_groups(D, xis)
            sizes = np.diff(ends, prepend=0)
            n_pairs = (sizes * (sizes + 1) // 2).sum()
            args = (D, 2, len(xis), xis, *shared_cells(D, xis), u, X)
            seconds, values = [], []
            for kernel in (reference, package_version):
                runs = []
                for _ in range(3):
                    start = time.perf_counter()
                    value = kernel(*args)
                    runs.append(time.perf_counter() - start)
                    if runs[-1] > 5:
                        break
                seconds.append(min(runs))
                values.append(value)
            print(f"{D} {len(xis):9,d} {n_pairs:13,d} {len(perms) / len(ends):10.1f} {seconds[0]:14.4f} "
                  f"{seconds[1]:12.4f} {seconds[0] / seconds[1]:7.1f} {relative_gap(values[1], values[0]):14.1e}")


def bikes():
    """Same comparison on the data of the case study, for all links among the first S stations."""
    path = Path(__file__).parent.parent / "paper" / "jss_polyads.py"
    spec = importlib.util.spec_from_file_location("jss_polyads", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    trips, short, distance = paper.bike_trips()
    for S, loss in ((8, "poisson_multiclass"), (12, "poisson_multiclass"), (12, "gmm_unleveled"),
                    (20, "poisson_multiclass"),
                    (len(distance), "binomial")):
        X = np.zeros((S, S, 8, 2))
        X[:, :, 4:, 0] = distance[:S, :S, None]
        X[:, :, 4:, 1] = np.eye(S)[:, :, None]
        Y, trials = trips[:S, :S, 4:], None
        if loss == "binomial":
            Y, trials = short[:S, :S, 4:], Y
        calls = []
        fitter._compute_polyad_pairwise_covariance = (
            lambda *args: calls.append(args) or np.eye(2))
        est = paper.fit(paper.long_format(Y), X, loss, trials=trials)
        fitter._compute_polyad_pairwise_covariance = package_version
        seconds, values = [], []
        for kernel in (reference_in_double, package_version):
            if S == 8:
                kernel(*calls[0])  # compile first
            start = time.perf_counter()
            values.append(kernel(*calls[0]))
            seconds.append(time.perf_counter() - start)
        print(f"{S} stations, {loss}: {est.n_polyads_:,} polyads, "
              f"pairwise {seconds[0]:.2f} s, package {seconds[1]:.2f} s, "
              f"relative gap {relative_gap(values[1], values[0]):.1e}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--bikes", action="store_true")
    if parser.parse_args().bikes:
        bikes()
    elif parser.parse_args().timing:
        compare(random_polyads(np.random.default_rng(0), 3, [5] * 3, 20), np.ones(20), np.ones((20, 2), np.float32))
        timing()
    else:
        results = [check_kernel(), check_hard_cases(), check_fits()]
        total, worst = sum(r[0] for r in results), max(r[1] for r in results)
        print(f"{total} comparisons, largest relative gap {worst:.1e}")
        print("largest error with X in single precision: "
              + ", ".join(f"{name} {gap:.1e}" for name, gap in SINGLE.items()))
        assert worst < 1e-9
