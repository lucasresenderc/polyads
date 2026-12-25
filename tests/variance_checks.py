"""
Exact variance: the package (sums over groups of polyads) against the original
implementation (loop over all pairs of polyads sharing a link), kept here verbatim.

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
from polyads.polyad_generation import _compute_polyad_permutation_groups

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
    variance_threshold: float,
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
    variance_threshold : float
        Threshold for variance approximation.

    Returns
    -------
    np.ndarray
        Covariance matrix (shape: [p, p]).
    """
    covariance_matrix = np.zeros((p, p))
    start = 0
    for i, end in enumerate(permutation_group_ends):
        sum_probs = 0
        approximate = True
        if variance_threshold == 0:
            approximate = False
        if variance_threshold > 0 and variance_threshold < 1:
            for d in range(D):
                probs = np.sort(polyad_permutations[start:end, D+d])
                # get the sum of squared counts of each unique value without numpy functions
                sum_probs = 0
                current_val = probs[0]
                count = 1
                for val in probs[1:]:
                    if val == current_val:
                        count += 1
                    else:
                        sum_probs += count**2
                        current_val = val
                        count = 1
                sum_probs += count**2
                if sum_probs / (end - start)**2 > variance_threshold * D:
                    approximate = False
                    break
        
        if approximate:
            grad_term = np.zeros(p)
            for i_p in range(start, end):
                grad_term += X_xis[polyad_permutations[i_p, 2*D]] * expectations[polyad_permutations[i_p, 2*D]]
            covariance_matrix = i/(i+1) * covariance_matrix + 1/(i+1) * grad_term[None, :] * grad_term[:, None]
        else:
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


def random_polyads(rng, D, n_values, n):
    """Distinct polyads in the package's format: xis[k, d] = (index, alternate)."""
    xis = np.sort(np.array([[rng.choice(v, 2, replace=False) for v in n_values] for _ in range(n)]), axis=2)
    return np.unique(xis.reshape(n, -1), axis=0).reshape(-1, D, 2).astype(np.int32)


SINGLE = {}  # largest error of each implementation when X is in single precision


def relative_gap(a, b):
    scale = np.abs(b).max()
    return 0.0 if scale == 0 and np.abs(a).max() == 0 else np.abs(a - b).max() / scale


def compare(xis, u, X, threshold):
    D, p, n = xis.shape[1], X.shape[1], len(xis)
    perms, ends, _ = _compute_polyad_permutation_groups(D, xis)
    # The package stores X in single precision, and the reference also multiplies it in single
    # precision, which limits it to about 7 digits. In double precision both must agree fully.
    args = (D, p, n, perms, ends, u)
    exact = pairwise_reference(*args, X.astype(np.float64), float(threshold))
    for name, kernel in (("reference", pairwise_reference), ("package", package_version)):
        gap = relative_gap(kernel(*args, X, float(threshold)), exact)
        SINGLE[name] = max(SINGLE.get(name, 0), gap)
    return relative_gap(package_version(*args, X.astype(np.float64), float(threshold)), exact)


def check_kernel():
    """Random polyads: dimensions, covariates, sizes, overlap and thresholds."""
    rng, worst, count = np.random.default_rng(0), {}, 0
    for D, p, side, n in itertools.product((2, 3, 4, 5), (1, 2, 5), (2, 3, 6, 40), (1, 2, 30, 400)):
        xis = random_polyads(rng, D, [side] * D, n)
        for threshold in (0, 0.02, 0.1, 0.2, 0.4, 1):
            u, X = rng.normal(size=len(xis)), rng.normal(size=(len(xis), p)).astype(np.float32)
            worst[D] = max(worst.get(D, 0), compare(xis, u, X, threshold))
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
        "maximal overlap": (nested, rng.normal(size=len(nested)), rng.normal(size=(len(nested), 3)).astype(np.float32)),
        "very uneven dimensions, D=4": (uneven, rng.normal(size=len(uneven)), rng.normal(size=(len(uneven), 2)).astype(np.float32)),
    }
    gaps = []
    for name, (xis, u, x) in cases.items():
        gaps.append(max(compare(xis, u, x, t) for t in (0, 0.1, 0.25)))
        print(f"{name}: largest relative gap {gaps[-1]:.1e}")
    return 3 * len(cases), max(gaps)


def reference_in_double(D, p, n, perms, ends, u, X, variance_threshold):
    return pairwise_reference(D, p, n, perms, ends, u, X.astype(np.float64), variance_threshold)


def fit_both(df, X, loss, trials, threshold):
    D, results = df.shape[1] - 1, []
    for kernel in (package_version, reference_in_double):
        fitter._compute_polyad_pairwise_covariance = kernel
        est = PolyadEstimator(loss=loss, variance_threshold=threshold)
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
        gaps = []
        for threshold in (0.0, 0.1, 1.0):
            new, old = fit_both(df, X, loss, trials, threshold)
            assert np.array_equal(new.beta_, old.beta_) and new.n_pairs_ == old.n_pairs_
            assert np.isfinite(old.var_).all(), (D, loss)
            gaps.append(relative_gap(new.var_, old.var_))
            count += 1
        worst = max(worst, max(gaps))
        print(f"fit, D={D}, {loss}: {new.n_polyads_} polyads, largest relative gap {max(gaps):.1e}")
    return count, worst


def timing():
    """Exact variance only: same polyads, both implementations, best of three runs."""
    rng = np.random.default_rng(4)
    print("D   polyads         pairs   per link   pairwise (s)   groups (s)   ratio   relative gap")
    for D, sides in ((2, (300, 40, 12)), (3, (60, 14, 8)), (4, (14, 7, 5))):
        for side, n in itertools.product(sides, (1000, 10000)):
            xis = random_polyads(rng, D, [side] * D, n)
            u, X = rng.normal(size=len(xis)), rng.normal(size=(len(xis), 2)).astype(np.float32)
            perms, ends, n_pairs = _compute_polyad_permutation_groups(D, xis)
            args = (D, 2, len(xis), perms, ends, u, X, 0.0)
            seconds, values = [], []
            for kernel in (pairwise_reference, package_version):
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
            lambda *args, variance_threshold: calls.append(args) or np.eye(2))
        est = paper.fit(paper.long_format(Y), X, loss, trials=trials)
        fitter._compute_polyad_pairwise_covariance = package_version
        seconds, values = [], []
        for kernel in (reference_in_double, package_version):
            if S == 8:
                kernel(*calls[0], 0.0)  # compile first
            start = time.perf_counter()
            values.append(kernel(*calls[0], 0.0))
            seconds.append(time.perf_counter() - start)
        print(f"{S} stations, {loss}: {est.n_polyads_:,} polyads, {est.n_pairs_:,} pairs, "
              f"pairwise {seconds[0]:.2f} s, package {seconds[1]:.2f} s, "
              f"relative gap {relative_gap(values[1], values[0]):.1e}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--bikes", action="store_true")
    if parser.parse_args().bikes:
        bikes()
    elif parser.parse_args().timing:
        compare(random_polyads(np.random.default_rng(0), 3, [5] * 3, 20), np.ones(20), np.ones((20, 2), np.float32), 0)
        timing()
    else:
        results = [check_kernel(), check_hard_cases(), check_fits()]
        total, worst = sum(r[0] for r in results), max(r[1] for r in results)
        print(f"{total} comparisons, largest relative gap {worst:.1e}")
        print("largest error with X in single precision: "
              + ", ".join(f"{name} {gap:.1e}" for name, gap in SINGLE.items()))
        assert worst < 1e-9
