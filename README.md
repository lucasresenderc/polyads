# Polyads: Statistical Inference in Large Multi-way Networks

A Python package for estimating multi-way gravity models with high-dimensional fixed effects. The polyad estimator addresses the incidental parameter problem by conditioning on sufficient statistics for fixed effects. The same computational core also supports an extensive-margin estimator for binary edges and GMM estimators for multiplicative-error models with non-integer outcomes.

## Overview

Traditional PPML estimators may suffer from the incidental parameter problem when the number of fixed effects grows with sample size. This package implements estimators that difference out fixed effects through polyad-level contrasts, selected with a single `loss` argument.

**Key features:**
- Conditional likelihood (PPML-style) for count data
- Extensive-margin conditional logit for binary outcomes (`loss="bernoulli"`)
- Binomial conditional logit with known trials (`loss="binomial"`)
- GMM for multiplicative-error models with any non-negative outcome (`gmm_unleveled`, `gmm_leveled`)
- Arbitrary fixed-effect structures (two-way, three-way, four-way, …)
- Computationally efficient for sparse network data
- Asymptotically valid inference via sandwich variances that account for overlapping polyads

## Installation

```bash
pip install polyads
```

The first fit after the installation takes a few seconds longer, because the code is then compiled.

## Estimator families

All estimators share polyad enumeration, Newton optimization, and variance computation. The `loss` argument selects the objective and the data rules:

| `loss` | Data | Description |
|--------|------|-------------|
| `poisson_multiclass` | non-negative integers | Full conditional logit over the polyad orbit (default) |
| `poisson_binary` | non-negative integers | Binary split of the orbit at its midpoint |
| `poisson_binary_balanced` | non-negative integers | Binary split balancing probability mass |
| `bernoulli` | binary `{0, 1}` | Extensive-margin polyad rules + conditional logit |
| `binomial` | integers in `0..trials` | Conditional logit with known numbers of trials |
| `gmm_unleveled` | non-negative (float OK) | GMM moment, unleveled bracket |
| `gmm_leveled` | non-negative (float OK) | GMM moment, leveled bracket (better with non-negative covariates) |

Supported values are exported as `SUPPORTED_LOSSES` from `polyads`.

## Quick start (Poisson counts)

```python
import numpy as np
from polyads import PolyadEstimator, generate_data

beta_true = np.array([1.0, -0.5], dtype=np.float32)
df, X = generate_data(
    seed=1,
    n_ds=(100, 100, 100),
    c=-5,
    shape=np.inf,
    beta=beta_true,
    groups=[[0, 1], [0, 2], [1, 2]],
)

columns = df.columns.tolist()
estimator = PolyadEstimator(use_tqdm=True)  # loss="poisson_multiclass" by default
estimator.fit(df, columns[:-1], columns[-1], X=X, names=["x1", "x2"])  # names are optional
estimator.summary()
```

## Bernoulli (extensive margin)

For binary outcomes, use `y_mode="bernoulli"` in the data generator and `loss="bernoulli"` in the estimator. Polyad enumeration uses extensive-margin activity rules; the conditional logit objective is unchanged.

```python
df, X = generate_data(
    seed=1,
    n_ds=(40, 40, 40),
    c=-2,
    shape=np.inf,
    beta=beta_true,
    groups=[[0, 1], [0, 2], [1, 2]],
    y_mode="bernoulli",
)

estimator = PolyadEstimator(loss="bernoulli", use_tqdm=True)
estimator.fit(df, columns[:-1], columns[-1], X=X)
estimator.summary()
```

## Binomial (known trials)

When each cell counts successes among `N_i` known trials with a logit link, pass the trials to `fit`. They can be a scalar, an array of shape `(n₁, …, nD)`, or a function of the index, and must also cover cells with a zero outcome.

```python
trials = np.random.default_rng(1).integers(1, 10, size=(40, 40, 40))
df, X = generate_data(
    seed=1, n_ds=(40, 40, 40), c=-5, shape=np.inf, beta=beta_true,
    y_mode="binomial", trials=trials,
)

estimator = PolyadEstimator(loss="binomial")
estimator.fit(df, columns[:-1], columns[-1], X=X, trials=trials)
estimator.summary()
```

With `trials=1` this is the Bernoulli estimator; with many equal trials it approaches the Poisson one.

## GMM (multiplicative-error models)

GMM losses require only conditional-mean assumptions (no Poisson distribution). Outcomes may be non-integer. For a two-way gravity panel, use `generate_jochmans_panel`:

```python
from polyads import PolyadEstimator, generate_jochmans_panel

df, X = generate_jochmans_panel(
    seed=1, design=1, n=50, m=50, prob_non_zero=0.05,
)
columns = df.columns.tolist()

estimator = PolyadEstimator(loss="gmm_unleveled", use_tqdm=True)
estimator.fit(df, columns[:-1], columns[-1], X=X)
estimator.summary()
```

Use `gmm_unleveled` for the raw moment bracket and `gmm_leveled` when covariates are non-negative.

## The method

### Multi-way gravity model

Count data are modeled as

```
log λ_{i₁,…,iD} = β′X_{i₁,…,iD} + Σ_g θ^g_{g(i)}
```

GMM targets the multiplicative model `Y_i = exp(β′X_i) × (fixed effects) × ε_i` with `E[ε_i | X] = 1`, without specifying a Poisson distribution.

### The incidental parameter problem

When the number of fixed effects grows with sample size:
- **Two-way models (D = 2):** PPML is consistent
- **Three-way models (D ≥ 3):** PPML can yield biased estimates and unreliable confidence intervals

Polyad conditional likelihood and GMM estimators difference out fixed effects and avoid this problem by construction.

### The polyad solution

The method builds contrasts over structured subsets of edges (polyads). For count data it conditions on polyad-level orbits and maximizes a conditional logit that depends only on β. For GMM it uses product-moment conditions that cancel fixed effects algebraically. Both approaches enumerate active polyads over pairs of realized edges, giving `O(|E|²)` cost when the network is sparse.

## Basic usage

### Model setup

```python
from polyads import PolyadEstimator

estimator = PolyadEstimator(
    loss="poisson_multiclass",    # see table above
    max_iter=100,
    tol=1e-4,
    max_n_polyads=int(1e8),
    use_tqdm=False,
)
```

You can override `loss` per fit: `estimator.fit(..., loss="gmm_leveled")`.

The search starts from a vector of zeros, one per covariate. Use the argument `beta_init` of `fit` to start elsewhere. With `eval_X`, the number of covariates is found by calling it once with every index equal to zero.

### Two-way example (trade)

```python
# Bilateral trade: log λ_ij = β′X_ij + u_i + v_j
estimator = PolyadEstimator(loss="poisson_multiclass")
estimator.fit(
    df=df,
    indices=["exporter", "importer"],    # columns with the codes 0, 1, 2, ...
    values="flow",
    X=features,
)
```

### Three-way example (panel)

```python
# Trade panel: log λ_ijt = β′X_ijt + u_ij + v_it + w_jt
estimator.fit(
    df=df,
    indices=["exporter", "importer", "year"],
    values="flow",
    X=features,
)
```

## Choosing the fixed effects

By default the estimator removes the largest set of fixed effects, one for every combination of D − 1 indices. If your model has fewer, list them in `fixed_effects`. The estimator then uses more of the data, and it can estimate covariates that do not vary with every index:

```python
# log λ_ijt = β′X_ij + a_it + b_j, where X does not vary with t
estimator.fit(
    df=df, indices=["i", "j", "t"], values="y",
    X=X,                              # shape (n_i, n_j, n_t, p), or (n_i, n_j, 1, p)
    fixed_effects=[("i", "t"), "j"],
)
print(estimator.comparisons_)         # ['(i,t) | j']
```

**Do not leave out a fixed effect that belongs in the model.** It is then not removed, and the estimates can be biased without any warning. Effects of a single index are always removed.

**Comparisons.** `(i,t) | j` means that the pair (i, t) moves together and j moves separately: cells (i, j, t) and (i′, j′, t′) are compared with (i′, j, t′) and (i, j′, t). `i | j, same t` holds t fixed. The estimator finds the comparisons that remove your fixed effects. If there are several, it uses them all, counts each polyad once, and prints a message. To choose yourself:

```python
comparisons=[("i", "t"), "j"]                         # one
comparisons=[[("i", "t"), "j"], ["i", ("j", "t")]]    # several
```

**`X_indices`** says with which indices each covariate varies, so that useless comparisons are skipped. With an array `X` it is not needed. With `eval_X` it must be declared:

```python
estimator.fit(
    df=df, indices=["i", "j", "t"], values="y",
    eval_X=compute_features,                      # still receives the full key (i, j, t)
    fixed_effects=["i", "j", "t"],
    X_indices=[("i", "j"), ("i", "j", "t")],      # one entry per covariate
)
```

You get an error if a covariate is absorbed by a fixed effect, if `X_indices` disagrees with `X`, or if a comparison does not remove the fixed effects.

## Advanced features

### Custom feature function

Compute features on-the-fly to save memory:

```python
def compute_features(indices):
    i, j, t = indices
    return np.array([
        np.log(distance[i, j]),
        fta_indicator[i, j, t],
        border[i, j],
    ])

estimator.fit(
    df=df,
    indices=["i", "j", "t"],
    values="y",
    eval_X=compute_features,
)
```

The function is called once for each distinct cell of the active polyads. To make it faster, let it receive many cells at a time with `eval_X_batched=True`. It then gets an integer array with one cell per row, and returns an array with one row of covariates per cell:

```python
def compute_features(cells):
    i, j, t = cells.T
    return np.column_stack([
        np.log(distance[i, j]),
        fta_indicator[i, j, t],
        border[i, j],
    ])

estimator.fit(
    df=df,
    indices=["i", "j", "t"],
    values="y",
    eval_X=compute_features,
    eval_X_batched=True,
)
```

In both cases the function must always return the same values for the same cell. With `eval_X_batched=True` it may be called more than once.

### Results and inference

```python
beta_hat = estimator.beta_
se = np.sqrt(np.diag(estimator.var_))
estimator.summary(alpha=0.05)

print(f"Converged: {estimator.converged_}")
print(f"Iterations: {estimator.iterations_}")
print(f"Active polyads: {estimator.n_polyads_}")
print(f"Fixed effects: {estimator.fixed_effects_}")
print(f"Comparisons: {estimator.comparisons_}")
```

The summary also reports the loss, the fixed effects, and the comparisons used.

## Data format

Supply a long-format `pandas.DataFrame` with index columns and one value column. Rows with zero outcomes may be omitted (they are dropped internally), and a cell may not have two rows.

The index columns must contain the codes 0, 1, 2, …, which are positions in `X`. To create them from names or years, and to add up repeated cells:

```python
df["i"], exporters = pd.factorize(df["exporter"])   # drop rows with missing names first: they get the code -1
df = df.groupby(["i", "j"], as_index=False)["flow"].sum()
```

Validation depends on `loss`:

| Loss family | Value column |
|-------------|--------------|
| `poisson_*` | non-negative integers |
| `bernoulli` | integers in `{0, 1}` (before zero-drop) |
| `binomial` | integers no larger than `trials` |
| `gmm_*` | finite non-negative values (float allowed) |

Feature array shape: `(n₁, …, nD, p)`, where an axis may have length 1 if no covariate varies with that index, or pass a function `eval_X` instead of materializing the full tensor.

## Diagnostics

`fit` gives a Python warning if the search did not converge, if the coefficients cannot be told apart (singular Hessian), if there are no active polyads, if `max_n_polyads` was reached, or if an estimated variance is negative. The first three mean that the estimates should not be used.

```python
if not estimator.converged_:
    estimator.summary()  # for a singular Hessian, shows its eigenvalues and eigenvectors

print(f"Positive edges: {estimator.n_edges_}")
print(f"Active polyads: {estimator.n_polyads_}")
```

**No polyads found:** data too sparse or no variation within polyads.

**Negative variance:** the standard error is then `NaN`. It is rare, and can happen with the moment estimators when few links form most polyads.

**Singular Hessian:** collinear features. A covariate that is absorbed by the fixed effects because it does not vary with enough indices gives an error instead.

## Best practices

1. **Pick the right `loss`** for your outcome type (counts, binary, or general non-negative).
2. **Check sparsity:** this package is useful when \|E\| ≪ n.
3. **Use `eval_X_batched=True`** if `X` does not fit in memory and `eval_X` can use array operations.
4. **Read the warnings,** and check `converged_` and `n_polyads_`.

## Examples

| Script | Content |
|--------|---------|
| `tests/basic_usage.py` | Three-way Poisson DGP |
| `tests/extensive_margin_example.py` | Bernoulli network |
| `tests/binomial_checks.py` | Binomial loss against brute force, Bernoulli and Poisson |
| `tests/fixed_effects_checks.py` | Choice of fixed effects and comparisons against direct computation |
| `tests/input_checks.py` | Unsuitable data, units of the data, forms of input |
| `tests/gmm_example.py` | Jochmans panel, GMM unleveled and leveled |
| `tests/polyad_dgp_monte_carlo.py` | Monte Carlo comparison of all loss families |
| `tests/jochmans_table1_replication.py` | GMM replication over Jochmans designs |

## Limitations

- Assumes conditional independence given fixed effects and covariates
- Conditional logit losses require integer count or binary data as appropriate
- GMM is not convex and sensitive to the initial parameter
- Slower than PPML for very dense networks
- Requires sufficient within-group variation for identification

## Citation

```bibtex
@misc{resende2025polyads,
      title={Statistical Inference in Large Multi-way Networks},
      author={Lucas Resende and Guillaume Lecu{\'e} and Lionel Wilner and Philippe Chon{\'e}},
      year={2025},
      eprint={2512.02203},
      archivePrefix={arXiv},
      primaryClass={econ.EM},
      url={https://arxiv.org/abs/2512.02203},
}
```
