# Changelog

## 0.1.0 (2026-12-27)

**New**
- `loss="binomial"`, for successes out of a known number of `trials`.
- `fixed_effects`, `X_indices`, and `comparisons`, for models with fewer fixed effects and covariates that do not vary with every index. The ones used are in `fixed_effects_` and `comparisons_`.
- `eval_X_batched`, to let `eval_X` receive many cells at a time.
- `names`, the names of the covariates in the summary.
- `beta_init` is optional. The search starts from zeros by default.
- `polyads.__version__`.

**Changed**
- The variance is computed exactly, at a cost that grows with the number of polyads instead of the number of pairs of polyads.
- `fit` gives a warning if the search does not converge, the coefficients cannot be told apart, no polyad is active, `max_n_polyads` is reached, or an estimated variance is negative.
- `fit` gives an error for cells with more than one row, index columns that are not the codes 0, 1, 2, ..., codes outside `X` or `trials`, data without links, and values of `eval_X` that are NaN or infinite.
- The units of the covariates no longer matter for the search, nor do those of the outcome in the moment estimators.
- The moment estimators stop only when the step is small. Before, they could also stop, and report convergence, because the moment itself was small.
- Coefficients are in double precision.
- The covariates of each cell are read once, from `X` or `eval_X`, instead of once for every polyad that contains the cell. The variance uses the same list of cells, which saves time and memory. The function `eval_X` must therefore always return the same values for the same cell.
- The compiled code is kept between sessions.
- Importing the package no longer hides Python warnings.

**Removed**
- `n_pairs_`, the number of pairs of polyads.
