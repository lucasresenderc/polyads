import numpy as np
from scipy.stats import norm
import pandas as pd
from .validations import _validate_fit_inputs
from .fitter import _fit_polyad_estimator
from .comparisons import (
    array_X_indices, check_absorbed, check_eval_X, choose_comparisons, comparison_label,
    parse_comparisons, parse_fixed_effects, parse_X_indices,
)

class PolyadEstimator:
    """
    Scikit-learn-like estimator for polyad-based statistical modeling.
    """
    def __init__(
        self,
        max_iter: int = 100,
        tol: float = 1e-4,
        max_step: float = 1.0,
        loss: str = "poisson_multiclass",
        max_n_polyads: int = int(1e8),
        use_tqdm: bool = False,
    ) -> None:
        """
        Initialize a PolyadEstimator instance.

        Parameters
        ----------
        max_iter : int, optional
            Maximum number of optimization iterations (default: 100).
        tol : float, optional
            Convergence tolerance for the optimization (default: 1e-4).
        max_step : float, optional
            Maximum step size for parameter updates (default: 1.0).
        loss : str, optional
            Loss function name. Supported: 'poisson_binary', 'poisson_multiclass',
            'poisson_binary_balanced', 'bernoulli', 'binomial', 'gmm_unleveled', 'gmm_leveled'.
            (default: 'poisson_multiclass')
        max_n_polyads : int, optional
            Maximum number of polyads to generate/use (default: 1e8). For 'binomial' the cap
            applies before polyads blocked by the trial limits are dropped.
        use_tqdm : bool, optional
            Whether to display a progress bar during fitting (default: False).

        Returns
        -------
        None
        """
        self.max_iter = max_iter
        self.tol = tol
        self.max_step = max_step
        self.loss = loss
        self.max_n_polyads = int(max_n_polyads)
        self.use_tqdm = use_tqdm
        self.beta_ = None
        self.n_edges_ = None
        self.n_polyads_ = None
        self.n_pairs_ = None
        self.loss_ = None
        self.score_ = None
        self.hessian_ = None
        self.det_ = None
        self.var_ = None
        self.converged_ = None
        self.iterations_ = None
        self.comparisons_ = None
        self._show_comparisons = False
        self.time_ = None

    def _validate_input(self, df, beta_init, eval_X, X, loss, indices, values, trials):
        return _validate_fit_inputs(df, beta_init, eval_X, X, loss, indices, values, trials)

    @staticmethod
    def default_eval_X(matrix: np.ndarray) -> 'callable':
        """
        Returns an eval_X function for an array with one axis per index and a last axis for the
        covariates. An axis of length 1 means that the covariates do not vary with that index.
        """
        full = np.flatnonzero(np.array(matrix.shape[:-1]) > 1)
        if full.size < matrix.ndim - 1:
            squeezed = matrix.reshape([matrix.shape[d] for d in full] + [matrix.shape[-1]])

            def eval_X(key):
                return squeezed[tuple(np.asarray(key)[full])]
            return eval_X

        def eval_X(key):
            return matrix[tuple(key)]
        return eval_X

    def fit(
        self,
        df: pd.DataFrame,
        indices: list,
        values: str,
        beta_init: np.ndarray,
        eval_X: 'callable | None' = None,
        eval_kwargs: 'dict | None' = None,
        X: 'np.ndarray | None' = None,
        loss: str = None,
        trials: 'int | np.ndarray | callable | None' = None,
        fixed_effects: 'list | None' = None,
        X_indices: 'list | None' = None,
        comparisons: 'list | None' = None,
    ) -> 'PolyadEstimator':
        """
        Fit the polyad model to data.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame with columns representing the observed data (typically columns: t, i, j, v).
        beta_init : np.ndarray or list or float
            Initial guess for the parameter vector (shape: (n_features,) or scalar).
        eval_X : callable or None, optional
            Feature extraction function. If None and X is provided, uses default_eval_X(X).
            Always receives the full key, with one value per index, whatever X_indices says, and
            returns a feature vector.
        eval_kwargs : dict or None, optional
            Additional keyword arguments to pass to eval_X.
        X : np.ndarray or None, optional
            Array of features of shape (n_1, ..., n_D, p), used if eval_X is None. An axis may have
            length 1 if no covariate varies with that index.
        trials : int, np.ndarray or callable, optional
            Known number of trials N_i, required by loss='binomial': a scalar, an array of
            shape (n_1, ..., n_D), or a function of the index key. It must also cover cells
            with a zero outcome; N_i = 0 marks a cell that cannot be realized.
        fixed_effects : list, optional
            The fixed effects of the model, one entry each: a column name or a tuple of column
            names from `indices`. For example, [("i", "t"), "j"] stands for alpha_it + gamma_j.
            By default, one effect for every combination of D - 1 indices, the largest set that can
            be removed. A smaller set uses more of the data and allows covariates that do not vary
            with all indices, but the estimates can be biased if an effect that belongs in the
            model is left out. Effects of a single index are always removed.
        X_indices : list, optional
            The indices with which each covariate varies, one entry per covariate in the same form.
            It only tells the estimator which comparisons are useless, so that they are skipped.
            By default it is read from X; with eval_X, every covariate is assumed to vary with all
            indices. An error is raised if it disagrees with X or, in a few cells, with eval_X.
        comparisons : list, optional
            Which polyads to use: a list of at least two groups of indices, or a list of such
            lists. The indices of a group move together and those not listed are held fixed.
            For example, [("i", "t"), "j"] compares cells (i, j, t) and (i', j', t') with
            (i', j, t') and (i, j', t). By default, all the comparisons that remove the fixed
            effects and are not contained in a better one are pooled, and a message says so if
            there are several. The ones used are in `comparisons_`.

        Returns
        -------
        self : PolyadEstimator
            The fitted estimator instance (self).
        """

        from_array = eval_X is None
        if from_array:
            if X is None:
                raise ValueError("You must provide either eval_X or X (matrix)!")
            if isinstance(X, np.ndarray) and isinstance(indices, list) and X.ndim == len(indices):
                X = X[..., None]  # a single covariate
            eval_X = self.default_eval_X(X) if isinstance(X, np.ndarray) else (lambda key: None)
        if eval_kwargs is None or from_array:
            eval_kwargs = {}

        loss_name = loss if loss is not None else self.loss

        df, beta_init = self._validate_input(df, beta_init, eval_X, X, loss_name, indices, values, trials)

        p = beta_init.size
        if from_array and (X.ndim != len(indices) + 1 or X.shape[-1] != p):
            raise ValueError(f"X has shape {X.shape}, but must have one axis for each of the {len(indices)} "
                             f"indices and a last axis of length {p}, the size of beta_init.")
        effects = parse_fixed_effects(fixed_effects, indices)
        X_positions = None if X_indices is None else parse_X_indices(X_indices, indices, p)
        if from_array:
            X_positions = array_X_indices(X, X_positions, indices)
        elif X_positions is None:
            X_positions = [frozenset(range(len(indices)))] * p
        else:
            check_eval_X(eval_X, eval_kwargs, X_positions, indices, df[indices].values)
        check_absorbed(effects, X_positions, indices)
        chosen_by_user = comparisons is not None
        if chosen_by_user:
            comparisons = parse_comparisons(comparisons, effects, X_positions, indices)
        else:
            comparisons = choose_comparisons(effects, X_positions, indices)
        labels = [comparison_label(groups, indices) for groups in comparisons]
        if len(labels) > 1 and not chosen_by_user:
            print(f"These fixed effects can be removed by {len(labels)} types of comparison: "
                  f"{'; '.join(labels)}.\nAll of them are used, to exploit all the variation in the data. "
                  f"Use the argument `comparisons` to choose.")

        result = _fit_polyad_estimator(
            beta_init,
            df,
            eval_X,
            eval_kwargs=eval_kwargs,
            max_iter=self.max_iter,
            tol=self.tol,
            max_step=self.max_step,
            use_tqdm=self.use_tqdm,
            loss=loss_name,
            max_n_polyads=self.max_n_polyads,
            trials=trials,
            comparisons=comparisons,
            X_positions=X_positions,
        )
        self.comparisons_ = labels
        self._show_comparisons = fixed_effects is not None or chosen_by_user
        self.beta_ = result['beta']
        self.n_edges_ = result['n_edges']
        self.n_polyads_ = result['n_polyads']
        self.n_pairs_ = result['n_pairs']
        self.loss_ = result['loss']
        self.score_ = result['score']
        self.hessian_ = result['hessian']
        self.det_ = result['det']
        self.var_ = result['var']
        self.converged_ = result['converged']
        self.iterations_ = result['iterations']
        self.time_ = result['time']
        return self

    def summary(self, alpha: float = 0.05) -> None:
        """
        Display a regression summary for a fitted PolyadEstimator, similar to statsmodels/pystats.
        Shows coefficient, std err, z, p-value, and confidence intervals.
        """
        if self.beta_ is None or self.var_ is None:
            print("Model is not fitted or variance is not available.")
            return
        beta = np.asarray(self.beta_)
        var = np.asarray(self.var_)
        se = np.sqrt(np.diag(var))
        z = beta / se
        p = 2 * (1 - norm.cdf(np.abs(z)))
        ci_low = beta + norm.ppf(alpha/2) * se
        ci_upp = beta + norm.ppf(1 - alpha/2) * se
        df = pd.DataFrame({
            'coef': beta,
            'std err': se,
            'z': z,
            'P>|z|': p,
            f'[{100*alpha/2:.1f}%': ci_low,
            f'{100*(1-alpha/2):.1f}%]': ci_upp
        })
        print("="*65)
        print("\t"*3 + "Polyad Fit Results")
        print("="*65)

        if self.n_polyads_ == 0:
            print(f"No polyads found. No optimization step was taken.")
        else:
            print(f"Converged: {self.converged_}")
            print(f"Iterations: {self.iterations_}")
            print(f"Time: {self.time_:.2f} seconds")
            print(f"Number of Positive Edges: {self.n_edges_}")
            print(f"Number of Active Polyads: {self.n_polyads_}")
            if self._show_comparisons:
                print(f"Comparisons: {'; '.join(self.comparisons_)}")
            if self.n_polyads_ == self.max_n_polyads:
                print("(Maximum number of polyads reached. Results may be unreliable.)")

            if self.det_ <= 1e-8 and self.n_polyads_ > 0:
                print("="*65)
                print(df)
                print("="*65)
                print("The optimization procedure encountered a singular Hessian,")
                print("its eigenvalues and eigenvectors are:")
                eigvals, eigvecs = np.linalg.eigh(self.hessian_)
                eigvals *= (np.abs(eigvals) > 1e-8)
                eigvecs *= (np.abs(eigvecs) > 1e-8)
                df = pd.DataFrame({
                    "eigenvalue": eigvals,
                    "eigenvector": list(eigvecs.T),
                })
                df.sort_values(by="eigenvalue", inplace=True)
                print(df)
                print("A singular Hessian may be associated with collinear variables.")
                print("It can also be associated with ill-defined models, e.g.,")
                print("one feature do not vary and is absorbed by the fixed effects.")
                print("The eigenvectors of zero may explain both cases.")
            else:
                print(f"Number of Pairs of Active Polyads Sharing Edges: {self.n_pairs_}")
                print("="*65)
                print(df)
