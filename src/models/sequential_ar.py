"""AMBER's conditional Bayesian AR(P), vectorized over independent metrics.

For each observation, score both pre-update Student t predictions, accumulate
log p(y | M1) - log p(y | M0), and learn from the same observed transition.
Only the time axis is sequential. There are no cross-metric regressors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from models.ar_bayes_factor import ARBayesFactorPrior, _numerical_constant_threshold


@dataclass
class _NIG:
    # Leading axes are (model, metric). V = root @ root.T is the covariance
    # multiplier in theta | sigma^2 ~ N(mean, sigma^2 V).
    mean: np.ndarray
    root: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    @classmethod
    def initialize(
        cls, design: np.ndarray, target: np.ndarray, counts: np.ndarray,
        prior: ARBayesFactorPrior, order: int, include_intercept: bool,
    ) -> _NIG:
        """M0 inherits the normal posterior. M1 starts at the original prior."""
        m, precision = prior.coefficient_parameters(order, include_intercept)
        if not np.isfinite([*m, *precision, prior.alpha, prior.beta]).all():
            raise ValueError("AR prior parameters must be finite")
        # design: (metric, normal transition, coefficient). Invalid rows are zero.
        xt = design.swapaxes(-1, -2)
        post_precision = xt @ design + np.diag(precision)
        rhs = xt @ target[..., None] + (precision * m)[:, None]
        post_mean = np.linalg.solve(post_precision, rhs)[..., 0]
        chol = np.linalg.cholesky(post_precision)
        post_root = np.linalg.solve(chol.swapaxes(-1, -2), np.eye(m.size)[None])
        # Sum of squares avoids subtracting two nearly equal quadratic forms.
        residual = target - (design @ post_mean[..., None])[..., 0]
        post_beta = prior.beta + 0.5 * (
            np.sum(residual**2, axis=-1)
            + np.sum(precision * (post_mean - m)**2, axis=-1)
        )
        return cls(
            mean=np.stack([post_mean, np.broadcast_to(m, post_mean.shape)]),
            root=np.stack([
                post_root,
                np.broadcast_to(np.diag(1 / np.sqrt(precision)), post_root.shape),
            ]),
            alpha=np.stack([prior.alpha + 0.5 * counts, np.full(counts.shape, prior.alpha)]),
            beta=np.stack([post_beta, np.full(counts.shape, prior.beta)]),
        )

    def observe(
        self, x: np.ndarray, y: np.ndarray, valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the two predictions and log densities, then update both states."""
        prediction = np.sum(self.mean * x, axis=-1)
        error = y - prediction
        w = (x[:, None, :] @ self.root)[..., 0, :]
        g = 1.0 + np.sum(w**2, axis=-1)
        # Student t with df=2*alpha and scale^2=beta*g/alpha.
        delta = 0.5 * error**2 / g
        a = self.alpha
        logpdf = (
            gammaln(a + 0.5) - gammaln(a)
            - 0.5 * np.log(2.0 * np.pi * self.beta * g)
            - (a + 0.5) * np.log1p(delta / self.beta)
        )

        # Square-root form of V <- V - (Vx)(Vx)'/g avoids cancellation
        # when a lag is very large relative to the normal-period scale.
        vx = (self.root @ w[..., None])[..., 0]
        self.mean += vx * (error / g)[..., None]
        correction = w / (g + np.sqrt(g))[..., None]
        self.root -= vx[..., :, None] * correction[..., None, :]
        self.beta += delta
        self.alpha += 0.5 * valid
        # Invalid x and y are zero, so all other updates were already no-ops.
        return prediction, np.where(valid, logpdf, 0.0)


def sequential_ar_scores(
    normal: np.ndarray,
    abnormal: np.ndarray,
    *,
    order: int = 3,
    include_intercept: bool = True,
    prior: ARBayesFactorPrior | None = None,
    store_trace: bool = True,
) -> list[dict[str, object]]:
    """Return one RCS record per input column, in original column order.

    Inputs are time-by-metric matrices. A missing sample invalidates its own
    transition and the next P lags, without compressing the time axis.
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("ar_order must be a positive integer")
    if not isinstance(include_intercept, bool):
        raise ValueError("ar_include_intercept must be a boolean")
    normal = np.asarray(normal, dtype=float)
    abnormal = np.asarray(abnormal, dtype=float)
    if normal.ndim != 2 or abnormal.ndim != 2 or normal.shape[1] != abnormal.shape[1]:
        raise ValueError("Expected time-by-metric matrices with matching columns")
    if len(normal) <= order or not len(abnormal):
        raise ValueError("Need more than P normal observations and at least one abnormal observation")

    records: list[dict[str, object]] = []
    columns = []
    centers, scales = [], []
    for i, series in enumerate(normal.T):
        finite = series[np.isfinite(series)]
        record: dict[str, object] = {"score": None}
        records.append(record)
        if len(finite) <= order:
            record["skip_reason"] = "insufficient_normal_data"
            continue
        if _numerical_constant_threshold(finite)[0]:
            record["skip_reason"] = "numerically_constant_normal"
            continue
        center, scale = float(np.mean(finite)), float(np.std(finite, ddof=0))
        if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
            record["skip_reason"] = "invalid_normal_scale"
            continue
        record.update(
            ar_input_center=center, ar_input_scale=scale,
            ar_input_scaling="normal_standard", ar_include_intercept=include_intercept,
        )
        columns.append(i)
        centers.append(center)
        scales.append(scale)
    if not columns:
        return records

    # One continuous observed history. The first abnormal row uses exactly
    # the last P normal values, and later rows use actual observations.
    raw = np.vstack([normal[:, columns], abnormal[:, columns]])
    windows = np.lib.stride_tricks.sliding_window_view(
        (raw - centers) / scales, order + 1, axis=0,
    )
    valid = np.isfinite(windows).all(axis=-1)
    design = windows[..., :-1][..., ::-1]
    if include_intercept:
        design = np.concatenate([np.ones((*valid.shape, 1)), design], axis=-1)
    design = np.where(valid[..., None], design, 0.0)
    target = np.where(valid, windows[..., -1], 0.0)
    split = len(normal) - order
    pre_count = valid[:split].sum(axis=0)
    post_count = valid[split:].sum(axis=0)
    state = _NIG.initialize(
        design[:split].swapaxes(0, 1), target[:split].T, pre_count,
        prior or ARBayesFactorPrior(), order, include_intercept,
    )
    normal_mean = state.mean[0].copy()
    rcs = np.zeros(len(columns))
    if store_trace:
        path = np.empty((len(abnormal), len(columns)))
        means = np.empty((len(abnormal), 2, len(columns)))
        densities = np.empty_like(means)
    for t in range(len(abnormal)):
        row = split + t
        prediction, logpdf = state.observe(design[row], target[row], valid[row])
        rcs += logpdf[1] - logpdf[0]
        if store_trace:
            path[t], means[t], densities[t] = rcs, prediction, logpdf

    for k, i in enumerate(columns):
        record = records[i]
        record.update(ar_pre_rows=int(pre_count[k]), ar_post_rows=int(post_count[k]))
        if not pre_count[k] or not post_count[k]:
            record["skip_reason"] = "no_valid_ar_transitions"
            continue
        if not np.isfinite(rcs[k]):
            raise FloatingPointError(f"Non-finite sequential AR score for column {i}")
        record.update(
            score=float(rcs[k]),
            ar_coefficients=normal_mean[k].tolist(),
            ar_m0_coefficients=state.mean[0, k].tolist(),
            ar_m1_coefficients=state.mean[1, k].tolist(),
        )
        if store_trace:
            # Path index 0 is the first observation (t=1), not the initial state.
            # Do not rank a metric before its first usable transition.
            seen = np.logical_or.accumulate(valid[split:, k])
            record["rcs_path"] = np.where(seen, path[:, k], None).tolist()
            for j in (0, 1):
                for name, values in (("prediction", means), ("log_predictive", densities)):
                    series = values[:, j, k]
                    record[f"{name}_m{j}"] = np.where(
                        valid[split:, k], series, None,
                    ).tolist()
    return records
