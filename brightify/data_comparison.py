import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

from collections.abc import Callable, Iterable
from contextlib import nullcontext
import hashlib
import math
import os

# Enforce single-threaded BLAS/OpenMP behavior before importing numeric libraries.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import entropy
from scipy.stats import wasserstein_distance as _scipy_wasserstein
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    def _threadpool_limits(limits: int = 1):
        return nullcontext()


DEFAULT_COLUMNS = ("ekin", "x", "y", "z", "ux", "uy", "uz")
WEIGHT_COLUMN = "weight"


# Helpers
# -------

def _single_thread_context():
    return _threadpool_limits(limits=1)


def _clamp_01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _squash_unbounded_01(value: float, normalize_01: bool) -> float:
    non_neg = max(0.0, float(value))
    if not normalize_01:
        return non_neg
    return _clamp_01(1.0 - math.exp(-non_neg))


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0 or not math.isfinite(total):
        return np.full(len(w), 1.0 / max(1, len(w)), dtype=np.float64)
    return w / total


def _cols(columns: Iterable[str]) -> list[str]:
    ordered = sorted(columns) if isinstance(columns, set) else list(columns)
    cols = list(dict.fromkeys(ordered))
    if not cols:
        raise ValueError("columns must not be empty.")
    return cols


def _scale(base: int, sf: float, power: float = 1.0) -> int:
    if sf <= 0:
        raise ValueError("scaling_factor must be positive.")
    return max(1, int(round(base * (float(sf) ** power))))


def _nd_bins_per_axis(base_bins: int, n_dims: int, sf: float) -> int:
    scaled = _scale(base_bins, sf, power=1.0)
    per_dim = int(round(scaled ** (1.0 / max(1, n_dims))))
    return max(2, per_dim)


def _col_rng(random_state: int, col: str) -> np.random.Generator:
    digest = hashlib.blake2b(col.encode("utf-8"), digest_size=8).digest()
    col_seed = int.from_bytes(digest, "little")
    return np.random.default_rng([int(random_state), col_seed])


def _sample_1d(
    df_p: pd.DataFrame, df_q: pd.DataFrame, col: str, cap: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = df_p[col].to_numpy(dtype=np.float64)
    q = df_q[col].to_numpy(dtype=np.float64)
    wp = df_p[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
    wq = df_q[WEIGHT_COLUMN].to_numpy(dtype=np.float64)

    n = min(len(p), len(q), cap)
    if len(p) > n:
        idx_p = rng.choice(len(p), size=n, replace=False, p=_normalize_weights(wp))
        p, wp = p[idx_p], wp[idx_p]
    if len(q) > n:
        idx_q = rng.choice(len(q), size=n, replace=False, p=_normalize_weights(wq))
        q, wq = q[idx_q], wq[idx_q]
    return p, q, wp, wq


def _sample_2d(
    df_p: pd.DataFrame, df_q: pd.DataFrame, cols: list[str], cap: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wp_all = df_p[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
    wq_all = df_q[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
    n = min(len(df_p), len(df_q), cap)

    idx_p = (
        rng.choice(len(df_p), size=n, replace=False, p=_normalize_weights(wp_all))
        if len(df_p) > n
        else np.arange(n)
    )
    idx_q = (
        rng.choice(len(df_q), size=n, replace=False, p=_normalize_weights(wq_all))
        if len(df_q) > n
        else np.arange(n)
    )
    return (
        df_p.iloc[idx_p][cols].to_numpy(dtype=np.float64),
        df_q.iloc[idx_q][cols].to_numpy(dtype=np.float64),
        wp_all[idx_p],
        wq_all[idx_q],
    )


def _bounds_1d(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    lo = min(float(np.min(p)), float(np.min(q)))
    hi = max(float(np.max(p)), float(np.max(q)))
    return lo, hi


def _fit_weighted_scaler(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w_norm = _normalize_weights(w)
    mean = np.sum(X * w_norm[:, None], axis=0)
    var = np.sum(w_norm[:, None] * ((X - mean) ** 2), axis=0)
    raw_std = np.sqrt(np.maximum(0.0, var))
    std = np.where(raw_std > 0.0, raw_std, 1.0)
    return mean, std


def _apply_weighted_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def _weighted_standardize(
    X: np.ndarray, Y: np.ndarray, wx: np.ndarray, wy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    combined = np.vstack([X, Y])
    w_combined = np.concatenate([wx, wy])
    mean, std = _fit_weighted_scaler(combined, w_combined)
    return _apply_weighted_scaler(X, mean, std), _apply_weighted_scaler(Y, mean, std)


def _dist_sq(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    aa = np.sum(A**2, axis=1, keepdims=True)
    bb = np.sum(B**2, axis=1, keepdims=True)
    return np.clip(aa + bb.T - 2.0 * (A @ B.T), 0.0, None)


def _weighted_off_diag_mean(mat: np.ndarray, w: np.ndarray) -> float:
    n = mat.shape[0]
    if n <= 1:
        return 0.0
    w_norm = _normalize_weights(w)
    pair_w = np.outer(w_norm, w_norm)
    np.fill_diagonal(pair_w, 0.0)
    total_w = float(np.sum(pair_w))
    if total_w <= 0.0:
        return 0.0
    return float(np.sum(pair_w * mat) / total_w)


def _weighted_pair_mean(mat: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> float:
    wx_norm = _normalize_weights(wx)
    wy_norm = _normalize_weights(wy)
    return float(np.sum(np.outer(wx_norm, wy_norm) * mat))


def _weighted_ks_stat(p: np.ndarray, wp: np.ndarray, q: np.ndarray, wq: np.ndarray) -> float:
    """Two-sample weighted Kolmogorov-Smirnov statistic sup_x |F_P(x) - F_Q(x)|."""
    wp_norm = _normalize_weights(wp)
    wq_norm = _normalize_weights(wq)

    order_p = np.argsort(p, kind="mergesort")
    p_sorted = p[order_p]
    wp_sorted = wp_norm[order_p]

    order_q = np.argsort(q, kind="mergesort")
    q_sorted = q[order_q]
    wq_sorted = wq_norm[order_q]

    grid = np.sort(np.concatenate([p_sorted, q_sorted]))
    idx_p = np.searchsorted(p_sorted, grid, side="right") - 1
    cdf_p = np.where(idx_p < 0, 0.0, np.cumsum(wp_sorted)[np.maximum(0, idx_p)])

    idx_q = np.searchsorted(q_sorted, grid, side="right") - 1
    cdf_q = np.where(idx_q < 0, 0.0, np.cumsum(wq_sorted)[np.maximum(0, idx_q)])

    return float(np.max(np.abs(cdf_p - cdf_q)))


def _hist_probs(
    p: np.ndarray,
    q: np.ndarray,
    wp: np.ndarray,
    wq: np.ndarray,
    edges: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    p_prob = np.histogram(p, bins=edges, weights=wp)[0].astype(np.float64) + eps
    q_prob = np.histogram(q, bins=edges, weights=wq)[0].astype(np.float64) + eps
    return p_prob / np.sum(p_prob), q_prob / np.sum(q_prob)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_norm = _normalize_weights(weights[order])
    cdf = np.cumsum(w_norm)
    midpoints = cdf - 0.5 * w_norm
    q_frac = np.clip(quantiles / 100.0, 0.0, 1.0)
    return np.interp(q_frac, midpoints, v_sorted)


def _psi_edges(
    p: np.ndarray, wp: np.ndarray, lo: float, hi: float, n_bins: int
) -> np.ndarray:
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    pad = max(1e-12, 1e-6 * (hi - lo))
    edges = np.unique(_weighted_quantiles(p, wp, quantiles))
    if len(edges) < 2:
        c = float(edges[0])
        inner = [val for val in (c - pad, c + pad) if lo < val < hi]
        return np.array([lo - pad, *inner, hi + pad], dtype=np.float64)
    edges[0] = lo - pad
    edges[-1] = hi + pad
    return edges


def _grid_probs_nd(
    X: np.ndarray,
    Y: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    bins_per_axis: int,
    eps: float,
    use_quantiles_for_x: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_dims = X.shape[1]
    axis_indices_x: list[np.ndarray] = []
    axis_indices_y: list[np.ndarray] = []
    shape: list[int] = []

    for d in range(n_dims):
        xd = X[:, d]
        yd = Y[:, d]
        lo, hi = _bounds_1d(xd, yd)
        if lo == hi:
            axis_indices_x.append(np.zeros(len(xd), dtype=np.intp))
            axis_indices_y.append(np.zeros(len(yd), dtype=np.intp))
            shape.append(1)
            continue

        if use_quantiles_for_x:
            edges = _psi_edges(xd, wx, lo, hi, bins_per_axis)
        else:
            edges = np.linspace(lo, hi, bins_per_axis + 1)

        n_cell_bins = len(edges) - 1
        ix = np.clip(np.digitize(xd, edges, right=False) - 1, 0, n_cell_bins - 1)
        iy = np.clip(np.digitize(yd, edges, right=False) - 1, 0, n_cell_bins - 1)
        axis_indices_x.append(ix)
        axis_indices_y.append(iy)
        shape.append(n_cell_bins)

    flat_x = np.ravel_multi_index(axis_indices_x, dims=tuple(shape), mode="clip")
    flat_y = np.ravel_multi_index(axis_indices_y, dims=tuple(shape), mode="clip")
    active_bins = np.unique(np.concatenate([flat_x, flat_y]))
    min_len = int(np.max(active_bins)) + 1

    p_mass = np.bincount(flat_x, weights=wx, minlength=min_len)[active_bins].astype(np.float64)
    q_mass = np.bincount(flat_y, weights=wy, minlength=min_len)[active_bins].astype(np.float64)

    p_prob = p_mass + eps
    q_prob = q_mass + eps
    return p_prob / np.sum(p_prob), q_prob / np.sum(q_prob)


def _run_univariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str],
    metric_fn: Callable[[pd.DataFrame, pd.DataFrame, str], float],
) -> dict[str, float]:
    cols = _cols(columns)
    with _single_thread_context():
        return {col: metric_fn(df_p, df_q, col) for col in cols}


# A: Univariate
# -------------

def kolmogorov_smirnov_test(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> dict[str, float]:
    """Weighted column-wise two-sample KS statistic; sample cap scales linearly."""
    cap = _scale(30_000, scaling_factor)

    def _metric(a: pd.DataFrame, b: pd.DataFrame, col: str) -> float:
        p, q, wp, wq = _sample_1d(a, b, col, cap, _col_rng(random_state, col))
        val = _weighted_ks_stat(p, wp, q, wq)
        return _clamp_01(val) if normalize_01 else val

    return _run_univariate(df_p, df_q, columns, _metric)


def wasserstein_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> dict[str, float]:
    """Weighted column-wise 1st Wasserstein distance; sample cap scales linearly."""
    cap = _scale(15_000, scaling_factor)

    def _metric(a: pd.DataFrame, b: pd.DataFrame, col: str) -> float:
        p, q, wp, wq = _sample_1d(a, b, col, cap, _col_rng(random_state, col))
        val = float(_scipy_wasserstein(p, q, u_weights=wp, v_weights=wq))
        return _squash_unbounded_01(val, normalize_01)

    return _run_univariate(df_p, df_q, columns, _metric)


def population_stability_index(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> dict[str, float]:
    """Weighted column-wise PSI (df_p baseline vs. df_q target); bin count scales linearly."""
    n_bins = _scale(bins, scaling_factor)

    def _metric(a: pd.DataFrame, b: pd.DataFrame, col: str) -> float:
        p = a[col].to_numpy(dtype=np.float64)
        q = b[col].to_numpy(dtype=np.float64)
        wp = a[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
        wq = b[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
        lo, hi = _bounds_1d(p, q)
        if lo == hi:
            return 0.0
        edges = _psi_edges(p, wp, lo, hi, n_bins)
        p_prob, q_prob = _hist_probs(p, q, wp, wq, edges, eps)
        val = float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))
        return _squash_unbounded_01(val, normalize_01)

    return _run_univariate(df_p, df_q, columns, _metric)


def _div_or_dist(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str],
    bins: int,
    eps: float,
    metric: str,
    scaling_factor: float,
    normalize_01: bool,
) -> dict[str, float]:
    if metric not in ("kl", "js"):
        raise ValueError("Unsupported metric. Choose 'kl' or 'js'.")
    n_bins = _scale(bins, scaling_factor)
    fn = entropy if metric == "kl" else jensenshannon

    def _metric(a: pd.DataFrame, b: pd.DataFrame, col: str) -> float:
        p = a[col].to_numpy(dtype=np.float64)
        q = b[col].to_numpy(dtype=np.float64)
        wp = a[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
        wq = b[WEIGHT_COLUMN].to_numpy(dtype=np.float64)
        lo, hi = _bounds_1d(p, q)
        if lo == hi:
            return 0.0
        p_prob, q_prob = _hist_probs(p, q, wp, wq, np.linspace(lo, hi, n_bins + 1), eps)
        val = float(fn(p_prob, q_prob))
        if metric == "kl":
            return _squash_unbounded_01(val, normalize_01)
        return _clamp_01(val) if normalize_01 else val

    return _run_univariate(df_p, df_q, columns, _metric)


def kl_divergence(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> dict[str, float]:
    """Weighted column-wise KL divergence D_KL(P || Q); bin count scales linearly."""
    return _div_or_dist(df_p, df_q, columns, bins, eps, "kl", scaling_factor, normalize_01)


def js_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> dict[str, float]:
    """Weighted column-wise Jensen-Shannon distance; bin count scales linearly."""
    return _div_or_dist(df_p, df_q, columns, bins, eps, "js", scaling_factor, normalize_01)


# B: Multivariate
# ---------------

def wasserstein_distance_multivariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted multivariate 1-Wasserstein distance via optimal assignment on standardized samples."""
    cols = _cols(columns)
    cap = _scale(2_000, scaling_factor, power=0.5)
    with _single_thread_context():
        X, Y, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X, Y = _weighted_standardize(X, Y, wp, wq)
        wp_norm = _normalize_weights(wp)
        wq_norm = _normalize_weights(wq)
        dist = cdist(X, Y, metric="euclidean")
        weighted_cost = dist * np.outer(wp_norm, wq_norm)
        row_ind, col_ind = linear_sum_assignment(weighted_cost)
        val = float(np.sum(weighted_cost[row_ind, col_ind]) * len(wp_norm))
    return _squash_unbounded_01(val, normalize_01)


def psi_multivariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted multivariate PSI over standardized joint grid bins."""
    cols = _cols(columns)
    cap = _scale(10_000, scaling_factor, power=0.5)
    bins_per_axis = _nd_bins_per_axis(bins, len(cols), scaling_factor)
    with _single_thread_context():
        X, Y, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X, Y = _weighted_standardize(X, Y, wp, wq)
        p_prob, q_prob = _grid_probs_nd(
            X, Y, wp, wq, bins_per_axis, eps, use_quantiles_for_x=True
        )
        val = float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))
    return _squash_unbounded_01(val, normalize_01)


def _div_or_dist_multivariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str],
    bins: int,
    eps: float,
    metric: str,
    random_state: int,
    scaling_factor: float,
    normalize_01: bool,
) -> float:
    if metric not in ("kl", "js"):
        raise ValueError("Unsupported metric. Choose 'kl' or 'js'.")
    cols = _cols(columns)
    cap = _scale(10_000, scaling_factor, power=0.5)
    bins_per_axis = _nd_bins_per_axis(bins, len(cols), scaling_factor)
    fn = entropy if metric == "kl" else jensenshannon
    with _single_thread_context():
        X, Y, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X, Y = _weighted_standardize(X, Y, wp, wq)
        p_prob, q_prob = _grid_probs_nd(
            X, Y, wp, wq, bins_per_axis, eps, use_quantiles_for_x=False
        )
        val = float(fn(p_prob, q_prob))
    if metric == "kl":
        return _squash_unbounded_01(val, normalize_01)
    return _clamp_01(val) if normalize_01 else val


def kl_divergence_multivariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted multivariate KL divergence D_KL(P || Q) over standardized joint grid bins."""
    return _div_or_dist_multivariate(
        df_p, df_q, columns, bins, eps, "kl", random_state, scaling_factor, normalize_01
    )


def js_distance_multivariate(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = 50,
    eps: float = 1e-10,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted multivariate Jensen-Shannon distance over standardized joint grid bins."""
    return _div_or_dist_multivariate(
        df_p, df_q, columns, bins, eps, "js", random_state, scaling_factor, normalize_01
    )


def energy_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted scale-invariant multivariate energy distance; sample cap scales with sqrt(sf)."""
    cols = _cols(columns)
    cap = _scale(2_000, scaling_factor, power=0.5)
    with _single_thread_context():
        X, Y, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X, Y = _weighted_standardize(X, Y, wp, wq)
        d_xy = np.sqrt(_dist_sq(X, Y))
        d_xx = np.sqrt(_dist_sq(X, X))
        d_yy = np.sqrt(_dist_sq(Y, Y))
        val = (
            2.0 * _weighted_pair_mean(d_xy, wp, wq)
            - _weighted_off_diag_mean(d_xx, wp)
            - _weighted_off_diag_mean(d_yy, wq)
        )
    return _squash_unbounded_01(val, normalize_01)


def mmd_squared(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted squared scale-invariant RBF MMD; sample cap scales with sqrt(sf)."""
    cols = _cols(columns)
    cap = _scale(2_000, scaling_factor, power=0.5)
    with _single_thread_context():
        X, Y, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X, Y = _weighted_standardize(X, Y, wp, wq)
        pool = np.vstack([X, Y])
        pos = _dist_sq(pool, pool)
        pos = pos[pos > 0.0]
        med_dist = float(np.median(np.sqrt(pos))) if pos.size > 0 else 0.0
        gamma = 1.0 / (2.0 * med_dist**2) if med_dist > 0.0 else 1.0
        k_xx = np.exp(-gamma * _dist_sq(X, X))
        k_yy = np.exp(-gamma * _dist_sq(Y, Y))
        k_xy = np.exp(-gamma * _dist_sq(X, Y))
        val = (
            _weighted_off_diag_mean(k_xx, wp)
            + _weighted_off_diag_mean(k_yy, wq)
            - 2.0 * _weighted_pair_mean(k_xy, wp, wq)
        )
    return _squash_unbounded_01(val, normalize_01)


def c2st(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    random_state: int = 42,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
) -> float:
    """Weighted stratified k-fold CV Random Forest accuracy; samples and trees scale with sqrt(sf)."""
    cols = _cols(columns)
    cap = _scale(10_000, scaling_factor, power=0.5)
    n_trees = _scale(20, scaling_factor, power=0.5)
    with _single_thread_context():
        X_p, X_q, wp, wq = _sample_2d(df_p, df_q, cols, cap, np.random.default_rng(random_state))
        X = np.vstack([X_p, X_q])
        y = np.concatenate([np.zeros(len(X_p), dtype=int), np.ones(len(X_q), dtype=int)])
        w = np.concatenate([np.maximum(0.0, wp), np.maximum(0.0, wq)])
        min_class_count = int(np.min(np.bincount(y)))
        n_splits = min(5, min_class_count)
        if n_splits < 2:
            return 0.0 if normalize_01 else 0.5

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        fold_scores: list[float] = []
        for train_idx, val_idx in cv.split(X, y):
            mean, std = _fit_weighted_scaler(X[train_idx], w[train_idx])
            X_train_scaled = _apply_weighted_scaler(X[train_idx], mean, std)
            X_val_scaled = _apply_weighted_scaler(X[val_idx], mean, std)

            clf = RandomForestClassifier(
                n_estimators=n_trees,
                max_depth=8,
                n_jobs=1,
                random_state=random_state,
            )
            clf.fit(X_train_scaled, y[train_idx], sample_weight=w[train_idx])
            preds = clf.predict(X_val_scaled)
            w_val = w[val_idx]
            w_sum = float(np.sum(w_val))
            if w_sum > 0.0:
                fold_scores.append(float(np.sum(w_val * (preds == y[val_idx])) / w_sum))
            else:
                fold_scores.append(float(np.mean(preds == y[val_idx])))

        acc = float(np.mean(fold_scores)) if fold_scores else 0.5

    if normalize_01:
        return _clamp_01(2.0 * abs(acc - 0.5))
    return _clamp_01(acc)


# C: Combinations
# ---------------

from collections.abc import Iterable
from typing import Any
import pandas as pd


def evaluate_univariate_metrics(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all weighted univariate column-wise metrics safely with error handling."""
    if verbose:
        print("Running univariate metrics (KS, Wasserstein, PSI, KL, JS)...")

    results: dict[str, Any] = {}

    metrics_to_run = {
        "kolmogorov_smirnov": lambda: kolmogorov_smirnov_test(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "wasserstein": lambda: wasserstein_distance(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "psi": lambda: population_stability_index(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "kl_divergence": lambda: kl_divergence(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "js_distance": lambda: js_distance(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
    }

    for name, func in metrics_to_run.items():
        try:
            results[name] = func()
        except Exception as e:
            # Catch exceptions gracefully so other metrics still run.
            results[name] = {"error": str(e)}

    if verbose:
        print("Univariate metrics complete.")

    return results


def evaluate_multivariate_metrics(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all weighted multivariate joint distribution metrics safely with error handling."""
    if verbose:
        print(
            "Calculating multivariate metrics "
            "(Wasserstein, PSI, KL, JS, Energy distance, MMD, C2ST)..."
        )

    results: dict[str, Any] = {}

    metrics_to_run = {
        "wasserstein": lambda: wasserstein_distance_multivariate(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "psi": lambda: psi_multivariate(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "kl_divergence": lambda: kl_divergence_multivariate(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "js_distance": lambda: js_distance_multivariate(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "energy_distance": lambda: energy_distance(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "mmd": lambda: mmd_squared(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
        "c2st": lambda: c2st(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
        ),
    }

    for name, func in metrics_to_run.items():
        try:
            results[name] = func()
        except Exception as e:
            results[name] = {"error": str(e)}

    if verbose:
        print("Multivariate metrics complete.")

    return results


def evaluate_all_metrics(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    normalize_01: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Master wrapper that safely evaluates both univariate and multivariate suites.

    Set scaling_factor to a value larger than 1 to increase the amount/difficulty of computation.
    """
    if verbose:
        print("Starting evaluation of all univariate and multivariate metrics...")

    return {
        "univariate": evaluate_univariate_metrics(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
            verbose=verbose,
        ),
        "multivariate": evaluate_multivariate_metrics(
            df_p=df_p,
            df_q=df_q,
            columns=columns,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
            verbose=verbose,
        ),
    }


# OTHER
# -----

def smooth_elbow(x_array, y_array, plot=False):
    """
    Calculate x position of elbow of a falling curve y(x). That is where it has its maximum bend.
    It first smoothes the curve.
    """
    
    # Smooth the data
    smoothed_y = savgol_filter(y_array, window_length=5, polyorder=2)

    # Normalize coordinates to find the elbow mathematically
    x_norm = (x_array - x_array[0]) / (x_array[-1] - x_array[0])
    y_norm = (smoothed_y - smoothed_y[0]) / (smoothed_y[-1] - smoothed_y[0])

    line_vec = np.array([x_norm[-1] - x_norm[0], y_norm[-1] - y_norm[0]])
    line_vec = line_vec / np.linalg.norm(line_vec)

    vecs = np.column_stack((x_norm - x_norm[0], y_norm - y_norm[0]))
    scalar_projections = np.dot(vecs, line_vec)
    projections = np.outer(scalar_projections, line_vec)
    perpendicular_vecs = vecs - projections
    distances = np.linalg.norm(perpendicular_vecs, axis=1)

    elbow_idx = np.argmax(distances)
    optimal_x = x_array[elbow_idx]
    optimal_y = smoothed_y[elbow_idx]

    if plot:
        # Calculate the projection point on the baseline in original coordinates (for drawing)
        P0 = np.array([x_array[0], smoothed_y[0]])          # Start point
        P1 = np.array([x_array[-1], smoothed_y[-1]])        # End point
        P_elbow = np.array([x_array[elbow_idx], smoothed_y[elbow_idx]]) # Elbow point

        chord_vec = P1 - P0
        chord_unit = chord_vec / np.linalg.norm(chord_vec)
        elbow_vec = P_elbow - P0
        proj_length = np.dot(elbow_vec, chord_unit)
        P_proj = P0 + proj_length * chord_unit  # Closest point on the baseline to the elbow

        # Plotting everything
        plt.figure(figsize=(10, 6))

        # Plot raw and smoothed curves
        plt.plot(x_array, y_array, 'o', color='gray', alpha=0.5, label='Raw Y (Noisy)')
        plt.plot(x_array, smoothed_y, 'b-', linewidth=2, label='Smoothed Trendline')

        # Draw the baseline straight line (chord) from start to end
        plt.plot([P0[0], P1[0]], [P0[1], P1[1]], 'k--', label='Baseline (Chord Line)', alpha=0.7)

        # Draw the perpendicular distance line from the elbow to the baseline
        plt.plot([P_elbow[0], P_proj[0]], [P_elbow[1], P_proj[1]], 'r-', linewidth=2.5, label='Max Distance (Elbow Gap)')

        # Highlight the exact elbow point
        plt.plot(optimal_x, optimal_y, 'ro', markersize=9, label=f'Optimal X: {optimal_x}')

        # Labels and formatting
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Visualizing the Elbow Method & Maximum Perpendicular Distance")
        plt.legend(loc='upper right')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.show()

    return optimal_x

# %%
# Example data with bumps/noise
# n_fit = np.array([100, 300, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000])
# metric = np.array([5.2, 4.8, 3.1, 2.9, 1.6, 1.9, 0.9, 1.1, 0.6, 0.58, 0.57])
# print(smooth_elbow(x_array=n_fit, y_array=metric, plot=True))
