# %%
"""Weighted DataFrame comparison and pivot-sweep utilities.

The module compares two pandas DataFrames or a reference DataFrame against
ordered pivots. It supports existing column names, validated arithmetic
formulas over existing columns, univariate and multivariate combinations,
weighted distribution metrics, classifier-based comparison, and pivot-sweep
evaluation returning both raw and [0, 1]-normalized dissimilarity scores.

Monte Carlo weights are read from the ``weight`` column and are normalized
by each metric where a probability distribution is required. Computation is
sample-bounded for large inputs.
"""

import ast
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import csv
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from itertools import chain
import math
from pathlib import Path
import re
import sys
import threading
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import entropy
from scipy.stats import wasserstein_distance as _scipy_wasserstein
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold


DEFAULT_COLUMNS = ("ekin", "x", "y", "z", "ux", "uy", "uz", "time")
WEIGHT_COLUMN = "weight"

DEFAULT_BINS = 40
DEFAULT_EPS = 1e-10
DEFAULT_RANDOM_STATE = 42

# Linear scaling bases (power=1.0) calibrated to stay well under ~4 GB peak RAM
# on two 20M-row DataFrames at scaling_factor=1.0.
BASE_CAP_KS = 20_000
BASE_CAP_W1_1D = 12_000
BASE_CAP_W1_ND = 400
BASE_CAP_GRID_ND = 6_000
BASE_CAP_PAIRWISE_ND = 1_200
BASE_CAP_C2ST = 6_000
BASE_TREES_C2ST = 16

MetricKey = tuple[str, ...]


@dataclass(frozen=True)
class MetricScore:
    """Raw metric value paired with its [0, 1] dissimilarity score."""

    raw: float
    norm01: float


@dataclass(frozen=True)
class MetricSeries:
    """Aligned 1D float64 arrays of raw and [0, 1]-normalized scores across pivots."""

    raw: np.ndarray
    norm01: np.ndarray

    def to_dataframe(
        self,
        pivot_index: Sequence[object] | pd.Index | None = None,
        index_name: str = "pivot",
    ) -> pd.DataFrame:
        """Convert this series into a ``raw``/``norm01`` DataFrame for plotting or analysis."""
        n = len(self.raw)
        if len(self.norm01) != n:
            raise ValueError("MetricSeries raw and norm01 arrays must have equal length.")
        if pivot_index is not None:
            idx = pd.Index(pivot_index, name=index_name)
            if len(idx) != n:
                raise ValueError(
                    f"pivot_index length ({len(idx)}) must match series length ({n})."
                )
        else:
            idx = pd.RangeIndex(start=0, stop=n, step=1, name=index_name)
        return pd.DataFrame(
            {
                "raw": np.asarray(self.raw, dtype=np.float64),
                "norm01": np.asarray(self.norm01, dtype=np.float64),
            },
            index=idx,
        )


MetricResult = dict[MetricKey, MetricScore]
MetricSeriesMap = dict[str, dict[MetricKey, MetricSeries]]
ColumnsInput = str | Iterable[str] | Iterable[Iterable[str]]

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_FORMULA_FUNCS = (
    "abs", "sqrt", "cbrt", "exp", "log", "log10", "log2",
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2",
    "sinh", "cosh", "tanh", "hypot", "minimum", "maximum", "clip",
)

# Limits concurrent dense ND Wasserstein optimal-transport solves across threads
# so multiple workers do not allocate large cost matrices simultaneously.
_ND_WASSERSTEIN_SEMAPHORE = threading.BoundedSemaphore(value=2)


# User-Friendly Diagnostics
# -------------------------

def _report_bad_input(verbose: bool, message: str, allowed_hint: str) -> None:
    """Print a concise input-error diagnostic only when verbose diagnostics are enabled."""
    if verbose:
        print(f"[Input Error] {message}\n  Allowed: {allowed_hint}", file=sys.stderr)


def _log_comparison_progress(verbose: bool, message: str, lock: threading.Lock | None = None) -> None:
    if verbose:
        if lock is not None:
            with lock:
                print(f"[Comparison] {message}", flush=True)
        else:
            print(f"[Comparison] {message}", flush=True)


def _csv_cell(value: object) -> str:
    return "" if value is None else str(value)


def _load_csv_comparison_keys(
    csv_path: Path,
    fieldnames: list[str],
    key_fields: list[str],
) -> tuple[set[tuple[str, ...]], bool]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set(), True

    existing_keys: set[tuple[str, ...]] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != fieldnames:
            raise ValueError(
                f"Comparison CSV columns must be {fieldnames!r}; "
                f"found {reader.fieldnames!r}."
            )
        for line_number, row in enumerate(reader, start=2):
            if any(row.get(field) is None for field in fieldnames):
                raise ValueError(
                    f"Comparison CSV has an incomplete row at line {line_number}."
                )
            existing_keys.add(tuple(row[field] for field in key_fields))
    return existing_keys, False


def _comparison_csv_key(
    metadata: Mapping[str, object],
    metadata_fields: Sequence[str],
    metric_name: str,
    combo: MetricKey,
) -> tuple[str, ...]:
    return (
        *(_csv_cell(metadata[field]) for field in metadata_fields),
        metric_name,
        " | ".join(combo),
    )


# Safe Formula Evaluation
# -----------------------

def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate division without emitting floating-point warnings; invalid results become NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.true_divide(a, b)
    return np.where(np.isfinite(out), out, np.nan)


def _safe_floordiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate floor division safely, returning NaN for undefined values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.floor_divide(a, b)
    return np.where(np.isfinite(out), out, np.nan)


def _safe_pow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate exponentiation safely, returning NaN for undefined values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.power(a, b)
    return np.where(np.isfinite(out), out, np.nan)


def _safe_sqrt(x: np.ndarray) -> np.ndarray:
    """Return square roots for non-negative values and NaN for negative values."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(x >= 0.0, x, np.nan))


def _safe_log(x: np.ndarray) -> np.ndarray:
    """Return natural logarithms for positive values and NaN otherwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(x > 0.0, x, np.nan))


def _safe_log10(x: np.ndarray) -> np.ndarray:
    """Return base-10 logarithms for positive values and NaN otherwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(np.where(x > 0.0, x, np.nan))


def _safe_log2(x: np.ndarray) -> np.ndarray:
    """Return base-2 logarithms for positive values and NaN otherwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(np.where(x > 0.0, x, np.nan))


_SAFE_FUNCS: dict[str, Callable[..., np.ndarray | float]] = {
    "abs": np.abs,
    "sqrt": _safe_sqrt,
    "cbrt": np.cbrt,
    "exp": np.exp,
    "log": _safe_log,
    "log10": _safe_log10,
    "log2": _safe_log2,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "arctan2": np.arctan2,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "hypot": np.hypot,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "clip": np.clip,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: _safe_div,
    ast.FloorDiv: _safe_floordiv,
    ast.Pow: _safe_pow,
    ast.Mod: np.mod,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[np.ndarray], np.ndarray]] = {
    ast.UAdd: lambda x: np.asarray(x, dtype=np.float64),
    ast.USub: lambda x: np.negative(np.asarray(x, dtype=np.float64)),
}


@lru_cache(maxsize=256)
def _parse_and_validate_formula(expr: str) -> tuple[ast.Expression, tuple[str, ...]]:
    """Parse and validate a formula expression once, returning its AST and referenced names."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Formula expression must be a non-empty string.")
    if len(expr) > 512:
        raise ValueError("Formula expression exceeds maximum allowed length (512 chars).")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula syntax: {expr!r}") from exc

    names: list[str] = []
    seen: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Call,
                ast.Name,
                ast.Load,
                ast.Constant,
                *tuple(_ALLOWED_BINOPS.keys()),
                *tuple(_ALLOWED_UNARYOPS.keys()),
            ),
        ):
            pass
        else:
            raise ValueError(f"Unsupported syntax element in formula {expr!r}: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Only numeric constants are allowed in formula {expr!r}.")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                func_name = getattr(node.func, "id", "<expr>")
                raise ValueError(f"Unsupported or unsafe function in formula {expr!r}: {func_name!r}")
            if node.keywords:
                raise ValueError(f"Keyword arguments are not supported in formula {expr!r}.")
        elif isinstance(node, ast.Name):
            if node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTANTS:
                if node.id not in seen:
                    seen.add(node.id)
                    names.append(node.id)

    assert isinstance(tree, ast.Expression)
    return tree, tuple(names)


def _extract_formula_names(expr: str) -> list[str]:
    """Validate formula AST and return referenced column/variable names."""
    _, names = _parse_and_validate_formula(expr)
    return list(names)


def _eval_ast_node(
    node: ast.AST, n_rows: int, col_arrays: dict[str, np.ndarray]
) -> np.ndarray:
    """Recursively evaluate one node of the restricted formula AST."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, n_rows, col_arrays)

    if isinstance(node, ast.Constant):
        return np.full(n_rows, float(node.value), dtype=np.float64)

    if isinstance(node, ast.Name):
        if node.id in col_arrays:
            return np.asarray(col_arrays[node.id], dtype=np.float64)
        if node.id in _SAFE_CONSTANTS:
            return np.full(n_rows, float(_SAFE_CONSTANTS[node.id]), dtype=np.float64)
        raise ValueError(f"Unknown variable {node.id!r} in formula.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator in formula: {type(node.op).__name__}")
        operand = _eval_ast_node(node.operand, n_rows, col_arrays)
        return op_fn(operand)

    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator in formula: {type(node.op).__name__}")
        left = _eval_ast_node(node.left, n_rows, col_arrays)
        right = _eval_ast_node(node.right, n_rows, col_arrays)
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Invalid function call in formula.")
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_ast_node(arg, n_rows, col_arrays) for arg in node.args]
        result = fn(*args)
        arr = np.asarray(result, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(n_rows, float(arr), dtype=np.float64)
        return arr

    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _evaluate_formula(
    expr: str,
    n_rows: int,
    col_arrays: dict[str, np.ndarray],
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a formula safely using a cached AST; if indices are given, evaluate only those rows."""
    tree, ref_names = _parse_and_validate_formula(expr)
    for name in ref_names:
        if name not in col_arrays:
            raise KeyError(f"Column {name!r} referenced in formula {expr!r} not found.")

    if indices is None:
        env = col_arrays
        target_len = n_rows
    else:
        env = {k: v[indices] for k, v in col_arrays.items()}
        target_len = len(indices)

    values = _eval_ast_node(tree, target_len, env)
    if values.shape != (target_len,):
        values = np.broadcast_to(values, (target_len,)).astype(np.float64, copy=True)
    return values


# Helpers & Memory-Bounded Cache
# --------------------------------

def _clamp_01(value: float) -> float:
    """Clamp finite values to [0, 1] and map non-finite values to 1."""
    if not math.isfinite(value):
        return 1.0
    return min(1.0, max(0.0, float(value)))


def _dissimilarity_01(value: float, bounded_max: float | None = None) -> float:
    """Map a non-negative metric value to [0, 1].

    Bounded metrics are divided by ``bounded_max``. Unbounded metrics use
    ``1 - exp(-value)``, so identical distributions tend toward 0 and increasingly
    separated distributions tend toward 1 without assuming a finite theoretical upper bound.
    """
    val = float(value)
    if not math.isfinite(val):
        return 1.0
    non_neg = max(0.0, val)
    if bounded_max is not None and bounded_max > 0.0:
        return _clamp_01(non_neg / bounded_max)
    return _clamp_01(1.0 - math.exp(-non_neg))


def _make_metric_score(raw_value: float, bounded_max: float | None = None) -> MetricScore:
    """Construct a MetricScore containing both raw and [0, 1]-normalized values."""
    val = float(raw_value)
    raw_clean = max(0.0, val) if math.isfinite(val) else float("inf")
    return MetricScore(raw=raw_clean, norm01=_dissimilarity_01(raw_clean, bounded_max=bounded_max))


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize positive finite Monte Carlo weights, falling back to uniform weights."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    total = float(np.sum(w))
    if total <= 0.0:
        return np.full(len(w), 1.0 / max(1, len(w)), dtype=np.float64)
    return w / total


def _dedup_preserve_order(items: Iterable[str]) -> tuple[str, ...]:
    """Sort sets or preserve iterable order, then remove duplicate column/formula names."""
    ordered = sorted(items) if isinstance(items, set) else list(items)
    if any(not isinstance(item, str) or not item.strip() for item in ordered):
        raise ValueError("Every column/formula entry in a combination must be a non-empty string.")
    deduped = tuple(dict.fromkeys(ordered))
    if not deduped:
        raise ValueError("Column combination must not be empty.")
    return deduped


def _normalize_combinations(columns: ColumnsInput, verbose: bool = False) -> list[MetricKey]:
    """Normalize columns and formulas into ordered, deduplicated ``MetricKey`` tuples."""
    allowed_hint = (
        "str (column name or math formula like 'x*z' or 'sqrt(ekin)'), "
        "iterable of str (e.g. ['ekin', 'x*z']), or iterable of iterables of str "
        "(e.g. [['x', 'y'], ['sqrt(ekin)', 'z']])."
    )
    try:
        if isinstance(columns, str):
            if not columns.strip():
                raise ValueError("Column name or formula string must not be empty.")
            return [(columns,)]

        if isinstance(columns, set):
            if not columns:
                raise ValueError("columns set must not be empty.")
            if all(isinstance(item, str) for item in columns):
                items = sorted(columns)
                return [(col,) for col in items]
            if all(isinstance(item, Iterable) and not isinstance(item, str) for item in columns):
                try:
                    items = sorted(columns)
                except Exception:
                    items = list(columns)
                combos = []
                seen_combos = set()
                for group in items:
                    combo = _dedup_preserve_order(group)
                    if combo not in seen_combos:
                        seen_combos.add(combo)
                        combos.append(combo)
                return combos
            raise ValueError("A set must contain only strings or only non-string iterables.")

        if not isinstance(columns, Iterable):
            raise ValueError(f"Expected str or iterable for columns, got {type(columns).__name__}.")

        raw_list = list(columns)
        if not raw_list:
            raise ValueError("columns must not be empty.")

        first = raw_list[0]
        is_nested = not isinstance(first, str) and isinstance(first, Iterable)

        combos: list[MetricKey] = []
        seen_combos: set[MetricKey] = set()

        if is_nested:
            for group in raw_list:
                if isinstance(group, str) or not isinstance(group, Iterable):
                    raise ValueError("Each combination in a nested collection must be a non-str iterable.")
                combo = _dedup_preserve_order(group)
                if combo not in seen_combos:
                    seen_combos.add(combo)
                    combos.append(combo)
        else:
            for col in raw_list:
                if not isinstance(col, str) or not col.strip():
                    raise ValueError("Each column/formula entry must be a non-empty string.")
                combo = (col,)
                if combo not in seen_combos:
                    seen_combos.add(combo)
                    combos.append(combo)

        return combos
    except Exception as exc:
        _report_bad_input(verbose, str(exc), allowed_hint)
        raise


def _normalize_metric_names(
    metrics: Iterable[str] | str | None,
    verbose: bool = False,
) -> list[str]:
    """Normalize a metric name or iterable of names while preserving first occurrence."""
    allowed_metrics = sorted(ALL_METRICS.keys())
    allowed_hint = f"None (all metrics) or a metric name/subset of {allowed_metrics}."
    try:
        if metrics is None:
            return allowed_metrics
        if isinstance(metrics, str):
            names = [metrics]
        else:
            if not isinstance(metrics, Iterable):
                raise ValueError(f"metrics must be a metric name or iterable, got {type(metrics).__name__}.")
            names = list(dict.fromkeys(metrics))
        if not names:
            raise ValueError("metrics must not be empty when provided.")
        for name in names:
            if not isinstance(name, str):
                raise ValueError(f"Metric names must be strings, got {name!r}.")
            if name not in ALL_METRICS:
                raise ValueError(f"Unknown metric {name!r}.")
        return names
    except Exception as exc:
        _report_bad_input(verbose, str(exc), allowed_hint)
        raise


def _normalize_max_workers(max_workers: int | None, verbose: bool = False) -> int:
    """Validate and normalize max_workers into a positive worker thread count."""
    allowed_hint = "None or positive int (e.g. 1, 4, 8); bool or < 1 rejected."
    if max_workers is None:
        return 4
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        msg = f"Invalid max_workers={max_workers!r}."
        _report_bad_input(verbose, msg, allowed_hint)
        raise ValueError(msg)
    return max_workers


def _scale_linear(
    base: int, sf: float, min_val: int = 1, max_val: int | None = None, verbose: bool = False
) -> int:
    """Scale computational parameters linearly (power=1.0) with scaling_factor."""
    allowed_hint = "positive finite int or float (e.g. 0.5, 1.0, 2.0); bool or <= 0 or NaN/inf rejected."
    if not isinstance(sf, (int, float)) or isinstance(sf, bool) or not math.isfinite(sf) or sf <= 0:
        msg = f"Invalid scaling_factor={sf!r}."
        _report_bad_input(verbose, msg, allowed_hint)
        raise ValueError(msg)
    scaled = int(round(base * float(sf)))
    scaled = max(min_val, scaled)
    if max_val is not None:
        scaled = min(max_val, scaled)
    return scaled


def _nd_bins_per_axis(base_bins: int, n_dims: int, sf: float) -> int:
    """Choose a bounded per-axis bin count, decreasing the count as dimensionality grows."""
    per_axis_base = max(4, base_bins // max(1, min(4, n_dims)))
    return _scale_linear(per_axis_base, sf, min_val=2, max_val=32)


def _col_rng(random_state: int, col: str) -> np.random.Generator:
    """Create a deterministic sampler seeded from the random state and column/formula text."""
    digest = hashlib.blake2b(col.encode("utf-8"), digest_size=8).digest()
    col_seed = int.from_bytes(digest, "little")
    return np.random.default_rng([int(random_state), col_seed])


def _combo_rng(random_state: int, combo: MetricKey) -> np.random.Generator:
    """Create a deterministic sampler seeded from the random state and a metric key."""
    payload = "\x1f".join(combo).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    combo_seed = int.from_bytes(digest, "little")
    return np.random.default_rng([int(random_state), combo_seed])


def _fit_weighted_scaler(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit weighted per-column means and standard deviations for multivariate scaling."""
    w_norm = _normalize_weights(w)
    mean = np.sum(X * w_norm[:, None], axis=0)
    var = np.sum(w_norm[:, None] * ((X - mean) ** 2), axis=0)
    raw_std = np.sqrt(np.maximum(0.0, var))
    std = np.where(raw_std > 0.0, raw_std, 1.0)
    return mean, std


def _apply_weighted_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply one fitted weighted scaler to a multivariate NumPy matrix."""
    return (X - mean) / std


@dataclass
class _EvalCache:
    """Memory-bounded cache treating existing DataFrame column names (even math-like ones) first."""

    df_p: pd.DataFrame
    df_q: pd.DataFrame
    verbose: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _p_cols: dict[str, np.ndarray] = field(default_factory=dict)
    _q_cols: dict[str, np.ndarray] = field(default_factory=dict)
    _p_lru_formulas: OrderedDict[str, None] = field(default_factory=OrderedDict, repr=False)
    _q_lru_formulas: OrderedDict[str, None] = field(default_factory=OrderedDict, repr=False)
    _p_base_env: dict[str, np.ndarray] | None = field(default=None, init=False)
    _q_base_env: dict[str, np.ndarray] | None = field(default=None, init=False)
    _wp: np.ndarray | None = field(default=None, init=False)
    _wq: np.ndarray | None = field(default=None, init=False)
    _sample_1d_cache: dict[
        tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = field(default_factory=dict)
    _sample_nd_cache: dict[
        tuple[MetricKey, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = field(default_factory=dict)
    _std_nd_cache: dict[
        tuple[MetricKey, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = field(default_factory=dict)
    _bounds_cache: dict[str, tuple[float, float]] = field(default_factory=dict)
    _scalar_cache: dict[tuple[object, ...], float] = field(default_factory=dict)
    _formula_cache_limit: int = 4

    def clear_derived(self) -> None:
        """Release computed arrays, samples, and scalar entries to free memory."""
        with self._lock:
            self._p_cols.clear()
            self._q_cols.clear()
            self._p_lru_formulas.clear()
            self._q_lru_formulas.clear()
            self._p_base_env = None
            self._q_base_env = None
            self._wp = None
            self._wq = None
            self._sample_1d_cache.clear()
            self._sample_nd_cache.clear()
            self._std_nd_cache.clear()
            self._bounds_cache.clear()
            self._scalar_cache.clear()

    def _store_col_locked(
        self,
        token: str,
        arr: np.ndarray,
        is_direct: bool,
        cols_dict: dict[str, np.ndarray],
        lru_order: OrderedDict[str, None],
    ) -> None:
        """Store a column array, maintaining a bounded LRU cache for formula results."""
        if is_direct:
            cols_dict[token] = arr
            return

        if token in lru_order:
            lru_order.move_to_end(token)
            cols_dict[token] = arr
            return

        if self._formula_cache_limit <= 0:
            return

        while len(lru_order) >= self._formula_cache_limit:
            evicted_token, _ = lru_order.popitem(last=False)
            cols_dict.pop(evicted_token, None)

        lru_order[token] = None
        cols_dict[token] = arr

    def _validate_dataframes(self) -> None:
        """Validate DataFrame types, non-empty shapes, and required weight columns."""
        if not isinstance(self.df_p, pd.DataFrame) or not isinstance(self.df_q, pd.DataFrame):
            msg = "df_p and df_q must be pandas DataFrames."
            _report_bad_input(self.verbose, msg, "two non-empty pandas.DataFrame objects with a 'weight' column.")
            raise TypeError(msg)
        if len(self.df_p) == 0 or len(self.df_q) == 0:
            msg = "df_p and df_q must be non-empty."
            _report_bad_input(self.verbose, msg, "DataFrames with at least 1 row.")
            raise ValueError(msg)
        if WEIGHT_COLUMN not in self.df_p.columns or WEIGHT_COLUMN not in self.df_q.columns:
            msg = f"Missing required weight column {WEIGHT_COLUMN!r}."
            _report_bad_input(self.verbose, msg, f"DataFrames containing column {WEIGHT_COLUMN!r}.")
            raise KeyError(msg)

    def _weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cached float64 copies/views of the two Monte Carlo weight columns."""
        self._validate_dataframes()
        with self._lock:
            if self._wp is None or self._wq is None:
                self._wp = self.df_p[WEIGHT_COLUMN].to_numpy(dtype=np.float64, copy=False)
                self._wq = self.df_q[WEIGHT_COLUMN].to_numpy(dtype=np.float64, copy=False)
            return self._wp, self._wq

    def _base_envs(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Build and cache formula environments from identifier-shaped DataFrame columns."""
        self._validate_dataframes()
        with self._lock:
            if self._p_base_env is None:
                self._p_base_env = {
                    c: self.df_p[c].to_numpy(dtype=np.float64, copy=False)
                    for c in self.df_p.columns
                    if _IDENTIFIER_RE.match(c)
                }
            if self._q_base_env is None:
                self._q_base_env = {
                    c: self.df_q[c].to_numpy(dtype=np.float64, copy=False)
                    for c in self.df_q.columns
                    if _IDENTIFIER_RE.match(c)
                }
            return self._p_base_env, self._q_base_env

    def _is_direct_column(self, token: str) -> bool:
        """Return whether a token names a real column in both DataFrames."""
        return token in self.df_p.columns and token in self.df_q.columns

    def _series_1d(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        """Return 1D float64 arrays; existing columns (even with math symbols) take precedence."""
        self._validate_dataframes()
        is_direct = self._is_direct_column(token)
        with self._lock:
            if token in self._p_cols and token in self._q_cols:
                if not is_direct:
                    if token in self._p_lru_formulas:
                        self._p_lru_formulas.move_to_end(token)
                    if token in self._q_lru_formulas:
                        self._q_lru_formulas.move_to_end(token)
                return self._p_cols[token], self._q_cols[token]

        if is_direct:
            p_arr = self.df_p[token].to_numpy(dtype=np.float64, copy=False)
            q_arr = self.df_q[token].to_numpy(dtype=np.float64, copy=False)
        else:
            try:
                p_base, q_base = self._base_envs()
                p_arr = _evaluate_formula(token, len(self.df_p), p_base)
                q_arr = _evaluate_formula(token, len(self.df_q), q_base)
            except Exception as exc:
                _report_bad_input(
                    self.verbose,
                    f"Cannot resolve token {token!r} as existing column or formula: {exc}",
                    f"existing DataFrame column name or safe formula using {_ALLOWED_FORMULA_FUNCS} and +, -, *, /, //, **, %.",
                )
                raise

        with self._lock:
            self._store_col_locked(token, p_arr, is_direct, self._p_cols, self._p_lru_formulas)
            self._store_col_locked(token, q_arr, is_direct, self._q_cols, self._q_lru_formulas)
        return p_arr, q_arr

    def _raw_1d(self, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Resolve a 1D token and return its values and both weight arrays."""
        p, q = self._series_1d(col)
        wp, wq = self._weights()
        return p, q, wp, wq

    def bounds_1d(self, col: str) -> tuple[float, float]:
        """Return cached finite minimum and maximum bounds shared by P and Q."""
        with self._lock:
            cached = self._bounds_cache.get(col)
            if cached is not None:
                return cached
        p, q, _, _ = self._raw_1d(col)
        p_fin = p[np.isfinite(p)]
        q_fin = q[np.isfinite(q)]
        if p_fin.size == 0 or q_fin.size == 0:
            bounds = (0.0, 0.0)
        else:
            bounds = (min(float(np.min(p_fin)), float(np.min(q_fin))), max(float(np.max(p_fin)), float(np.max(q_fin))))
        with self._lock:
            self._bounds_cache[col] = bounds
        return bounds

    def sample_1d(
        self, col: str, cap: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically subsample positive-weight finite rows for a 1D metric."""
        key = (col, cap)
        with self._lock:
            cached = self._sample_1d_cache.get(key)
            if cached is not None:
                return cached

        p, q, wp, wq = self._raw_1d(col)
        mask_p = np.isfinite(p) & np.isfinite(wp) & (wp > 0.0)
        mask_q = np.isfinite(q) & np.isfinite(wq) & (wq > 0.0)
        p_v, wp_v = p[mask_p], wp[mask_p]
        q_v, wq_v = q[mask_q], wq[mask_q]

        if len(p_v) == 0 or len(q_v) == 0:
            empty = np.array([], dtype=np.float64)
            out = (empty, empty, empty, empty)
        else:
            n = min(len(p_v), len(q_v), cap)
            rng = _col_rng(DEFAULT_RANDOM_STATE, col)

            if len(p_v) > n:
                idx_p = rng.choice(len(p_v), size=n, replace=False)
                p_out, wp_out = p_v[idx_p], wp_v[idx_p]
            else:
                p_out, wp_out = p_v, wp_v

            if len(q_v) > n:
                idx_q = rng.choice(len(q_v), size=n, replace=False)
                q_out, wq_out = q_v[idx_q], wq_v[idx_q]
            else:
                q_out, wq_out = q_v, wq_v

            out = (p_out, q_out, wp_out, wq_out)

        with self._lock:
            self._sample_1d_cache[key] = out
        return out

    def sample_nd(
        self, combo: MetricKey, cap: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Select sample indices first so large DataFrames (e.g. 20M rows) never stack full N-D matrices."""
        key = (combo, cap)
        with self._lock:
            cached = self._sample_nd_cache.get(key)
            if cached is not None:
                return cached

        wp_all, wq_all = self._weights()
        n_p_total = len(self.df_p)
        n_q_total = len(self.df_q)
        rng = _combo_rng(DEFAULT_RANDOM_STATE, combo)

        valid_weight_p = np.flatnonzero(np.isfinite(wp_all) & (wp_all > 0.0))
        valid_weight_q = np.flatnonzero(np.isfinite(wq_all) & (wq_all > 0.0))
        n = min(len(valid_weight_p), len(valid_weight_q), cap)
        cand_p = (
            rng.choice(valid_weight_p, size=n, replace=False)
            if len(valid_weight_p) > n
            else valid_weight_p
        )
        cand_q = (
            rng.choice(valid_weight_q, size=n, replace=False)
            if len(valid_weight_q) > n
            else valid_weight_q
        )

        p_sampled_cols: list[np.ndarray] = []
        q_sampled_cols: list[np.ndarray] = []
        p_base, q_base = self._base_envs()

        for token in combo:
            with self._lock:
                in_cache = token in self._p_cols and token in self._q_cols
                p_cached = self._p_cols.get(token)
                q_cached = self._q_cols.get(token)
                if in_cache and token not in self.df_p.columns and token in self._p_lru_formulas:
                    self._p_lru_formulas.move_to_end(token)
                if in_cache and token not in self.df_q.columns and token in self._q_lru_formulas:
                    self._q_lru_formulas.move_to_end(token)
            if in_cache and p_cached is not None and q_cached is not None:
                p_sampled_cols.append(p_cached[cand_p])
                q_sampled_cols.append(q_cached[cand_q])
            elif self._is_direct_column(token):
                p_sampled_cols.append(self.df_p[token].to_numpy(dtype=np.float64, copy=False)[cand_p])
                q_sampled_cols.append(self.df_q[token].to_numpy(dtype=np.float64, copy=False)[cand_q])
            else:
                p_sampled_cols.append(_evaluate_formula(token, n_p_total, p_base, indices=cand_p))
                q_sampled_cols.append(_evaluate_formula(token, n_q_total, q_base, indices=cand_q))

        X_cand = np.column_stack(p_sampled_cols)
        Y_cand = np.column_stack(q_sampled_cols)
        wp_cand = wp_all[cand_p]
        wq_cand = wq_all[cand_q]

        valid_x = np.all(np.isfinite(X_cand), axis=1) & np.isfinite(wp_cand) & (wp_cand > 0.0)
        valid_y = np.all(np.isfinite(Y_cand), axis=1) & np.isfinite(wq_cand) & (wq_cand > 0.0)

        out = (X_cand[valid_x], Y_cand[valid_y], wp_cand[valid_x], wq_cand[valid_y])
        with self._lock:
            self._sample_nd_cache[key] = out
        return out

    def _standardize_pair(
        self, combo: MetricKey, X: np.ndarray, Y: np.ndarray, wx: np.ndarray, wy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit a pooled weighted scaler and apply it to P and Q."""
        combined = np.vstack([X, Y])
        w_combined = np.concatenate([wx, wy])
        mean, std = _fit_weighted_scaler(combined, w_combined)
        return _apply_weighted_scaler(X, mean, std), _apply_weighted_scaler(Y, mean, std)

    def standardized_nd(
        self, combo: MetricKey, cap: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return a cached, deterministically sampled and weighted-standardized pair."""
        key = (combo, cap)
        with self._lock:
            cached = self._std_nd_cache.get(key)
            if cached is not None:
                return cached

        X, Y, wp, wq = self.sample_nd(combo, cap)
        if len(X) == 0 or len(Y) == 0:
            out = (X, Y, wp, wq)
        else:
            X_std, Y_std = self._standardize_pair(combo, X, Y, wp, wq)
            out = (X_std, Y_std, wp, wq)

        with self._lock:
            self._std_nd_cache[key] = out
        return out

    def get_or_compute_scalar(self, cache_key: tuple[object, ...], fn: Callable[[], float]) -> float:
        """Return a cached scalar or compute and cache it using ``fn``."""
        with self._lock:
            if cache_key in self._scalar_cache:
                return self._scalar_cache[cache_key]
        val = fn()
        with self._lock:
            self._scalar_cache[cache_key] = val
        return val


@dataclass
class _BatchEvalCache(_EvalCache):
    """Extends _EvalCache to share cached arrays, bounds, and scalar metrics across a batch."""

    def preload_combinations(self, combos: Iterable[MetricKey]) -> None:
        """Resolve weights, formula environments, and univariate arrays before a batch."""
        self._weights()
        self._base_envs()
        for combo in combos:
            if len(combo) == 1:
                self._series_1d(combo[0])
                self.bounds_1d(combo[0])


@dataclass
class _SharedRefPivotCache(_BatchEvalCache):
    """Caches reference DataFrame arrays, bounds, and scale once for consistent pivot comparisons."""

    ref_df: pd.DataFrame | None = field(default=None, repr=False)
    pivot_is_q: bool = True
    _ref_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    ref_cols: dict[str, np.ndarray] = field(default_factory=dict)
    ref_lru_formulas: OrderedDict[str, None] = field(default_factory=OrderedDict, repr=False)
    ref_base_env: dict[str, np.ndarray] | None = field(default=None, init=False)
    ref_w: np.ndarray | None = field(default=None, init=False)
    ref_bounds_cache: dict[str, tuple[float, float]] = field(default_factory=dict)
    ref_scaler_cache: dict[tuple[MetricKey, int], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )

    def clear_pivot_only(self) -> None:
        """Clear per-pivot cached state without touching shared reference caches."""
        with self._lock:
            if self.pivot_is_q:
                self._q_cols.clear()
                self._q_lru_formulas.clear()
                self._q_base_env = None
                self._wq = None
            else:
                self._p_cols.clear()
                self._p_lru_formulas.clear()
                self._p_base_env = None
                self._wp = None
            self._sample_1d_cache.clear()
            self._sample_nd_cache.clear()
            self._std_nd_cache.clear()
            self._bounds_cache.clear()
            self._scalar_cache.clear()

    def bind_reference(self, df_ref: pd.DataFrame | None = None) -> None:
        """Bind and cache reference columns, weights, formula environment, and empty derived caches."""
        target_ref = self.ref_df if df_ref is None else df_ref
        if not isinstance(target_ref, pd.DataFrame) or len(target_ref) == 0:
            raise ValueError("reference_df must be a non-empty pandas.DataFrame.")
        if WEIGHT_COLUMN not in target_ref.columns:
            raise KeyError(f"Missing required weight column {WEIGHT_COLUMN!r} in reference_df.")
        with self._ref_lock:
            self.ref_df = target_ref
            self.ref_w = target_ref[WEIGHT_COLUMN].to_numpy(dtype=np.float64, copy=False)
            self.ref_base_env = {
                c: target_ref[c].to_numpy(dtype=np.float64, copy=False)
                for c in target_ref.columns
                if _IDENTIFIER_RE.match(c)
            }
            self.ref_cols.clear()
            self.ref_lru_formulas.clear()
            self.ref_bounds_cache.clear()
            self.ref_scaler_cache.clear()

    def _ref_series_1d(self, token: str) -> np.ndarray:
        """Resolve and cache one reference column or formula as a 1D array."""
        with self._ref_lock:
            if self.ref_w is None or self.ref_base_env is None:
                need_bind = True
            else:
                need_bind = False
                if token in self.ref_cols:
                    if token not in self.ref_df.columns and token in self.ref_lru_formulas:  # type: ignore[operator]
                        self.ref_lru_formulas.move_to_end(token)
                    return self.ref_cols[token]
            ref_df = self.ref_df
            ref_base_env = self.ref_base_env
        if need_bind:
            self.bind_reference()
            return self._ref_series_1d(token)
        assert ref_df is not None and ref_base_env is not None
        is_direct = token in ref_df.columns
        if is_direct:
            arr = ref_df[token].to_numpy(dtype=np.float64, copy=False)
        else:
            arr = _evaluate_formula(token, len(ref_df), ref_base_env)
        with self._ref_lock:
            self._store_col_locked(token, arr, is_direct, self.ref_cols, self.ref_lru_formulas)
        return arr

    def _ref_bounds_1d(self, col: str) -> tuple[float, float]:
        """Return cached finite bounds for a reference 1D column or formula."""
        with self._ref_lock:
            if col in self.ref_bounds_cache:
                return self.ref_bounds_cache[col]
        arr = self._ref_series_1d(col)
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            bounds = (0.0, 0.0)
        else:
            bounds = (float(np.min(fin)), float(np.max(fin)))
        with self._ref_lock:
            self.ref_bounds_cache[col] = bounds
        return bounds

    def _ref_scaler_nd(self, combo: MetricKey, cap: int) -> tuple[np.ndarray, np.ndarray]:
        """Fit and cache a weighted reference-only multivariate scaler for one sample size."""
        key = (combo, cap)
        with self._ref_lock:
            cached = self.ref_scaler_cache.get(key)
            if cached is not None:
                return cached
            ref_df = self.ref_df
            ref_w = self.ref_w
            ref_base_env = self.ref_base_env
            ref_cols_snapshot = dict(self.ref_cols)
        if ref_df is None or ref_w is None or ref_base_env is None:
            self.bind_reference()
            return self._ref_scaler_nd(combo, cap)

        n_ref = len(ref_df)
        rng = _combo_rng(DEFAULT_RANDOM_STATE, combo)
        valid_weight_rows = np.flatnonzero(np.isfinite(ref_w) & (ref_w > 0.0))
        n = min(len(valid_weight_rows), cap)
        cand = (
            rng.choice(valid_weight_rows, size=n, replace=False)
            if len(valid_weight_rows) > n
            else valid_weight_rows
        )
        cols = []
        for token in combo:
            if token in ref_cols_snapshot:
                cols.append(ref_cols_snapshot[token][cand])
            elif token in ref_df.columns:
                cols.append(ref_df[token].to_numpy(dtype=np.float64, copy=False)[cand])
            else:
                cols.append(_evaluate_formula(token, n_ref, ref_base_env, indices=cand))
        X_ref = np.column_stack(cols)
        w_ref = ref_w[cand]
        mask = np.all(np.isfinite(X_ref), axis=1) & np.isfinite(w_ref) & (w_ref > 0.0)
        if np.any(mask):
            mean, std = _fit_weighted_scaler(X_ref[mask], w_ref[mask])
        else:
            mean = np.zeros(len(combo), dtype=np.float64)
            std = np.ones(len(combo), dtype=np.float64)
        with self._ref_lock:
            self.ref_scaler_cache[key] = (mean, std)
        return mean, std

    def bounds_1d(self, col: str) -> tuple[float, float]:
        """Anchor 1D bounds to reference_df so bin grids remain consistent across pivots."""
        ref_lo, ref_hi = self._ref_bounds_1d(col)
        if ref_lo < ref_hi:
            return ref_lo, ref_hi
        return super().bounds_1d(col)

    def _standardize_pair(
        self, combo: MetricKey, X: np.ndarray, Y: np.ndarray, wx: np.ndarray, wy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply reference-anchored standardization so all pivots share a common coordinate scale."""
        cap = max(len(X), len(Y), 1)
        with self._ref_lock:
            fitted_keys = [k for k in self.ref_scaler_cache if k[0] == combo]
            if fitted_keys:
                best_key = min(fitted_keys, key=lambda k: abs(k[1] - cap))
                mean, std = self.ref_scaler_cache[best_key]
            else:
                mean, std = _fit_weighted_scaler(np.vstack([X, Y]), np.concatenate([wx, wy]))
        return _apply_weighted_scaler(X, mean, std), _apply_weighted_scaler(Y, mean, std)

    def for_pivot(self, df_pivot: pd.DataFrame) -> "_SharedRefPivotCache":
        """Create a comparison view pairing each pivot DataFrame with the shared reference."""
        with self._ref_lock:
            ref_df = self.ref_df
            ref_w = self.ref_w
            ref_base_env = self.ref_base_env
            ref_cols = self.ref_cols
            ref_lru = self.ref_lru_formulas
            ref_bounds_cache = self.ref_bounds_cache
            ref_scaler_cache = self.ref_scaler_cache
            ref_lock = self._ref_lock
        if ref_df is None or ref_w is None or ref_base_env is None:
            self.bind_reference()
            return self.for_pivot(df_pivot)
        if not isinstance(df_pivot, pd.DataFrame) or len(df_pivot) == 0:
            raise ValueError("Each pivot DataFrame must be non-empty.")
        if WEIGHT_COLUMN not in df_pivot.columns:
            raise KeyError(f"Missing required weight column {WEIGHT_COLUMN!r} in pivot DataFrame.")

        piv_w = df_pivot[WEIGHT_COLUMN].to_numpy(dtype=np.float64, copy=False)
        piv_base = {
            c: df_pivot[c].to_numpy(dtype=np.float64, copy=False)
            for c in df_pivot.columns
            if _IDENTIFIER_RE.match(c)
        }

        if self.pivot_is_q:
            view = _SharedRefPivotCache(
                df_p=ref_df,
                df_q=df_pivot,
                verbose=self.verbose,
                _lock=ref_lock,
                _p_cols=ref_cols,
                _q_cols={},
                _p_lru_formulas=ref_lru,
                _q_lru_formulas=OrderedDict(),
                ref_df=ref_df,
                pivot_is_q=True,
                _ref_lock=ref_lock,
                ref_cols=ref_cols,
                ref_lru_formulas=ref_lru,
                ref_bounds_cache=ref_bounds_cache,
                ref_scaler_cache=ref_scaler_cache,
            )
            view._p_base_env = ref_base_env
            view._q_base_env = piv_base
            view._wp = ref_w
            view._wq = piv_w
        else:
            view = _SharedRefPivotCache(
                df_p=df_pivot,
                df_q=ref_df,
                verbose=self.verbose,
                _lock=ref_lock,
                _p_cols={},
                _q_cols=ref_cols,
                _p_lru_formulas=OrderedDict(),
                _q_lru_formulas=ref_lru,
                ref_df=ref_df,
                pivot_is_q=False,
                _ref_lock=ref_lock,
                ref_cols=ref_cols,
                ref_lru_formulas=ref_lru,
                ref_bounds_cache=ref_bounds_cache,
                ref_scaler_cache=ref_scaler_cache,
            )
            view._p_base_env = piv_base
            view._q_base_env = ref_base_env
            view._wp = piv_w
            view._wq = ref_w

        view.ref_base_env = ref_base_env
        view.ref_w = ref_w
        return view


def _dist_sq(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute a numerically clipped pairwise squared-Euclidean distance matrix."""
    aa = np.sum(A**2, axis=1, keepdims=True)
    bb = np.sum(B**2, axis=1, keepdims=True)
    return np.clip(aa + bb.T - 2.0 * (A @ B.T), 0.0, None)


def _weighted_off_diag_mean(mat: np.ndarray, w: np.ndarray) -> float:
    """Return the normalized weighted mean of a matrix's off-diagonal entries."""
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
    """Return the cross-distribution weighted mean of a pairwise matrix."""
    wx_norm = _normalize_weights(wx)
    wy_norm = _normalize_weights(wy)
    return float(np.sum(np.outer(wx_norm, wy_norm) * mat))


def _weighted_nd_wasserstein(
    X: np.ndarray,
    Y: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
) -> float:
    """Compute exact weighted Euclidean 1-Wasserstein distance for empirical measures."""
    wx_norm = _normalize_weights(wx)
    wy_norm = _normalize_weights(wy)
    n_x = len(X)
    n_y = len(Y)
    if n_x == 0 or n_y == 0:
        return 0.0

    with _ND_WASSERSTEIN_SEMAPHORE:
        costs = cdist(X, Y, metric="euclidean")
        n_transport_vars = n_x * n_y
        variable_ids = np.arange(n_transport_vars, dtype=np.int64)
        row_supply = variable_ids // n_y
        row_demand = n_x + (variable_ids % n_y)

        row_ids = np.concatenate((row_supply, row_demand))
        col_ids = np.concatenate((variable_ids, variable_ids))
        constraint_matrix = coo_matrix(
            (
                np.ones(2 * n_transport_vars, dtype=np.float64),
                (row_ids, col_ids),
            ),
            shape=(n_x + n_y, n_transport_vars),
        ).tocsr()

        result = linprog(
            costs.ravel(order="C"),
            A_eq=constraint_matrix,
            b_eq=np.concatenate((wx_norm, wy_norm)),
            bounds=(0.0, None),
            method="highs",
        )
    if not result.success:
        raise RuntimeError(f"Weighted multivariate Wasserstein optimization failed: {result.message}")
    return float(max(0.0, result.fun))


def _weighted_ks_stat(p: np.ndarray, wp: np.ndarray, q: np.ndarray, wq: np.ndarray) -> float:
    """Compute the weighted two-sample KS statistic, ``sup_x |F_P(x)-F_Q(x)|``."""
    if len(p) == 0 or len(q) == 0:
        return 1.0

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
    """Bin two weighted samples on shared edges and return epsilon-smoothed probabilities."""
    p_prob = np.histogram(p, bins=edges, weights=wp)[0].astype(np.float64) + eps
    q_prob = np.histogram(q, bins=edges, weights=wq)[0].astype(np.float64) + eps
    return p_prob / np.sum(p_prob), q_prob / np.sum(q_prob)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Interpolate weighted sample quantiles, treating quantiles as percentages."""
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
    """Build sample-weighted quantile edges with a small padded outer range."""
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
    """Bin standardized multivariate samples into a sparse shared grid of occupied cells."""
    n_dims = X.shape[1]
    axis_indices_x: list[np.ndarray] = []
    axis_indices_y: list[np.ndarray] = []

    for d in range(n_dims):
        xd = X[:, d]
        yd = Y[:, d]
        lo = min(float(np.min(xd)), float(np.min(yd)))
        hi = max(float(np.max(xd)), float(np.max(yd)))
        if lo == hi:
            axis_indices_x.append(np.zeros(len(xd), dtype=np.intp))
            axis_indices_y.append(np.zeros(len(yd), dtype=np.intp))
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

    ix_x = np.column_stack(axis_indices_x)
    ix_y = np.column_stack(axis_indices_y)
    all_cells = np.vstack([ix_x, ix_y])
    _, inverse = np.unique(all_cells, axis=0, return_inverse=True)
    n_x = len(ix_x)
    cell_x = inverse[:n_x]
    cell_y = inverse[n_x:]
    n_active = int(np.max(inverse)) + 1
    p_mass = np.bincount(cell_x, weights=wx, minlength=n_active).astype(np.float64)
    q_mass = np.bincount(cell_y, weights=wy, minlength=n_active).astype(np.float64)

    p_prob = p_mass + eps
    q_prob = q_mass + eps
    return p_prob / np.sum(p_prob), q_prob / np.sum(q_prob)


def _evaluate_combos_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    eval_combo_fn: Callable[[_EvalCache, MetricKey], MetricScore],
    metric_name: str,
    verbose: bool = False,
) -> MetricResult:
    """Evaluate each combination once, reporting progress when requested."""
    results: MetricResult = {}
    for combo_index, combo in enumerate(combos, start=1):
        _log_comparison_progress(
            verbose,
            f"{metric_name}: comparing combination {combo_index}/{len(combos)} "
            f"{combo!r}.",
        )
        results[combo] = eval_combo_fn(cache, combo)
    return results


# Unified Metrics
# ---------------

def _ks_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run weighted KS across univariate keys using a shared evaluation cache."""
    cap = _scale_linear(BASE_CAP_KS, scaling_factor, min_val=500, max_val=200_000, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        if len(combo) != 1:
            msg = f"kolmogorov_smirnov_test only supports 1-column combinations, got {combo!r}."
            _report_bad_input(verbose, msg, "single-element combinations like ('ekin',) or ['x*z'].")
            raise ValueError(msg)
        col = combo[0]

        def _compute_raw() -> float:
            p, q, wp, wq = c.sample_1d(col, cap)
            return _weighted_ks_stat(p, wp, q, wq)

        raw = c.get_or_compute_scalar(("ks", col, cap), _compute_raw)
        return _make_metric_score(raw, bounded_max=1.0)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "kolmogorov_smirnov_test", verbose
    )


def kolmogorov_smirnov_test(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute a weighted two-sample Kolmogorov-Smirnov statistic (raw and [0, 1])."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _ks_with_cache(cache, combos, scaling_factor, verbose=verbose)


def _wasserstein_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run 1D or standardized-ND weighted Wasserstein computations through a cache."""
    cap_1d = _scale_linear(BASE_CAP_W1_1D, scaling_factor, min_val=500, max_val=150_000, verbose=verbose)
    cap_nd = _scale_linear(BASE_CAP_W1_ND, scaling_factor, min_val=100, max_val=800, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        if len(combo) == 1:
            col = combo[0]

            def _compute_1d() -> float:
                p, q, wp, wq = c.sample_1d(col, cap_1d)
                if len(p) == 0 or len(q) == 0:
                    return 0.0
                return float(_scipy_wasserstein(p, q, u_weights=wp, v_weights=wq))

            raw = c.get_or_compute_scalar(("w1_1d", col, cap_1d), _compute_1d)
            return _make_metric_score(raw)

        def _compute_nd() -> float:
            X, Y, wp, wq = c.standardized_nd(combo, cap_nd)
            if len(X) == 0 or len(Y) == 0:
                return 0.0
            return _weighted_nd_wasserstein(X, Y, wp, wq)

        raw = c.get_or_compute_scalar(("w1_nd", combo, cap_nd), _compute_nd)
        return _make_metric_score(raw)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "wasserstein_distance", verbose
    )


def wasserstein_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute a weighted first-Wasserstein distance (raw and [0, 1] via 1 - exp(-raw))."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _wasserstein_with_cache(cache, combos, scaling_factor, verbose=verbose)


def _psi_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run weighted 1D or multidimensional PSI calculations through a cache."""
    n_bins_1d = _scale_linear(DEFAULT_BINS, scaling_factor, min_val=10, max_val=200, verbose=verbose)
    cap_nd = _scale_linear(BASE_CAP_GRID_ND, scaling_factor, min_val=500, max_val=30_000, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        if len(combo) == 1:
            col = combo[0]

            def _compute_1d() -> float:
                p, q, wp, wq = c._raw_1d(col)
                mask_p = np.isfinite(p) & np.isfinite(wp) & (wp > 0.0)
                mask_q = np.isfinite(q) & np.isfinite(wq) & (wq > 0.0)
                p_v, wp_v = p[mask_p], wp[mask_p]
                q_v, wq_v = q[mask_q], wq[mask_q]
                if len(p_v) == 0 or len(q_v) == 0:
                    return 0.0
                lo, hi = c.bounds_1d(col)
                if lo == hi:
                    return 0.0
                edges = _psi_edges(p_v, wp_v, lo, hi, n_bins_1d)
                p_prob, q_prob = _hist_probs(p_v, q_v, wp_v, wq_v, edges, DEFAULT_EPS)
                return float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))

            raw = c.get_or_compute_scalar(("psi_1d", col, n_bins_1d), _compute_1d)
            return _make_metric_score(raw)

        bins_nd = _nd_bins_per_axis(DEFAULT_BINS, len(combo), scaling_factor)

        def _compute_nd() -> float:
            X, Y, wp, wq = c.standardized_nd(combo, cap_nd)
            if len(X) == 0 or len(Y) == 0:
                return 0.0
            p_prob, q_prob = _grid_probs_nd(
                X, Y, wp, wq, bins_nd, DEFAULT_EPS, use_quantiles_for_x=True
            )
            return float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))

        raw = c.get_or_compute_scalar(("psi_nd", combo, cap_nd, bins_nd), _compute_nd)
        return _make_metric_score(raw)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "population_stability_index", verbose
    )


def population_stability_index(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute weighted Population Stability Index (raw and [0, 1] via 1 - exp(-PSI))."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _psi_with_cache(cache, combos, scaling_factor, verbose=verbose)


def _div_or_dist_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    metric: str,
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run KL divergence or Jensen-Shannon distance through shared histograms and caches."""
    if metric not in ("kl", "js"):
        msg = f"Unsupported metric {metric!r}."
        _report_bad_input(verbose, msg, "'kl' or 'js'.")
        raise ValueError(msg)

    n_bins_1d = _scale_linear(DEFAULT_BINS, scaling_factor, min_val=10, max_val=200, verbose=verbose)
    cap_nd = _scale_linear(BASE_CAP_GRID_ND, scaling_factor, min_val=500, max_val=30_000, verbose=verbose)
    fn = entropy if metric == "kl" else jensenshannon
    bounded_max = 1.0 if metric == "js" else None

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        if len(combo) == 1:
            col = combo[0]

            def _compute_1d() -> float:
                p, q, wp, wq = c._raw_1d(col)
                mask_p = np.isfinite(p) & np.isfinite(wp) & (wp > 0.0)
                mask_q = np.isfinite(q) & np.isfinite(wq) & (wq > 0.0)
                p_v, wp_v = p[mask_p], wp[mask_p]
                q_v, wq_v = q[mask_q], wq[mask_q]
                if len(p_v) == 0 or len(q_v) == 0:
                    return 0.0
                lo, hi = c.bounds_1d(col)
                if lo == hi:
                    return 0.0
                p_prob, q_prob = _hist_probs(
                    p_v, q_v, wp_v, wq_v, np.linspace(lo, hi, n_bins_1d + 1), DEFAULT_EPS
                )
                return float(fn(p_prob, q_prob))

            raw = c.get_or_compute_scalar((f"{metric}_1d", col, n_bins_1d), _compute_1d)
            return _make_metric_score(raw, bounded_max=bounded_max)

        bins_nd = _nd_bins_per_axis(DEFAULT_BINS, len(combo), scaling_factor)

        def _compute_nd() -> float:
            X, Y, wp, wq = c.standardized_nd(combo, cap_nd)
            if len(X) == 0 or len(Y) == 0:
                return 0.0
            p_prob, q_prob = _grid_probs_nd(
                X, Y, wp, wq, bins_nd, DEFAULT_EPS, use_quantiles_for_x=False
            )
            return float(fn(p_prob, q_prob))

        raw = c.get_or_compute_scalar((f"{metric}_nd", combo, cap_nd, bins_nd), _compute_nd)
        return _make_metric_score(raw, bounded_max=bounded_max)

    metric_name = "kl_divergence" if metric == "kl" else "js_distance"
    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, metric_name, verbose
    )


def kl_divergence(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute weighted KL divergence ``D_KL(P || Q)`` (raw and [0, 1] via 1 - exp(-D_KL))."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _div_or_dist_with_cache(cache, combos, "kl", scaling_factor, verbose=verbose)


def js_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute weighted Jensen-Shannon distance (raw and [0, 1])."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _div_or_dist_with_cache(cache, combos, "js", scaling_factor, verbose=verbose)


def _energy_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run weighted standardized-ND energy distance computations through a cache."""
    cap = _scale_linear(BASE_CAP_PAIRWISE_ND, scaling_factor, min_val=150, max_val=4_000, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        def _compute_raw() -> float:
            X, Y, wp, wq = c.standardized_nd(combo, cap)
            if len(X) == 0 or len(Y) == 0:
                return 0.0
            d_xy = np.sqrt(_dist_sq(X, Y))
            d_xx = np.sqrt(_dist_sq(X, X))
            d_yy = np.sqrt(_dist_sq(Y, Y))
            return float(
                2.0 * _weighted_pair_mean(d_xy, wp, wq)
                - _weighted_off_diag_mean(d_xx, wp)
                - _weighted_off_diag_mean(d_yy, wq)
            )

        raw = c.get_or_compute_scalar(("energy", combo, cap), _compute_raw)
        return _make_metric_score(raw)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "energy_distance", verbose
    )


def energy_distance(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute a weighted scale-invariant energy distance (raw and [0, 1])."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _energy_with_cache(cache, combos, scaling_factor, verbose=verbose)


def _mmd_squared_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run weighted standardized-ND RBF MMD computations through a cache."""
    cap = _scale_linear(BASE_CAP_PAIRWISE_ND, scaling_factor, min_val=150, max_val=4_000, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        def _compute_raw() -> float:
            X, Y, wp, wq = c.standardized_nd(combo, cap)
            if len(X) == 0 or len(Y) == 0:
                return 0.0
            pool = np.vstack([X, Y])
            pos = _dist_sq(pool, pool)
            pos = pos[pos > 0.0]
            med_dist = float(np.median(np.sqrt(pos))) if pos.size > 0 else 0.0
            gamma = 1.0 / (2.0 * med_dist**2) if med_dist > 0.0 else 1.0
            k_xx = np.exp(-gamma * _dist_sq(X, X))
            k_yy = np.exp(-gamma * _dist_sq(Y, Y))
            k_xy = np.exp(-gamma * _dist_sq(X, Y))
            return float(
                _weighted_off_diag_mean(k_xx, wp)
                + _weighted_off_diag_mean(k_yy, wq)
                - 2.0 * _weighted_pair_mean(k_xy, wp, wq)
            )

        raw = c.get_or_compute_scalar(("mmd2", combo, cap), _compute_raw)
        return _make_metric_score(raw)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "mmd_squared", verbose
    )


def mmd_squared(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Compute weighted squared maximum mean discrepancy with an RBF kernel (raw and [0, 1])."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _mmd_squared_with_cache(cache, combos, scaling_factor, verbose=verbose)


def _c2st_with_cache(
    cache: _EvalCache,
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool = False,
) -> MetricResult:
    """Run weighted cross-validation C2ST classification for each combination."""
    cap = _scale_linear(BASE_CAP_C2ST, scaling_factor, min_val=400, max_val=30_000, verbose=verbose)
    n_trees = _scale_linear(BASE_TREES_C2ST, scaling_factor, min_val=5, max_val=120, verbose=verbose)

    def _eval_combo(c: _EvalCache, combo: MetricKey) -> MetricScore:
        def _compute_acc() -> float:
            X_p, X_q, wp, wq = c.sample_nd(combo, cap)
            if len(X_p) == 0 or len(X_q) == 0:
                return 0.5
            X = np.vstack([X_p, X_q])
            y = np.concatenate([np.zeros(len(X_p), dtype=int), np.ones(len(X_q), dtype=int)])
            w = np.concatenate([np.maximum(0.0, wp), np.maximum(0.0, wq)])
            min_class_count = int(np.min(np.bincount(y)))
            n_splits = min(5, min_class_count)
            if n_splits < 2:
                return 0.5

            cv = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=DEFAULT_RANDOM_STATE
            )
            fold_scores: list[float] = []
            for train_idx, val_idx in cv.split(X, y):
                mean, std = _fit_weighted_scaler(X[train_idx], w[train_idx])
                X_train_scaled = _apply_weighted_scaler(X[train_idx], mean, std)
                X_val_scaled = _apply_weighted_scaler(X[val_idx], mean, std)

                clf = RandomForestClassifier(
                    n_estimators=n_trees,
                    max_depth=8,
                    n_jobs=1,
                    random_state=DEFAULT_RANDOM_STATE,
                )
                clf.fit(X_train_scaled, y[train_idx], sample_weight=w[train_idx])
                preds = clf.predict(X_val_scaled)
                w_val = w[val_idx]
                w_sum = float(np.sum(w_val))
                if w_sum > 0.0:
                    fold_scores.append(float(np.sum(w_val * (preds == y[val_idx])) / w_sum))
                else:
                    fold_scores.append(float(np.mean(preds == y[val_idx])))

            return float(np.mean(fold_scores)) if fold_scores else 0.5

        acc = _clamp_01(c.get_or_compute_scalar(("c2st_acc", combo, cap, n_trees), _compute_acc))
        norm01 = _clamp_01(2.0 * abs(acc - 0.5))
        return MetricScore(raw=acc, norm01=norm01)

    return _evaluate_combos_with_cache(
        cache, combos, _eval_combo, "c2st", verbose
    )


def c2st(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> MetricResult:
    """Weighted stratified k-fold CV Random Forest score (raw CV accuracy and [0, 1] dissimilarity)."""
    combos = _normalize_combinations(columns, verbose=verbose)
    cache = _EvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    return _c2st_with_cache(cache, combos, scaling_factor, verbose=verbose)


_MetricRunnerFn = Callable[[_EvalCache, list[MetricKey], float, bool], MetricResult]


ALL_METRICS: dict[str, _MetricRunnerFn] = {
    "kolmogorov_smirnov_test": _ks_with_cache,
    "wasserstein_distance": _wasserstein_with_cache,
    "population_stability_index": _psi_with_cache,
    "kl_divergence": lambda c, combos, sf, v: _div_or_dist_with_cache(c, combos, "kl", sf, verbose=v),
    "js_distance": lambda c, combos, sf, v: _div_or_dist_with_cache(c, combos, "js", sf, verbose=v),
    "energy_distance": _energy_with_cache,
    "mmd_squared": _mmd_squared_with_cache,
    "c2st": _c2st_with_cache,
}


def evaluate_all_metrics(
    df_p: pd.DataFrame,
    df_q: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    metrics: Iterable[str] | str | None = None,
    scaling_factor: float = 1.0,
    verbose: bool = False,
) -> dict[str, MetricResult]:
    """Evaluate selected metrics across all keys using one shared cache."""
    combos = _normalize_combinations(columns, verbose=verbose)
    selected_names = _normalize_metric_names(metrics, verbose=verbose)

    cache = _BatchEvalCache(df_p=df_p, df_q=df_q, verbose=verbose)
    outputs: dict[str, MetricResult] = {}
    cache.preload_combinations(combos)
    for name in selected_names:
        runner = ALL_METRICS[name]
        if name == "kolmogorov_smirnov_test":
            single_only = [combo for combo in combos if len(combo) == 1]
            outputs[name] = runner(cache, single_only, scaling_factor, verbose)
        else:
            outputs[name] = runner(cache, combos, scaling_factor, verbose)
    return outputs


def combine_super_outputs(
    super_outputs: Sequence[dict[str, MetricResult]],
    verbose: bool = False,
) -> MetricSeriesMap:
    """Align multiple ``evaluate_all_metrics`` result dictionaries by metric and key.

    For each metric and column combination key, returns a ``MetricSeries`` with
    ``raw`` and ``norm01`` 1D float64 arrays where element ``i`` corresponds to
    ``super_outputs[i]``. Missing metric/key entries become ``NaN``.
    """
    allowed_hint = (
        "non-empty sequence of evaluate_all_metrics outputs "
        "(dict[str, dict[tuple[str, ...], MetricScore]])."
    )
    try:
        if (
            not isinstance(super_outputs, Sequence)
            or isinstance(super_outputs, (str, bytes))
            or len(super_outputs) == 0
        ):
            raise ValueError("super_outputs must be a non-empty sequence of metric result dicts.")

        n_pairs = len(super_outputs)

        metric_names: list[str] = []
        seen_metrics: set[str] = set()
        combos_by_metric: dict[str, list[MetricKey]] = {}
        seen_combos_by_metric: dict[str, set[MetricKey]] = {}

        for pair_pos, out in enumerate(super_outputs):
            if not isinstance(out, dict):
                raise ValueError(f"super_outputs[{pair_pos}] must be a dict, got {type(out).__name__}.")
            for m_name, combo_map in out.items():
                if not isinstance(m_name, str) or not isinstance(combo_map, dict):
                    raise ValueError(f"Invalid metric entry {m_name!r} in super_outputs[{pair_pos}].")
                if m_name not in seen_metrics:
                    seen_metrics.add(m_name)
                    metric_names.append(m_name)
                    combos_by_metric[m_name] = []
                    seen_combos_by_metric[m_name] = set()
                for combo in combo_map.keys():
                    if not isinstance(combo, tuple) or not all(isinstance(c, str) for c in combo):
                        raise ValueError(f"Combination key must be tuple[str, ...], got {combo!r}.")
                    if combo not in seen_combos_by_metric[m_name]:
                        seen_combos_by_metric[m_name].add(combo)
                        combos_by_metric[m_name].append(combo)

        interlaced: MetricSeriesMap = {}
        for m_name in metric_names:
            interlaced[m_name] = {}
            for combo in combos_by_metric[m_name]:
                raw_vals = np.full(n_pairs, np.nan, dtype=np.float64)
                norm_vals = np.full(n_pairs, np.nan, dtype=np.float64)
                for i, out in enumerate(super_outputs):
                    combo_map = out.get(m_name)
                    if combo_map is not None and combo in combo_map:
                        entry = combo_map[combo]
                        if isinstance(entry, MetricScore):
                            raw_vals[i] = float(entry.raw)
                            norm_vals[i] = float(entry.norm01)
                        elif isinstance(entry, Mapping):
                            raw_vals[i] = float(entry.get("raw", np.nan))
                            norm_vals[i] = float(entry.get("norm01", np.nan))
                        elif entry is not None:
                            raw_vals[i] = float(entry)
                interlaced[m_name][combo] = MetricSeries(raw=raw_vals, norm01=norm_vals)

        return interlaced
    except Exception as exc:
        _report_bad_input(verbose, str(exc), allowed_hint)
        raise


def series_to_dataframe(
    series_map: Mapping[str, Mapping[MetricKey, MetricSeries]],
    pivot_index: Sequence[object] | pd.Index | None = None,
    index_name: str = "pivot",
    column_sep: str = " | ",
) -> pd.DataFrame:
    """Flatten aligned ``MetricSeries`` outputs into a tidy or wide-ready DataFrame.

    Returns a DataFrame indexed by pivot position/labels with columns
    ``metric``, ``columns``, ``raw``, and ``norm01``.
    """
    frames: list[pd.DataFrame] = []
    for metric_name, combo_map in series_map.items():
        for combo, m_series in combo_map.items():
            sub = m_series.to_dataframe(pivot_index=pivot_index, index_name=index_name)
            sub.insert(0, "columns", column_sep.join(combo))
            sub.insert(0, "metric", metric_name)
            frames.append(sub)
    if not frames:
        idx = (
            pd.Index(pivot_index, name=index_name)
            if pivot_index is not None
            else pd.RangeIndex(start=0, stop=0, step=1, name=index_name)
        )
        return pd.DataFrame(columns=["metric", "columns", "raw", "norm01"], index=idx)
    return pd.concat(frames, axis=0)


def _target_combos_for_pivot(
    metric_name: str,
    combos: Sequence[MetricKey],
    pivot_metadata: Mapping[str, object],
    metadata_fields: Sequence[str],
    existing_csv_keys: set[tuple[str, ...]] | None,
) -> list[MetricKey]:
    """Filter candidate combinations for a metric and skip keys already present in CSV."""
    target_combos = (
        [combo for combo in combos if len(combo) == 1]
        if metric_name == "kolmogorov_smirnov_test"
        else list(combos)
    )
    if existing_csv_keys is not None:
        target_combos = [
            combo
            for combo in target_combos
            if _comparison_csv_key(pivot_metadata, metadata_fields, metric_name, combo)
            not in existing_csv_keys
        ]
    return target_combos


def _evaluate_single_pivot(
    pivot_index: int,
    piv_df: pd.DataFrame,
    pivot_metadata: dict[str, object],
    shared_cache: _SharedRefPivotCache,
    selected_names: list[str],
    combos: list[MetricKey],
    scaling_factor: float,
    verbose: bool,
    csv_writer: csv.DictWriter | None,
    csv_file: object,
    metadata_fields: list[str],
    existing_csv_keys: set[tuple[str, ...]],
    io_lock: threading.Lock,
) -> dict[str, MetricResult]:
    """Evaluate all requested metrics for a single pivot and release per-pivot caches."""
    _log_comparison_progress(
        verbose,
        f"Pivot {pivot_index}: comparing {len(piv_df)} rows against the reference.",
        lock=io_lock,
    )
    view_cache = shared_cache.for_pivot(piv_df)
    try:
        target_combos_by_metric: dict[str, list[MetricKey]] = {}
        pivot_combos: list[MetricKey] = []
        seen_pivot_combos: set[MetricKey] = set()

        with io_lock:
            keys_snapshot = existing_csv_keys if csv_writer is not None else None
            for name in selected_names:
                target_combos = _target_combos_for_pivot(
                    metric_name=name,
                    combos=combos,
                    pivot_metadata=pivot_metadata,
                    metadata_fields=metadata_fields,
                    existing_csv_keys=keys_snapshot,
                )
                target_combos_by_metric[name] = target_combos
                for combo in target_combos:
                    if combo not in seen_pivot_combos:
                        seen_pivot_combos.add(combo)
                        pivot_combos.append(combo)

        if pivot_combos:
            view_cache.preload_combinations(pivot_combos)

        piv_res: dict[str, MetricResult] = {}
        for name in selected_names:
            runner = ALL_METRICS[name]
            target_combos = target_combos_by_metric[name]
            if not target_combos:
                _log_comparison_progress(
                    verbose,
                    f"Pivot {pivot_index}: skipping {name}; results already exist.",
                    lock=io_lock,
                )
                piv_res[name] = {}
                continue
            _log_comparison_progress(
                verbose,
                f"Pivot {pivot_index}: starting {name} for {len(target_combos)} combination(s).",
                lock=io_lock,
            )
            metric_results = runner(view_cache, target_combos, scaling_factor, verbose)
            piv_res[name] = metric_results

            if csv_writer is not None and metric_results:
                rows = [
                    {
                        **pivot_metadata,
                        "metric": name,
                        "columns": " | ".join(combo),
                        "raw": score.raw,
                        "norm01": score.norm01,
                    }
                    for combo, score in metric_results.items()
                ]
                with io_lock:
                    csv_writer.writerows(rows)
                    csv_file.flush()  # type: ignore[union-attr]
                    existing_csv_keys.update(
                        _comparison_csv_key(pivot_metadata, metadata_fields, name, combo)
                        for combo in metric_results
                    )
                _log_comparison_progress(
                    verbose,
                    f"Pivot {pivot_index}: wrote {len(rows)} {name} result(s) to CSV.",
                    lock=io_lock,
                )

            _log_comparison_progress(
                verbose,
                f"Pivot {pivot_index}: finished {name}.",
                lock=io_lock,
            )

        _log_comparison_progress(
            verbose,
            f"Pivot {pivot_index}: all metrics complete.",
            lock=io_lock,
        )
        return piv_res
    finally:
        view_cache.clear_pivot_only()


def evaluate_pivots_against_reference(
    pivot_dfs: Iterable[pd.DataFrame],
    reference_df: pd.DataFrame,
    columns: ColumnsInput = DEFAULT_COLUMNS,
    metrics: Iterable[str] | str | None = None,
    pivot_as_q: bool = True,
    scaling_factor: float = 1.0,
    max_workers: int | None = 1,
    verbose: bool = False,
    csv_path: str | Path | None = None,
    csv_metadata: Iterable[Mapping[str, object]] | None = None,
) -> MetricSeriesMap | None:
    """Evaluate ordered pivot DataFrames against one reference DataFrame.

    Always computes both ``raw`` and ``norm01`` scores. Without ``csv_path``,
    returns ``interlaced_metrics`` where ``interlaced_metrics[metric][combo]``
    is a ``MetricSeries(raw, norm01)`` aligned to ``pivot_dfs`` order.

    With ``csv_path``, writes ``raw`` and ``norm01`` columns alongside metadata,
    ``metric``, and ``columns``, flushing after each metric batch and skipping
    already-recorded keys on resume. Returns ``None`` in CSV mode.

    Pivots are pulled lazily in a bounded window of size ``max_workers`` so
    memory usage stays small even when ``pivot_dfs`` yields many large DataFrames.
    """
    allowed_hint = (
        "non-empty iterable of non-empty DataFrames for pivot_dfs, a non-empty DataFrame for "
        "reference_df, valid columns/formulas, optional subset of metric names, and "
        "optional positive int max_workers."
    )
    csv_file = None
    io_lock = threading.Lock()
    try:
        if isinstance(pivot_dfs, (str, bytes)) or not isinstance(pivot_dfs, Iterable):
            raise ValueError("pivot_dfs must be a non-empty iterable of DataFrames.")

        workers = _normalize_max_workers(max_workers, verbose=verbose)
        pivot_iter = iter(pivot_dfs)
        combos = _normalize_combinations(columns, verbose=verbose)
        selected_names = _normalize_metric_names(metrics, verbose=verbose)

        if csv_path is None:
            if csv_metadata is not None:
                raise ValueError("csv_metadata requires csv_path.")
            metadata_by_pivot: list[dict[str, object]] = []
            metadata_fields: list[str] = []
            csv_writer = None
            existing_csv_keys: set[tuple[str, ...]] = set()
        else:
            if csv_metadata is None or isinstance(csv_metadata, Mapping):
                raise ValueError(
                    "When csv_path is provided, csv_metadata must contain one "
                    "metadata mapping per pivot."
                )
            metadata_by_pivot = []
            for metadata in csv_metadata:
                if not isinstance(metadata, Mapping):
                    raise TypeError("Each csv_metadata entry must be a mapping.")
                metadata_by_pivot.append(dict(metadata))
            if not metadata_by_pivot:
                raise ValueError("csv_metadata must not be empty when csv_path is provided.")

            metadata_fields = list(metadata_by_pivot[0])
            if any(
                not isinstance(name, str) or not name.strip()
                for name in metadata_fields
            ):
                raise ValueError("CSV metadata field names must be non-empty strings.")
            reserved_fields = {"metric", "columns", "raw", "norm01"}
            if reserved_fields.intersection(metadata_fields):
                raise ValueError(
                    f"CSV metadata field names must not use reserved names: "
                    f"{sorted(reserved_fields)!r}."
                )
            if any(set(metadata) != set(metadata_fields) for metadata in metadata_by_pivot):
                raise ValueError(
                    "Every csv_metadata mapping must have the same field names."
                )
            metadata_keys = [
                tuple(_csv_cell(metadata[field]) for field in metadata_fields)
                for metadata in metadata_by_pivot
            ]
            if len(set(metadata_keys)) != len(metadata_keys):
                raise ValueError(
                    "csv_metadata must uniquely identify each pivot so results "
                    "can be resumed."
                )

            csv_path = Path(csv_path)
            fieldnames = [*metadata_fields, "metric", "columns", "raw", "norm01"]
            key_fields = [*metadata_fields, "metric", "columns"]
            existing_csv_keys, write_header = _load_csv_comparison_keys(
                csv_path,
                fieldnames,
                key_fields,
            )
            csv_file = csv_path.open("a", newline="", encoding="utf-8")
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                csv_writer.writeheader()
                csv_file.flush()

        combos_to_prepare: list[MetricKey] = []
        seen_combos_to_prepare: set[MetricKey] = set()
        metadata_to_scan = (
            metadata_by_pivot if csv_writer is not None else ({},)
        )
        keys_for_prep = existing_csv_keys if csv_writer is not None else None
        for pivot_metadata in metadata_to_scan:
            for name in selected_names:
                target_combos = _target_combos_for_pivot(
                    metric_name=name,
                    combos=combos,
                    pivot_metadata=pivot_metadata,
                    metadata_fields=metadata_fields,
                    existing_csv_keys=keys_for_prep,
                )
                for combo in target_combos:
                    if combo not in seen_combos_to_prepare:
                        seen_combos_to_prepare.add(combo)
                        combos_to_prepare.append(combo)

        if csv_writer is not None and not combos_to_prepare:
            _log_comparison_progress(
                verbose,
                "All requested pivot, metric, and column results already exist.",
                lock=io_lock,
            )
            return None

        try:
            first_pivot = next(pivot_iter)
        except StopIteration:
            raise ValueError("pivot_dfs must be a non-empty iterable of DataFrames.")
        pivot_iter = chain((first_pivot,), pivot_iter)
        del first_pivot

        _log_comparison_progress(
            verbose,
            f"Starting {len(selected_names)} metric(s) across {len(combos)} "
            f"column combination(s) with max_workers={workers}; "
            f"reference has {len(reference_df)} rows.",
            lock=io_lock,
        )

        shared_cache = _SharedRefPivotCache(
            df_p=reference_df,
            df_q=reference_df,
            verbose=verbose,
            ref_df=reference_df,
            pivot_is_q=pivot_as_q,
        )
        shared_cache.bind_reference()
        for combo in combos_to_prepare:
            if len(combo) == 1:
                shared_cache._ref_series_1d(combo[0])
                shared_cache._ref_bounds_1d(combo[0])
            else:
                for cap_base, max_c in (
                    (BASE_CAP_W1_ND, 800),
                    (BASE_CAP_GRID_ND, 30_000),
                    (BASE_CAP_PAIRWISE_ND, 4_000),
                ):
                    cap_val = _scale_linear(cap_base, scaling_factor, min_val=100, max_val=max_c, verbose=verbose)
                    shared_cache._ref_scaler_nd(combo, cap_val)

        metadata_iterator = iter(metadata_by_pivot) if csv_writer is not None else None
        indexed_results: dict[int, dict[str, MetricResult]] = {}

        def _next_pivot_task(piv_idx: int, piv_df: pd.DataFrame) -> tuple[int, pd.DataFrame, dict[str, object]]:
            if metadata_iterator is not None:
                try:
                    p_meta = next(metadata_iterator)
                except StopIteration as exc:
                    raise ValueError(
                        "csv_metadata has fewer entries than pivot_dfs."
                    ) from exc
            else:
                p_meta = {}
            return piv_idx, piv_df, p_meta

        if workers == 1:
            for pivot_index, piv_df in enumerate(pivot_iter, start=1):
                p_idx, p_df, p_meta = _next_pivot_task(pivot_index, piv_df)
                piv_res = _evaluate_single_pivot(
                    pivot_index=p_idx,
                    piv_df=p_df,
                    pivot_metadata=p_meta,
                    shared_cache=shared_cache,
                    selected_names=selected_names,
                    combos=combos,
                    scaling_factor=scaling_factor,
                    verbose=verbose,
                    csv_writer=csv_writer,
                    csv_file=csv_file,
                    metadata_fields=metadata_fields,
                    existing_csv_keys=existing_csv_keys,
                    io_lock=io_lock,
                )
                if csv_writer is None:
                    indexed_results[p_idx] = piv_res
        else:
            # Bounded submission window keeps at most `workers` pivot DataFrames active in memory.
            active: dict[Future[dict[str, MetricResult]], int] = {}
            pivot_enumerator = enumerate(pivot_iter, start=1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    while len(active) < workers:
                        try:
                            pivot_index, piv_df = next(pivot_enumerator)
                        except StopIteration:
                            break
                        p_idx, p_df, p_meta = _next_pivot_task(pivot_index, piv_df)
                        fut = pool.submit(
                            _evaluate_single_pivot,
                            pivot_index=p_idx,
                            piv_df=p_df,
                            pivot_metadata=p_meta,
                            shared_cache=shared_cache,
                            selected_names=selected_names,
                            combos=combos,
                            scaling_factor=scaling_factor,
                            verbose=verbose,
                            csv_writer=csv_writer,
                            csv_file=csv_file,
                            metadata_fields=metadata_fields,
                            existing_csv_keys=existing_csv_keys,
                            io_lock=io_lock,
                        )
                        active[fut] = p_idx

                    if not active:
                        break

                    done, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        p_idx = active.pop(fut)
                        piv_res = fut.result()
                        if csv_writer is None:
                            indexed_results[p_idx] = piv_res

        if metadata_iterator is not None and next(metadata_iterator, None) is not None:
            raise ValueError("csv_metadata has more entries than pivot_dfs.")

        if csv_writer is not None:
            _log_comparison_progress(verbose, f"CSV results saved to {csv_path}.", lock=io_lock)
            return None

        per_pivot_outputs = [indexed_results[i] for i in sorted(indexed_results)]
        _log_comparison_progress(verbose, "Aligning metric results across pivots.", lock=io_lock)
        interlaced = combine_super_outputs(
            per_pivot_outputs, verbose=verbose
        )
        _log_comparison_progress(verbose, "Comparison complete.", lock=io_lock)
        return interlaced
    except Exception as exc:
        _report_bad_input(verbose, str(exc), allowed_hint)
        raise
    finally:
        shared_cache.clear_derived() if "shared_cache" in locals() else None
        if csv_file is not None:
            csv_file.close()


# OTHER
# -----

def smooth_elbow(
    x_array,
    y_array,
    plot: bool = False,
    window_length: int = 5,
    polyorder: int = 2,
    min_rel_drop: float = 1e-4,
    warn: bool = True,
) -> float:
    """Calculate a sensible elbow x position for a curve y(x), warning if confidence is low.

    Parameters
    ----------
    x_array, y_array : array-like
        1D sequences of pivot/sweep x values and metric y values (normalized or raw).
    plot : bool, default False
        If True, plot raw points, smoothed curve, chord baseline, and elbow gap.
    window_length : int, default 5
        Desired Savitzky-Golay filter window; automatically adjusted for short arrays.
    polyorder : int, default 2
        Polynomial order for Savitzky-Golay smoothing; adjusted if needed.
    min_rel_drop : float, default 1e-4
        Minimum relative total y change required before treating y(x) as having a clear trend.
    warn : bool, default True
        If True, print diagnostic warnings/hints to stderr when the returned x is weak or unusual.
    """

    def _emit_warning(reason: str, hint: str) -> None:
        """Print a contextual elbow warning only when warning mode is enabled."""
        if warn:
            print(f"[Elbow Warning] {reason}\n  Hint: {hint}", file=sys.stderr)

    x = np.asarray(x_array, dtype=np.float64).ravel()
    y = np.asarray(y_array, dtype=np.float64).ravel()

    if x.size != y.size or x.size == 0:
        raise ValueError("x_array and y_array must be non-empty and have the same length.")

    valid = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        raise ValueError("x_array and y_array contain no finite values.")

    n_dropped = int(x.size - np.sum(valid))
    if n_dropped > 0:
        _emit_warning(
            f"Dropped {n_dropped} non-finite (NaN/inf) point(s) before computing the elbow.",
            "Check upstream metric values or pivot inputs if missing values were unexpected.",
        )

    x = x[valid]
    y = y[valid]

    order = np.argsort(x, kind="mergesort")
    x = x[order]
    y = y[order]

    n_pts = x.size
    if n_pts == 1:
        optimal_x = float(x[0])
        _emit_warning(
            f"Only 1 valid point exists; returning x={optimal_x:g}.",
            "Provide more pivot/sweep points if you need a true curvature elbow.",
        )
        if plot:
            plt.figure(figsize=(10, 6))
            plt.plot(x, y, "ro", markersize=9, label=f"Single Point X: {optimal_x:g}")
            plt.xlabel("X")
            plt.ylabel("Y")
            plt.title("Elbow Method (Single Point)")
            plt.legend()
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.show()
        return optimal_x

    if n_pts < 5:
        _emit_warning(
            f"Only {n_pts} valid points available; smoothing and elbow localization are coarse.",
            "More pivot points along the sweep generally give a cleaner elbow estimate.",
        )

    if n_pts >= 3:
        win = min(int(window_length), n_pts if n_pts % 2 == 1 else n_pts - 1)
        win = max(3, win)
        if win % 2 == 0:
            win = max(3, win - 1)
        if win > n_pts:
            win = n_pts if n_pts % 2 == 1 else n_pts - 1
        if win >= 3:
            poly = min(int(polyorder), win - 1)
            smoothed_y = savgol_filter(y, window_length=win, polyorder=poly)
        else:
            smoothed_y = y.copy()
    else:
        smoothed_y = y.copy()

    x_span = float(x[-1] - x[0])
    y_span = float(smoothed_y[-1] - smoothed_y[0])
    y_scale = max(float(np.max(np.abs(smoothed_y))), 1e-12)

    distances = np.zeros(n_pts, dtype=np.float64)
    P0 = np.array([x[0], smoothed_y[0]], dtype=np.float64)
    P1 = np.array([x[-1], smoothed_y[-1]], dtype=np.float64)

    if x_span <= 0.0:
        elbow_idx = 0
        optimal_x = float(x[0])
        optimal_y = float(smoothed_y[0])
        P_proj = P0.copy()
        _emit_warning(
            f"All x values are identical ({optimal_x:g}); returning that single x.",
            "Pass distinct x values across pivots to evaluate how y changes with x.",
        )
    elif abs(y_span) <= min_rel_drop * y_scale:
        elbow_idx = int(np.argmin(np.abs(x - 0.5 * (x[0] + x[-1]))))
        optimal_x = float(0.5 * (x[0] + x[-1]))
        optimal_y = float(np.interp(optimal_x, x, smoothed_y))
        P_proj = np.array([optimal_x, optimal_y], dtype=np.float64)
        _emit_warning(
            f"y(x) is nearly flat across x; returning midpoint x={optimal_x:g} as a neutral fallback.",
            "Inspect raw metric values or widen the pivot range if you expected a stronger drop.",
        )
    else:
        x_norm = (x - x[0]) / x_span
        y_norm = (smoothed_y - smoothed_y[0]) / y_span

        line_vec = np.array([x_norm[-1] - x_norm[0], y_norm[-1] - y_norm[0]], dtype=np.float64)
        line_norm = float(np.linalg.norm(line_vec))
        line_unit = line_vec / line_norm
        vecs = np.column_stack((x_norm - x_norm[0], y_norm - y_norm[0]))
        scalar_proj = vecs @ line_unit
        perp_vecs = vecs - np.outer(scalar_proj, line_unit)
        distances = np.linalg.norm(perp_vecs, axis=1)

        if n_pts >= 3:
            elbow_idx = int(np.argmax(distances[1:-1])) + 1
        else:
            elbow_idx = int(np.argmax(distances))

        optimal_x = float(x[elbow_idx])
        optimal_y = float(smoothed_y[elbow_idx])

        P_elbow = np.array([optimal_x, optimal_y], dtype=np.float64)
        chord_vec = P1 - P0
        chord_len = float(np.linalg.norm(chord_vec))
        chord_unit = chord_vec / chord_len
        proj_length = float(np.dot(P_elbow - P0, chord_unit))
        P_proj = P0 + proj_length * chord_unit

        max_d = float(distances[elbow_idx])
        # Check whether y sits below the chord line on a falling curve (concave-downward sag).
        y_chord_at_x = float(np.interp(optimal_x, [x[0], x[-1]], [smoothed_y[0], smoothed_y[-1]]))
        if y_span < 0.0 and optimal_y < y_chord_at_x - 1e-9 * y_scale:
            _emit_warning(
                f"Curve sags below the baseline at x={optimal_x:g} (opposite concavity to a standard leveling-off elbow).",
                "Treat this point as maximum curvature rather than a classic diminishing-drop elbow.",
            )
        elif max_d < 0.03:
            _emit_warning(
                f"Weak bend detected (max normalized chord distance={max_d:.4f}) at x={optimal_x:g}.",
                "The curve is close to a straight line; verify visually with plot=True before relying on this cutoff.",
            )

        if elbow_idx == 0 or elbow_idx == n_pts - 1:
            _emit_warning(
                f"Elbow landed at boundary x={optimal_x:g}.",
                "Consider extending the pivot x range if the bend occurs outside current bounds.",
            )

    if plot:
        P_elbow = np.array([optimal_x, optimal_y], dtype=np.float64)
        plt.figure(figsize=(10, 6))
        plt.plot(x, y, "o", color="gray", alpha=0.55, label="Raw Y")
        plt.plot(x, smoothed_y, "b-", linewidth=2, label="Smoothed Trendline")
        plt.plot([P0[0], P1[0]], [P0[1], P1[1]], "k--", alpha=0.7, label="Baseline (Chord Line)")
        plt.plot(
            [P_elbow[0], P_proj[0]],
            [P_elbow[1], P_proj[1]],
            "r-",
            linewidth=2.5,
            label=f"Elbow Gap (max d={distances[elbow_idx]:.3f})",
        )
        plt.plot(optimal_x, optimal_y, "ro", markersize=9, label=f"Returned X: {optimal_x:g}")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Elbow Method & Maximum Perpendicular Distance")
        plt.legend(loc="best")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.show()

    return optimal_x