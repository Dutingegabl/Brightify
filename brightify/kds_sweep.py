"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results (slim-only)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
import io
import json
from numbers import Integral
import os
from pathlib import Path
from queue import Queue
import resource
import sys
import threading
import time
import uuid

import pandas as pd

from brightify import data_augmentation
from brightify import data_comparison

_WEIGHT_COL = "weight"

# ---------- BEGIN OF USER INPUT ------------------------------------------


@dataclass
class SweepConfig:
    """Configuration for MCPL subsampling, KDSource fitting, resampling, and comparison."""

    # Input file & particle selection
    input_mcpl_path: Path | None = None
    # "n", "e" or "p". Filters mixed-particle input before applying the cap.
    input_particle_type: str = "n"
    input_j: float = 1.0

    # Optional inclusive (minimum, maximum) filters; use None for an unbounded end.
    input_filter_ekin: tuple[float | None, float | None] | None = None
    input_filter_x: tuple[float | None, float | None] | None = None
    input_filter_y: tuple[float | None, float | None] | None = None
    input_filter_z: tuple[float | None, float | None] | None = None
    input_filter_ux: tuple[float | None, float | None] | None = None
    input_filter_uy: tuple[float | None, float | None] | None = None
    input_filter_uz: tuple[float | None, float | None] | None = None
    input_filter_t: tuple[float | None, float | None] | None = None

    # Fit-time transformations applied after filtering raw MCPL columns.
    input_trasl: object = None
    input_rot: object = None
    input_switch_x2z: bool = False

    # None reads complete input (after filtering); otherwise retains first N particles.
    input_particle_cap: int | None = None

    # Optional fixed geometry (kdsource.geom.Geometry object).
    input_geometry: object = None
    input_importance: object = None
    input_scaling: object = None

    # Sweep parameters
    subsample_sizes: list[int] = field(default_factory=lambda: [100, 200, 500, 1000])
    subsample_seed: int = 42
    bandwidth_methods: list[str] = field(default_factory=lambda: ["silv", "knn", "mlcv"])
    kernels: list[str] = field(default_factory=lambda: ["box", "epa", "gaussian"])

    # Optional per-(subsample size, bandwidth method, kernel) fit settings.
    fit_overrides: dict[tuple[int, str, str], dict[str, object]] = field(default_factory=dict)

    # Comparison parameters forwarded to data_comparison.evaluate_pivots_against_reference
    comparison_columns: list[str] = field(
        default_factory=lambda: ["ekin", "x", "y", "z", "ux", "uy", "uz", "time"]
    )
    comparison_extra_columns: list[str] = field(default_factory=list)
    comparison_extra_combinations: list[tuple[str, ...]] = field(default_factory=list)
    comparison_metrics: list[str] | str | None = field(
        default_factory=lambda: [
            "kolmogorov_smirnov_test",
            "wasserstein_distance",
            "population_stability_index",
            "kl_divergence",
            "js_distance",
            "energy_distance",
            "mmd_squared",
            "c2st",
        ]
    )
    comparison_scaling_factor: float = 1.0


# ---------- END OF USER INPUT --------------------------------------------

Pivot = tuple[int, str, str]  # (subsample_size, bandwidth_method, kernel)
PostResampleFunction = Callable[[int, str, str, Path, Path, Path], None]

_LOG_LOCK = threading.Lock()
_METRICS_LOCK = threading.RLock()
_TELEMETRY_FILE_LOCK = threading.Lock()
_STDOUT_ORIG = sys.stdout
_FD_REDIRECT_LOCK = threading.Lock()
_COMPARISONS_IO_LOCK = threading.Lock()

_COMPARISON_KEY_COLS = ("subsample_size", "bandwidth_method", "kernel")


def _model_name(size: int, method: str, kernel: str) -> str:
    return f"n{size}_{method}_{kernel}"


def _input_filters(cfg: SweepConfig) -> dict[str, tuple[float | None, float | None] | None]:
    return {
        "ekin": cfg.input_filter_ekin,
        "x": cfg.input_filter_x,
        "y": cfg.input_filter_y,
        "z": cfg.input_filter_z,
        "ux": cfg.input_filter_ux,
        "uy": cfg.input_filter_uy,
        "uz": cfg.input_filter_uz,
        "time": cfg.input_filter_t,
    }


def _comparison_combinations(cfg: SweepConfig, verbose: bool = True) -> list[tuple[str, ...]]:
    columns = list(dict.fromkeys([*cfg.comparison_columns, *cfg.comparison_extra_columns]))
    requested_combinations: list[tuple[str, ...] | list[str]] = [(column,) for column in columns]
    requested_combinations.extend(combinations(columns, 2))
    requested_combinations.extend(cfg.comparison_extra_combinations)
    return data_comparison._normalize_combinations(
        requested_combinations,
        verbose=verbose,
    )


def _validate_comparison_combinations(
    comparison_combinations: list[tuple[str, ...]],
    available_columns: set[str],
) -> None:
    for combination in comparison_combinations:
        for expression in combination:
            if expression in available_columns:
                continue
            referenced_columns = data_comparison._extract_formula_names(expression)
            missing_columns = set(referenced_columns).difference(available_columns)
            if missing_columns:
                raise ValueError(
                    f"Comparison expression {expression!r} references unknown "
                    f"column(s): {sorted(missing_columns)!r}."
                )


def _required_comparison_columns(
    comparison_combinations: list[tuple[str, ...]],
    available_columns: set[str] | None = None,
) -> list[str]:
    if available_columns is not None:
        _validate_comparison_combinations(comparison_combinations, available_columns)
    needed: list[str] = [_WEIGHT_COL]
    seen: set[str] = {_WEIGHT_COL}
    for combination in comparison_combinations:
        for expression in combination:
            if available_columns is None or expression in available_columns:
                if expression not in seen:
                    seen.add(expression)
                    needed.append(expression)
            else:
                for col in data_comparison._extract_formula_names(expression):
                    if col in available_columns and col not in seen:
                        seen.add(col)
                        needed.append(col)
    return needed


def _load_filtered_input_df(
    input_path: Path,
    cfg: SweepConfig,
    comparison_combinations: list[tuple[str, ...]],
    telemetry: _TelemetryTracker | None = None,
) -> pd.DataFrame:
    target_cols = _required_comparison_columns(
        comparison_combinations, set(data_augmentation.ALL_MCPL_COLS_ORDERED)
    )
    filtered_chunks: list[pd.DataFrame] = []
    retained_count = 0
    range_filters = _input_filters(cfg)

    read_start = time.perf_counter()
    for chunk in data_augmentation.iter_df_chunks_from_mcpl(
        input_path,
        n=cfg.input_particle_cap if cfg.input_particle_cap is not None else -1,
        columns=target_cols,
        particle_type=cfg.input_particle_type,
        range_filters=range_filters,
    ):
        if chunk.empty:
            continue
        projected = chunk[target_cols]
        del chunk

        if cfg.input_particle_cap is not None:
            needed = cfg.input_particle_cap - retained_count
            if needed <= 0:
                break
            if len(projected) > needed:
                projected = projected.iloc[:needed]

        retained_count += len(projected)
        filtered_chunks.append(projected)

        if cfg.input_particle_cap is not None and retained_count >= cfg.input_particle_cap:
            break

    if telemetry is not None:
        telemetry.record_step(
            "input",
            "read_and_filter_chunks",
            time.perf_counter() - read_start,
        )

    if not filtered_chunks:
        return pd.DataFrame(columns=target_cols)

    concat_start = time.perf_counter()
    input_df = pd.concat(filtered_chunks, ignore_index=True)
    filtered_chunks.clear()
    if telemetry is not None:
        telemetry.record_step(
            "input",
            "concat_reference_df",
            time.perf_counter() - concat_start,
        )

    _log(
        "input",
        f"Selected {len(input_df)} particles "
        f"(type={cfg.input_particle_type!r}, cap={cfg.input_particle_cap}, "
        f"cols={target_cols}).",
    )
    return input_df


def _normalize_override_key(key: object) -> Pivot:
    if not isinstance(key, (tuple, list)) or len(key) != 3:
        raise ValueError(
            f"Fit override key must be a (size, method, kernel) triple; got {key!r}."
        )
    size, method, kernel = key
    if isinstance(size, bool) or not isinstance(size, Integral):
        raise ValueError(f"Fit override subsample size must be an integer; got {size!r}.")
    if not isinstance(method, str) or not isinstance(kernel, str):
        raise ValueError(
            f"Fit override method and kernel must be strings; got ({method!r}, {kernel!r})."
        )
    return (int(size), method, kernel)


def _staging_mcpl_path(output_directory: Path, target_path: Path) -> Path:
    return output_directory / f".tmp_{uuid.uuid4().hex}_{target_path.name}"


def _atomic_write_subsample_mcpl(
    sample_df: pd.DataFrame,
    target_path: Path,
    output_directory: Path,
    verbose: bool = True,
) -> None:
    tmp_path = _staging_mcpl_path(output_directory, target_path)
    try:
        data_augmentation.write_df_to_mcpl(sample_df, tmp_path, force=True, verbose=verbose)
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_resample_mcpl(
    model_path: Path,
    target_path: Path,
    amount: int,
    output_directory: Path,
    verbose: bool,
) -> None:
    tmp_path = _staging_mcpl_path(output_directory, target_path)
    try:
        data_augmentation.resample(
            xml_file_path=model_path,
            mcpl_file_path=tmp_path,
            amount=amount,
            overwrite_if_exists=True,
            verbose=verbose,
        )
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)

def _validate_config(
    cfg: SweepConfig,
    output_directory: Path | None,
    n_comparison_threads: int | None,
    n_fit_threads: int,
    n_resample_datas_simultan: int,
    memory_poll_interval: float,
) -> dict[Pivot, dict[str, object]]:
    if output_directory is None:
        raise ValueError("output_directory must not be None.")
    if cfg.input_mcpl_path is None:
        raise ValueError("input_mcpl_path must not be None.")
    input_path = Path(cfg.input_mcpl_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MCPL file does not exist: {input_path}")

    _validate_positive_int(n_fit_threads, "n_fit_threads")
    _validate_positive_int(n_resample_datas_simultan, "n_resample_datas_simultan")

    if cfg.input_particle_cap is not None:
        _validate_positive_int(cfg.input_particle_cap, "input_particle_cap")
    if not cfg.subsample_sizes or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
        for size in cfg.subsample_sizes
    ):
        raise ValueError("subsample_sizes must contain positive integers.")
    if not cfg.bandwidth_methods or not cfg.kernels:
        raise ValueError("bandwidth_methods and kernels must not be empty.")
    if n_comparison_threads is not None:
        _validate_positive_int(n_comparison_threads, "n_comparison_threads")
    if memory_poll_interval <= 0:
        raise ValueError("memory_poll_interval must be positive.")

    valid_combinations = {
        (int(size), method, kernel)
        for size in cfg.subsample_sizes
        for method in cfg.bandwidth_methods
        for kernel in cfg.kernels
    }
    normalized_overrides: dict[Pivot, dict[str, object]] = {}
    for raw_combo, overrides in cfg.fit_overrides.items():
        combination = _normalize_override_key(raw_combo)
        if combination not in valid_combinations:
            raise ValueError(
                f"fit_overrides contains an unknown combination: {combination!r}"
            )
        if not isinstance(overrides, dict):
            raise TypeError(f"fit_overrides[{combination!r}] must be a dictionary.")
        unknown = set(overrides).difference({"scaling", "importance", "bw_kwargs"})
        if unknown:
            raise ValueError(
                f"Unknown fit override(s) for {combination!r}: {sorted(unknown)!r}"
            )
        if "bw_kwargs" in overrides and not isinstance(overrides["bw_kwargs"], dict):
            raise TypeError(
                f"fit_overrides[{combination!r}]['bw_kwargs'] must be a dictionary."
            )
        if cfg.input_geometry is None and any(
            overrides.get(name) is not None for name in ("scaling", "importance")
        ):
            raise ValueError(
                f"Scaling and importance overrides require input_geometry; "
                f"invalid combination: {combination!r}"
            )
        normalized_overrides[combination] = overrides

    if cfg.input_geometry is None and (
        cfg.input_importance is not None or cfg.input_scaling is not None
    ):
        raise ValueError("input_importance and input_scaling require input_geometry.")

    return normalized_overrides


def _read_csv_if_nonempty(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return df if not df.empty else None


def _existing_comparison_keys(df: pd.DataFrame | None) -> set[Pivot]:
    if df is None or df.empty or not set(_COMPARISON_KEY_COLS).issubset(df.columns):
        return set()
    keys: set[Pivot] = set()
    for size_val, method_val, kernel_val in df[list(_COMPARISON_KEY_COLS)].itertuples(
        index=False, name=None
    ):
        if pd.isna(size_val) or pd.isna(method_val) or pd.isna(kernel_val):
            continue
        keys.add((int(size_val), str(method_val), str(kernel_val)))
    return keys


def _merge_comparison_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return pd.DataFrame()
    merged = pd.concat(non_empty, ignore_index=True)
    if set(_COMPARISON_KEY_COLS).issubset(merged.columns):
        merged = merged.drop_duplicates().reset_index(drop=True)
    return merged


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".tmp_{uuid.uuid4().hex}_{target_path.name}"
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def _persist_comparisons_locked(results_path: Path, new_frames: list[pd.DataFrame]) -> None:
    with _COMPARISONS_IO_LOCK:
        existing = _read_csv_if_nonempty(results_path)
        combined = _merge_comparison_frames(
            [*( [existing] if existing is not None else [] ), *new_frames]
        )
        if not combined.empty:
            _atomic_write_csv(combined, results_path)


def _log(stage: str, message: str, worker: int | None = None) -> None:
    worker_prefix = f"[w{worker}]" if worker is not None else ""
    with _LOG_LOCK:
        print(f"[{stage}]{worker_prefix} {message}", file=_STDOUT_ORIG, flush=True)


@contextmanager
def _suppress_output(suppress: bool, redirect_c_stdout: bool = True):
    if not suppress:
        yield
        return

    sink = io.StringIO()
    with _FD_REDIRECT_LOCK:
        prev_sys_stdout = sys.stdout
        sys.stdout = sink

        saved_fd1: int | None = None
        devnull_fd: int | None = None
        if redirect_c_stdout:
            try:
                prev_sys_stdout.flush()
                saved_fd1 = os.dup(1)
                devnull_fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull_fd, 1)
            except OSError:
                if devnull_fd is not None:
                    try:
                        os.close(devnull_fd)
                    except OSError:
                        pass
                    devnull_fd = None
                if saved_fd1 is not None:
                    try:
                        os.close(saved_fd1)
                    except OSError:
                        pass
                    saved_fd1 = None

        try:
            yield
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            sys.stdout = prev_sys_stdout

            if saved_fd1 is not None:
                try:
                    os.dup2(saved_fd1, 1)
                finally:
                    try:
                        os.close(saved_fd1)
                    except OSError:
                        pass
            if devnull_fd is not None:
                try:
                    os.close(devnull_fd)
                except OSError:
                    pass


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "n/a"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _process_rss_bytes(pid: int) -> int | None:
    statm_path = Path(f"/proc/{pid}/statm")
    try:
        parts = statm_path.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            rss_pages = int(parts[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            if rss_pages > 0 and page_size > 0:
                return rss_pages * int(page_size)
    except (OSError, ValueError):
        pass

    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        pass

    return None


def _child_pids(pid: int) -> list[int]:
    children: list[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    try:
        for tid_entry in task_dir.iterdir():
            children_path = tid_entry / "children"
            try:
                raw = children_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            for token in raw.split():
                try:
                    child_pid = int(token)
                except ValueError:
                    continue
                if child_pid > 0 and child_pid not in children:
                    children.append(child_pid)
    except OSError:
        pass
    return children


def _descendant_pids(root_pid: int | None = None) -> list[int]:
    start_pid = os.getpid() if root_pid is None else root_pid
    visited: set[int] = {start_pid}
    descendants: list[int] = []
    queue: list[int] = _child_pids(start_pid)
    while queue:
        pid = queue.pop(0)
        if pid in visited:
            continue
        visited.add(pid)
        descendants.append(pid)
        queue.extend(_child_pids(pid))
    return descendants


def _tree_rss_bytes(root_pid: int | None = None) -> int | None:
    pid = os.getpid() if root_pid is None else root_pid
    total = 0
    found_any = False
    for target_pid in [pid, *_descendant_pids(pid)]:
        rss = _process_rss_bytes(target_pid)
        if rss is not None:
            total += rss
            found_any = True
    return total if found_any else _current_rss_bytes()


def _os_peak_rss_bytes() -> int | None:
    if not hasattr(resource, "getrusage"):
        return None
    scale = 1 if sys.platform == "darwin" else 1024
    peaks: list[int] = []
    for who in (resource.RUSAGE_SELF, getattr(resource, "RUSAGE_CHILDREN", None)):
        if who is None:
            continue
        val = resource.getrusage(who).ru_maxrss
        if val > 0:
            peaks.append(int(val) * scale)
    return max(peaks) if peaks else None


def _current_rss_bytes() -> int | None:
    rss = _process_rss_bytes(os.getpid())
    return rss if rss is not None else _os_peak_rss_bytes()


class _RssPoller(threading.Thread):
    def __init__(self, interval: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.interval = max(0.005, float(interval))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._peak_bytes: int | None = _tree_rss_bytes()

    def _sample_tree(self) -> int | None:
        candidates = [v for v in (_tree_rss_bytes(), _os_peak_rss_bytes()) if v is not None]
        return max(candidates) if candidates else None

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            sample = self._sample_tree()
            if sample is not None:
                with self._lock:
                    if self._peak_bytes is None or sample > self._peak_bytes:
                        self._peak_bytes = sample

    def peak_bytes(self) -> int | None:
        sample = self._sample_tree()
        with self._lock:
            if sample is not None and (self._peak_bytes is None or sample > self._peak_bytes):
                self._peak_bytes = sample
            return self._peak_bytes

    def stop(self) -> int | None:
        self._stop_event.set()
        self.join(timeout=max(0.2, self.interval * 4))
        return self.peak_bytes()


def _write_telemetry_record(telemetry_path: Path | None, record: dict[str, object]) -> None:
    if telemetry_path is None:
        return
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record) + "\n"
    with _TELEMETRY_FILE_LOCK:
        with open(telemetry_path, "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()


class _TelemetryTracker:
    def __init__(
        self,
        poll_interval: float = 0.05,
        telemetry_path: Path | None = None,
    ) -> None:
        self.poll_interval = poll_interval
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self.peak_memory_by_stage_bytes: dict[str, int | None] = {}
        self._overall_peak_bytes: int | None = _os_peak_rss_bytes() or _current_rss_bytes()
        if self.telemetry_path is not None:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with _TELEMETRY_FILE_LOCK:
                with open(self.telemetry_path, "w", encoding="utf-8"):
                    pass

    def _merge_peak_locked(self, stage: str, sample: int | None) -> tuple[int | None, int | None]:
        os_peak = _os_peak_rss_bytes()
        stage_candidates = [v for v in (sample, os_peak) if v is not None]
        stage_peak = max(stage_candidates) if stage_candidates else None

        overall_candidates = [
            v for v in (self._overall_peak_bytes, stage_peak, os_peak) if v is not None
        ]
        if overall_candidates:
            self._overall_peak_bytes = max(overall_candidates)

        prev_stage = self.peak_memory_by_stage_bytes.get(stage)
        if stage_peak is not None and (prev_stage is None or stage_peak > prev_stage):
            self.peak_memory_by_stage_bytes[stage] = stage_peak
        elif stage not in self.peak_memory_by_stage_bytes:
            self.peak_memory_by_stage_bytes[stage] = prev_stage

        return self.peak_memory_by_stage_bytes.get(stage), self._overall_peak_bytes

    def record_step(
        self,
        stage: str,
        step: str,
        elapsed_seconds: float,
        worker: int | None = None,
        status: str = "ok",
    ) -> None:
        curr_rss = _tree_rss_bytes()
        with _METRICS_LOCK:
            _, overall_peak = self._merge_peak_locked(stage, curr_rss)
            record: dict[str, object] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "record_type": "step",
                "stage": stage,
                "step": step,
                "status": status,
                "worker": worker,
                "duration_seconds": elapsed_seconds,
                "memory_bytes": curr_rss,
                "memory_human": _format_bytes(curr_rss),
                "overall_peak_memory_bytes": overall_peak,
                "overall_peak_memory_human": _format_bytes(overall_peak),
            }
        _write_telemetry_record(self.telemetry_path, record)
        _log(
            "telemetry",
            f"Step {step} ({status}) in {elapsed_seconds:.3f}s; RSS={_format_bytes(curr_rss)}.",
            worker=worker,
        )

    def write_summary_line(
        self,
        stage: str,
        duration_seconds: float,
        stage_peak_bytes: int | None,
        overall_peak_bytes: int | None = None,
    ) -> None:
        with _METRICS_LOCK:
            if overall_peak_bytes is not None:
                if self._overall_peak_bytes is None or overall_peak_bytes > self._overall_peak_bytes:
                    self._overall_peak_bytes = overall_peak_bytes
            effective_stage_peak, effective_overall_peak = self._merge_peak_locked(
                stage, stage_peak_bytes
            )
            record: dict[str, object] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "record_type": "summary",
                "stage": stage,
                "duration_seconds": duration_seconds,
                "peak_memory_bytes": effective_stage_peak,
                "peak_memory_human": _format_bytes(effective_stage_peak),
                "overall_peak_memory_bytes": effective_overall_peak,
                "overall_peak_memory_human": _format_bytes(effective_overall_peak),
            }
        _write_telemetry_record(self.telemetry_path, record)

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        poller = _RssPoller(interval=self.poll_interval)
        poller.start()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            polled_peak = poller.stop()
            with _METRICS_LOCK:
                stage_peak, overall_peak = self._merge_peak_locked(name, polled_peak)
            self.write_summary_line(
                name,
                elapsed,
                stage_peak,
                overall_peak_bytes=overall_peak,
            )
            _log(
                "telemetry",
                f"Stage {name!r} finished in {elapsed:.3f}s; "
                f"peak RSS={_format_bytes(stage_peak)} "
                f"(overall peak={_format_bytes(overall_peak)}).",
            )


class _BwDonorRegistry:
    """Coordinates BW reuse across sibling kernels sharing (size, method) in parallel fits."""

    def __init__(self, output_directory: Path, kernels: list[str]) -> None:
        self._out_dir = output_directory
        self._kernels = kernels
        self._lock = threading.Lock()
        self._events: dict[tuple[int, str], threading.Event] = {}
        self._donors: dict[tuple[int, str], Path | None] = {}
        self._leaders: set[tuple[int, str]] = set()

    def _ensure_entry(self, size: int, method: str) -> tuple[threading.Event, tuple[int, str]]:
        key = (size, method)
        with self._lock:
            if key not in self._events:
                ev = threading.Event()
                donor: Path | None = None
                for k in self._kernels:
                    candidate = self._out_dir / f"{_model_name(size, method, k)}.xml"
                    if candidate.is_file():
                        donor = candidate
                        ev.set()
                        break
                self._events[key] = ev
                self._donors[key] = donor
            return self._events[key], key

    def claim_or_wait_donor(
        self,
        size: int,
        method: str,
        kernel: str,
        timeout: float = 300.0,
    ) -> tuple[Path | None, bool]:
        """Return (donor_xml_path, is_leader). Leader fits first and publishes donor."""
        ev, key = self._ensure_entry(size, method)
        with self._lock:
            donor = self._donors[key]
            if donor is not None and donor.is_file():
                return donor, False
            if not ev.is_set() and key not in self._leaders:
                self._leaders.add(key)
                return None, True

        ev.wait(timeout=timeout)
        with self._lock:
            donor = self._donors.get(key)
            return (donor if donor is not None and donor.is_file() else None), False

    def publish_donor(self, size: int, method: str, xml_path: Path | None) -> None:
        key = (size, method)
        with self._lock:
            if xml_path is not None and xml_path.is_file():
                self._donors[key] = xml_path
                ev = self._events.get(key)
                if ev is not None:
                    ev.set()
            else:
                # Leader failed: release leadership so another sibling can try,
                # or wake waiters if no donor exists.
                self._leaders.discard(key)
                if self._donors.get(key) is None:
                    ev = self._events.get(key)
                    if ev is not None:
                        ev.set()


def _fit_single_pivot(
    cfg: SweepConfig,
    out_dir: Path,
    pivot: Pivot,
    verbose: bool,
    fit_overrides: dict[Pivot, dict[str, object]],
    donors: _BwDonorRegistry,
    telemetry: _TelemetryTracker,
    worker_index: int | None,
) -> tuple[Path | None, str]:
    size, method, kernel = pivot
    stem = _model_name(size, method, kernel)
    sample_path = out_dir / f"subsample_n{size}.mcpl.gz"
    model_path = out_dir / f"{stem}.xml"
    bw_path = out_dir / f"{stem}.bws"

    step_start = time.perf_counter()
    if model_path.is_file():
        donors.publish_donor(size, method, model_path)
        telemetry.record_step(
            "fits", f"fit:{stem}", time.perf_counter() - step_start, worker=worker_index, status="skipped"
        )
        return model_path, "skipped"

    donor_path, is_leader = donors.claim_or_wait_donor(size, method, kernel)

    fit_options: dict[str, object] = {
        "scaling": cfg.input_scaling,
        "importance": cfg.input_importance,
    }
    combo_overrides = fit_overrides.get(pivot, {})
    if donor_path is not None and not is_leader:
        fit_options.update({"copy_from_xml_path": donor_path, "copy_fields": ["BW"]})
    fit_options.update({k: v for k, v in combo_overrides.items() if k != "bw_kwargs"})
    bw_kwargs = dict(combo_overrides.get("bw_kwargs", {}))
    if method in {"auto", "mlcv"}:
        bw_kwargs.setdefault("show", False)
    if bw_kwargs:
        fit_options["bw_kwargs"] = bw_kwargs

    _log(
        "fits",
        f"Fitting {stem} (donor={donor_path.name if donor_path else 'none'}).",
        worker=worker_index,
    )
    try:
        with _suppress_output(not verbose, redirect_c_stdout=True):
            model_xml_path, _ = data_augmentation.fit(
                mcpl_file_path=sample_path,
                xml_file_path=model_path,
                bw_file_path=bw_path,
                overwrite=False,
                pt=cfg.input_particle_type,
                trasl=cfg.input_trasl,
                rot=cfg.input_rot,
                switch_x2z=cfg.input_switch_x2z,
                geometry=cfg.input_geometry,
                bw=method,
                J=cfg.input_j,
                kernel=kernel,
                verbose=verbose,
                **fit_options,
            )
        published = Path(model_xml_path)
        donors.publish_donor(size, method, published)
        telemetry.record_step(
            "fits",
            f"fit:{stem}",
            time.perf_counter() - step_start,
            worker=worker_index,
            status="created",
        )
        return published, "created"
    except Exception as exc:
        donors.publish_donor(size, method, None)
        telemetry.record_step(
            "fits",
            f"fit:{stem}",
            time.perf_counter() - step_start,
            worker=worker_index,
            status="failed",
        )
        _log("fits", f"WARNING: Fit failed for {stem}: {exc}", worker=worker_index)
        return None, "failed"


def run_sweep(
    cfg: SweepConfig,
    output_directory: Path | None = None,
    n_fit_threads: int = 8,
    keep_subsample_mcpl_files: bool = False,
    n_resample_datas_simultan: int = 10,
    post_resample_function: PostResampleFunction | None = None,
    keep_resample_mcpl_files: bool = False,
    n_comparison_threads: int | None = 8,
    memory_poll_interval: float = 0.05,
    subsample_verbose: bool = True,
    fit_verbose: bool = True,
    resample_verbose: bool = True,
    comparison_verbose: bool = True,
) -> str:
    """Run slim-mode pivot sweep with parallel fits, BW reuse, refcounted subsamples, and batched comparisons."""
    fit_overrides = _validate_config(
        cfg,
        output_directory=output_directory,
        n_comparison_threads=n_comparison_threads,
        n_fit_threads=n_fit_threads,
        n_resample_datas_simultan=n_resample_datas_simultan,
        memory_poll_interval=memory_poll_interval,
    )

    total_start = time.perf_counter()
    total_poller = _RssPoller(interval=memory_poll_interval)
    total_poller.start()

    comparison_combinations = _comparison_combinations(cfg, verbose=comparison_verbose)
    input_path = Path(cfg.input_mcpl_path)  # type: ignore[arg-type]
    out_dir = Path(output_directory)  # type: ignore[arg-type]
    results_path = out_dir / "comparisons.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    telemetry = _TelemetryTracker(
        poll_interval=memory_poll_interval,
        telemetry_path=results_path.with_name("telemetry.jsonl"),
    )

    with telemetry.stage("input"):
        input_df = _load_filtered_input_df(
            input_path,
            cfg,
            comparison_combinations,
            telemetry=telemetry,
        )
        if input_df.empty:
            raise ValueError("No input particles remain after filtering and applying the cap.")
        resample_size = len(input_df)
        for size in cfg.subsample_sizes:
            if size > resample_size:
                raise ValueError(
                    f"Subsample size {size} exceeds selected input size {resample_size}."
                )

    pivots: list[Pivot] = [
        (int(size), str(method), str(kernel))
        for size in cfg.subsample_sizes
        for method in cfg.bandwidth_methods
        for kernel in cfg.kernels
    ]

    existing_df = _read_csv_if_nonempty(results_path)
    done_keys = _existing_comparison_keys(existing_df)

    # Ensure subsamples exist for sizes that still have un-evaluated pivots.
    size_to_index = {int(s): idx for idx, s in enumerate(cfg.subsample_sizes)}
    remaining_fits_for_size: dict[int, int] = {int(s): 0 for s in cfg.subsample_sizes}
    for size, method, kernel in pivots:
        if (size, method, kernel) not in done_keys:
            remaining_fits_for_size[size] += 1

    subsample_lock = threading.Lock()

    def _ensure_subsample(size: int, worker_id: int | None) -> Path:
        sample_path = out_dir / f"subsample_n{size}.mcpl.gz"
        with subsample_lock:
            if sample_path.is_file():
                return sample_path
            t0 = time.perf_counter()
            sample_df = input_df.sample(
                n=size, replace=False, random_state=cfg.subsample_seed + size_to_index[size]
            )
            _atomic_write_subsample_mcpl(sample_df, sample_path, out_dir, verbose=subsample_verbose)
            del sample_df
            telemetry.record_step(
                "subsamples", f"subsample_n{size}", time.perf_counter() - t0, worker=worker_id, status="created"
            )
            return sample_path

    def _release_subsample_ref(size: int) -> None:
        if keep_subsample_mcpl_files:
            return
        with subsample_lock:
            remaining_fits_for_size[size] = max(0, remaining_fits_for_size[size] - 1)
            if remaining_fits_for_size[size] == 0:
                sample_path = out_dir / f"subsample_n{size}.mcpl.gz"
                if sample_path.is_file():
                    sample_path.unlink()
                    _log("subsamples", f"Deleted unused subsample {sample_path.name}.")

    # Bounded comparison batcher (keeps at most `n_resample_datas_simultan` resampled files on disk).
    pivot_slots = threading.Semaphore(n_resample_datas_simultan)
    batch_lock = threading.Lock()
    pending_batch: list[tuple[Pivot, Path, Path, bool]] = []  # (pivot, resample_path, model_path, ok)
    flush_lock = threading.Lock()
    def _flush_batch(batch: list[tuple[Pivot, Path, Path, bool]]) -> None:
        if not batch:
            return
        with flush_lock:
            eval_items = [(p, r_path) for (p, r_path, _, ok) in batch if ok and r_path.is_file()]
            succeeded = False
            if eval_items:
                delta_csv = out_dir / f".tmp_cmp_{uuid.uuid4().hex}.csv"
                try:
                    data_comparison.evaluate_pivots_against_reference(
                        pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                            [r for _, r in eval_items],
                            columns=set(input_df.columns),
                        ),
                        reference_df=input_df,
                        columns=comparison_combinations,
                        metrics=cfg.comparison_metrics,
                        pivot_as_q=True,
                        scaling_factor=cfg.comparison_scaling_factor,
                        n_workers=n_comparison_threads,
                        verbose=comparison_verbose,
                        csv_path=delta_csv,
                        csv_metadata=[
                            {"subsample_size": s, "bandwidth_method": m, "kernel": k}
                            for (s, m, k), _ in eval_items
                        ],
                    )
                    delta_df = _read_csv_if_nonempty(delta_csv)
                    if delta_df is not None:
                        _persist_comparisons_locked(results_path, [delta_df])
                    succeeded = True
                finally:
                    if delta_csv.exists():
                        delta_csv.unlink()

            if not keep_resample_mcpl_files and succeeded:
                for _, r_path, _, _ in batch:
                    if r_path.is_file():
                        r_path.unlink()

            for _ in batch:
                pivot_slots.release()

    def _submit_to_batch(pivot: Pivot, resample_path: Path, model_path: Path, ok: bool) -> None:
        to_flush: list[tuple[Pivot, Path, Path, bool]] | None = None
        with batch_lock:
            pending_batch.append((pivot, resample_path, model_path, ok))
            if len(pending_batch) >= n_resample_datas_simultan:
                to_flush = list(pending_batch)
                pending_batch.clear()
        if to_flush is not None:
            _flush_batch(to_flush)

    # Parallel fits up to n_fit_threads; each completed fit enters the bounded resample/compare pipeline.
    donors = _BwDonorRegistry(out_dir, cfg.kernels)
    worker_ids: Queue[int] = Queue()
    for wid in range(1, n_fit_threads + 1):
        worker_ids.put(wid)

    def _run_pivot(pivot: Pivot) -> None:
        size, method, kernel = pivot
        if pivot in done_keys:
            return

        wid = worker_ids.get()
        slot_acquired = False
        resample_path = out_dir / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
        model_path: Path | None = None
        fit_ok = False
        resample_ok = False

        try:
            _ensure_subsample(size, wid)
            model_path, status = _fit_single_pivot(
                cfg=cfg,
                out_dir=out_dir,
                pivot=pivot,
                verbose=fit_verbose,
                fit_overrides=fit_overrides,
                donors=donors,
                telemetry=telemetry,
                worker_index=wid,
            )
            fit_ok = status != "failed" and model_path is not None and model_path.is_file()

            # Acquire a slim slot before creating resampled data on disk.
            pivot_slots.acquire()
            slot_acquired = True

            if fit_ok and model_path is not None:
                t0 = time.perf_counter()
                try:
                    if not resample_path.is_file():
                        _atomic_resample_mcpl(
                            model_path=model_path,
                            target_path=resample_path,
                            amount=resample_size,
                            output_directory=out_dir,
                            verbose=resample_verbose,
                        )
                    resample_ok = True
                    telemetry.record_step(
                        "resampling",
                        f"resample:{_model_name(size, method, kernel)}",
                        time.perf_counter() - t0,
                        worker=wid,
                        status="created",
                    )
                except Exception as exc:
                    telemetry.record_step(
                        "resampling",
                        f"resample:{_model_name(size, method, kernel)}",
                        time.perf_counter() - t0,
                        worker=wid,
                        status="failed",
                    )
                    _log("resampling", f"WARNING: Resample failed for {pivot}: {exc}", worker=wid)

                if resample_ok and post_resample_function is not None:
                    post_resample_function(size, method, kernel, resample_path, model_path, out_dir)

            _submit_to_batch(
                pivot,
                resample_path,
                model_path if model_path is not None else out_dir / f"{_model_name(size, method, kernel)}.xml",
                resample_ok,
            )
            slot_acquired = False  # Ownership transferred to batch flush/cleanup.
        finally:
            if slot_acquired:
                pivot_slots.release()
            _release_subsample_ref(size)
            worker_ids.put(wid)

    with telemetry.stage("slim_pivot_sweep"):
        with ThreadPoolExecutor(max_workers=n_fit_threads) as executor:
            futures = [executor.submit(_run_pivot, pivot) for pivot in pivots]
            for fut in as_completed(futures):
                fut.result()

        with batch_lock:
            tail_batch = list(pending_batch)
            pending_batch.clear()
        _flush_batch(tail_batch)

    total_elapsed = time.perf_counter() - total_start
    total_polled_peak = total_poller.stop()
    with _METRICS_LOCK:
        total_peak, overall_peak = telemetry._merge_peak_locked("total", total_polled_peak)
    telemetry.write_summary_line("total", total_elapsed, total_peak, overall_peak_bytes=overall_peak)
    _log(
        "telemetry",
        f"Total time={total_elapsed:.3f}s; "
        f"peak RSS={_format_bytes(total_peak)} "
        f"(overall peak={_format_bytes(overall_peak)}).",
    )
    return str(out_dir)