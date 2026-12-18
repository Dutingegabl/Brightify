"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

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
import pandas as pd
from collections.abc import Callable
import shutil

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

_LOG_LOCK = threading.Lock()
_METRICS_LOCK = threading.RLock()
_TELEMETRY_FILE_LOCK = threading.Lock()
_STDOUT_ORIG = sys.stdout
_FD_REDIRECT_LOCK = threading.Lock()

PostResampleHook = Callable[[int, str, str, Path, Path, Path], None]

_COMPARISON_KEY_COLS = ("subsample_size", "bandwidth_method", "kernel")
_COMPARISONS_IO_LOCK = threading.Lock()


def _pivot_key(meta: dict[str, object]) -> tuple[int, str, str]:
    return (
        int(meta["subsample_size"]),  # type: ignore[arg-type]
        str(meta["bandwidth_method"]),
        str(meta["kernel"]),
    )


def _read_csv_if_nonempty(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return df if not df.empty else None


def _existing_comparison_keys(df: pd.DataFrame | None) -> set[tuple[int, str, str]]:
    if df is None or df.empty:
        return set()
    if not set(_COMPARISON_KEY_COLS).issubset(df.columns):
        return set()
    keys: set[tuple[int, str, str]] = set()
    for row in df[list(_COMPARISON_KEY_COLS)].itertuples(index=False, name=None):
        size_val, method_val, kernel_val = row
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
        # Deduplicate exact duplicate rows; if a single pivot produced multiple
        # metric/column rows, keep all distinct rows for that pivot.
        merged = merged.drop_duplicates().reset_index(drop=True)
    return merged


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".tmp_{target_path.name}"
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def _load_all_existing_comparisons(
    results_path: Path,
    staging_csv_dir: Path | None = None,
) -> pd.DataFrame | None:
    frames: list[pd.DataFrame] = []
    main_df = _read_csv_if_nonempty(results_path)
    if main_df is not None:
        frames.append(main_df)
    if staging_csv_dir is not None and staging_csv_dir.is_dir():
        for part_path in sorted(staging_csv_dir.glob("comparisons_n*.csv")):
            part_df = _read_csv_if_nonempty(part_path)
            if part_df is not None:
                frames.append(part_df)
    if not frames:
        return None
    return _merge_comparison_frames(frames)


def _persist_comparisons_locked(
    results_path: Path,
    new_frames: list[pd.DataFrame],
    staging_csv_dir: Path | None = None,
) -> None:
    with _COMPARISONS_IO_LOCK:
        existing = _load_all_existing_comparisons(results_path, staging_csv_dir)
        combined = _merge_comparison_frames(
            [*( [existing] if existing is not None else [] ), *new_frames]
        )
        if not combined.empty:
            _atomic_write_csv(combined, results_path)




def _validate_slim_options(slim_mode: bool, n_slim: int) -> int:
    if not isinstance(slim_mode, bool):
        raise TypeError("slim_mode must be a bool.")
    if isinstance(n_slim, bool) or not isinstance(n_slim, Integral) or n_slim <= 0:
        raise ValueError("n_slim must be a positive integer.")
    return int(n_slim)


def _merge_comparison_csvs(part_paths: list[Path], output_csv: Path) -> None:
    frames: list[pd.DataFrame] = []
    for path in part_paths:
        if path.is_file():
            frames.append(pd.read_csv(path))
    if not frames:
        return
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(output_csv, index=False)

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
    """Return current RSS in bytes for a specific PID on Linux, or None if unavailable."""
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
    """Return direct child PIDs for `pid` on Linux using /proc task children."""
    children: list[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    try:
        for tid_entry in task_dir.iterdir():
            children_path = tid_entry / "children"
            try:
                raw = children_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if not raw:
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
    """Return all live descendant PIDs under `root_pid` (excluding `root_pid` itself)."""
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
    """Sum current live RSS across `root_pid` and all active descendant processes."""
    pid = os.getpid() if root_pid is None else root_pid
    total = 0
    found_any = False

    for target_pid in [pid, *_descendant_pids(pid)]:
        rss = _process_rss_bytes(target_pid)
        if rss is not None:
            total += rss
            found_any = True

    if found_any:
        return total
    return _current_rss_bytes()


def _os_peak_rss_bytes() -> int | None:
    if not hasattr(resource, "getrusage"):
        return None
    scale = 1 if sys.platform == "darwin" else 1024
    peaks: list[int] = []

    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if self_rss > 0:
        peaks.append(int(self_rss) * scale)

    if hasattr(resource, "RUSAGE_CHILDREN"):
        child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if child_rss > 0:
            peaks.append(int(child_rss) * scale)

    return max(peaks) if peaks else None


def _current_rss_bytes() -> int | None:
    rss = _process_rss_bytes(os.getpid())
    if rss is not None:
        return rss
    return _os_peak_rss_bytes()


class _RssPoller(threading.Thread):
    def __init__(self, interval: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.interval = max(0.005, float(interval))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._peak_bytes: int | None = _tree_rss_bytes()

    def _sample_tree(self) -> int | None:
        live_tree = _tree_rss_bytes()
        os_peak = _os_peak_rss_bytes()
        candidates = [v for v in (live_tree, os_peak) if v is not None]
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


def _write_telemetry_record(
    telemetry_path: Path | None,
    record: dict[str, object],
    *,
    truncate: bool = False,
) -> None:
    if telemetry_path is None:
        return
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record) + "\n"
    mode = "w" if truncate else "a"
    with _TELEMETRY_FILE_LOCK:
        with open(telemetry_path, mode, encoding="utf-8") as handle:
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
    chunk_size: int | None = None,
) -> pd.DataFrame:
    target_cols = _required_comparison_columns(
        comparison_combinations, set(data_augmentation.ALL_MCPL_COLS_ORDERED)
    )
    filtered_chunks: list[pd.DataFrame] = []
    retained_count = 0
    range_filters = _input_filters(cfg)
    effective_chunk_size = (
        chunk_size
        if chunk_size is not None
        else getattr(cfg, "input_chunk_size", 100_000)
    )

    read_start = time.perf_counter()
    for chunk in data_augmentation.iter_df_chunks_from_mcpl(
        input_path,
        n=cfg.input_particle_cap if cfg.input_particle_cap is not None else -1,
        chunk_size=effective_chunk_size,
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


def _normalize_override_key(key: object) -> tuple[int, str, str]:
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
    return output_directory / f".tmp_{target_path.name}"


def _atomic_write_subsample_mcpl(
    sample_df: pd.DataFrame, target_path: Path, output_directory: Path, verbose=True,
) -> None:
    tmp_path = _staging_mcpl_path(output_directory, target_path)
    if tmp_path.exists():
        tmp_path.unlink()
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
    if tmp_path.exists():
        tmp_path.unlink()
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


def _validate_config(
    cfg: SweepConfig,
    output_directory: Path | None,
    input_chunk_size: int,
    max_workers: int | None,
    memory_poll_interval: float,
) -> dict[tuple[int, str, str], dict[str, object]]:
    if output_directory is None:
        raise ValueError("output_directory must not be None.")
    if cfg.input_mcpl_path is None:
        raise ValueError("input_mcpl_path must not be None.")
    input_path = Path(cfg.input_mcpl_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MCPL file does not exist: {input_path}")
    if (
        isinstance(input_chunk_size, bool)
        or not isinstance(input_chunk_size, Integral)
        or input_chunk_size <= 0
    ):
        raise ValueError("input_chunk_size must be a positive integer.")
    if cfg.input_particle_cap is not None and (
        isinstance(cfg.input_particle_cap, bool)
        or not isinstance(cfg.input_particle_cap, Integral)
        or cfg.input_particle_cap <= 0
    ):
        raise ValueError("input_particle_cap must be a positive integer or None.")
    if not cfg.subsample_sizes or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
        for size in cfg.subsample_sizes
    ):
        raise ValueError("subsample_sizes must contain positive integers.")
    if not cfg.bandwidth_methods or not cfg.kernels:
        raise ValueError("bandwidth_methods and kernels must not be empty.")
    if max_workers is not None and (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, Integral)
        or max_workers <= 0
    ):
        raise ValueError("max_workers must be a positive integer or None.")
    if memory_poll_interval <= 0:
        raise ValueError("memory_poll_interval must be positive.")

    valid_combinations = {
        (int(size), method, kernel)
        for size in cfg.subsample_sizes
        for method in cfg.bandwidth_methods
        for kernel in cfg.kernels
    }
    normalized_overrides: dict[tuple[int, str, str], dict[str, object]] = {}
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


def _fit_chain_for_size_and_method(
    cfg: SweepConfig,
    output_directory: Path,
    size: int,
    method: str,
    verbose: bool = True,
    fit_overrides: dict[tuple[int, str, str], dict[str, object]] | None = None,
    telemetry: _TelemetryTracker | None = None,
    worker_index: int | None = None,
) -> tuple[int, int, int]:
    sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
    created = 0
    skipped = 0
    failed = 0
    previous_successful_fit: Path | None = None

    for kernel in cfg.kernels:
        stem = _model_name(size, method, kernel)
        model_path = output_directory / f"{stem}.xml"
        bw_path = output_directory / f"{stem}.bws"

        fit_options: dict[str, object] = {
            "scaling": cfg.input_scaling,
            "importance": cfg.input_importance,
        }
        overrides_map = fit_overrides if fit_overrides is not None else cfg.fit_overrides
        combination_overrides = overrides_map.get((int(size), method, kernel), {})
        if previous_successful_fit is not None:
            fit_options.update(
                {
                    "copy_from_xml_path": previous_successful_fit,
                    "copy_fields": ["BW"],
                }
            )
        fit_options.update(
            {
                name: value
                for name, value in combination_overrides.items()
                if name != "bw_kwargs"
            }
        )
        bw_kwargs = dict(combination_overrides.get("bw_kwargs", {}))
        if method in {"auto", "mlcv"}:
            bw_kwargs.setdefault("show", False)
        if bw_kwargs:
            fit_options["bw_kwargs"] = bw_kwargs

        step_start = time.perf_counter()
        if model_path.is_file():
            skipped += 1
            _log(
                "fits",
                f"Skipping existing model: size={size}, method={method}, "
                f"kernel={kernel}, model={model_path}.",
            )
            previous_successful_fit = model_path
            if telemetry is not None:
                telemetry.record_step(
                    "fits",
                    f"fit:{stem}",
                    time.perf_counter() - step_start,
                    worker=worker_index,
                    status="skipped",
                )
            continue

        _log(
            "fits",
            f"Fitting size={size}, method={method}, kernel={kernel}; "
            f"input={sample_path}, model={model_path}, bw_file={bw_path}.",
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
        except Exception as exc:
            failed += 1
            fit_elapsed = time.perf_counter() - step_start
            if telemetry is not None:
                telemetry.record_step(
                    "fits",
                    f"fit:{stem}",
                    fit_elapsed,
                    worker=worker_index,
                    status="failed",
                )
            _log(
                "fits",
                f"WARNING: Fit failed for size={size}, method={method}, "
                f"kernel={kernel}: {exc}",
            )
            continue

        fit_elapsed = time.perf_counter() - step_start
        if telemetry is not None:
            telemetry.record_step(
                "fits",
                f"fit:{stem}",
                fit_elapsed,
                worker=worker_index,
                status="created",
            )
        created += 1
        _log("fits", f"Finished model: {model_xml_path} ({fit_elapsed:.3f}s)")
        previous_successful_fit = Path(model_xml_path)

    return created, skipped, failed


def run_sweep(
    cfg: SweepConfig,
    output_directory: Path | None = None,
    max_workers: int | None = 1,
    subsample_verbose: bool = True,
    fit_verbose: bool = True,
    resample_verbose: bool = True,
    comparison_verbose: bool = True,
    memory_poll_interval: float = 0.05,
    input_chunk_size: int = 100_000,
    slim_mode: bool = False,
    n_slim: int = 1,
    post_resample_hook: PostResampleHook | None = None,
    cleanup_resampled_in_slim_mode: bool = True,
    cleanup_subsamples_in_slim_mode: bool = False,
    cleanup_only_on_success: bool = False,
) -> str:
    normalized_overrides = _validate_config(
        cfg,
        output_directory=output_directory,
        input_chunk_size=input_chunk_size,
        max_workers=max_workers,
        memory_poll_interval=memory_poll_interval,
    )
    slim_concurrency = _validate_slim_options(slim_mode, n_slim)

    total_start = time.perf_counter()
    total_poller = _RssPoller(interval=memory_poll_interval)
    total_poller.start()

    comparison_combinations = _comparison_combinations(cfg, verbose=comparison_verbose)
    input_path = Path(cfg.input_mcpl_path)  # type: ignore[arg-type]
    out_dir = Path(output_directory)  # type: ignore[arg-type]
    results_path = out_dir / "comparisons.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    telemetry_path = results_path.with_name("telemetry.jsonl")
    telemetry = _TelemetryTracker(
        poll_interval=memory_poll_interval,
        telemetry_path=telemetry_path,
    )

    with telemetry.stage("input"):
        _log("input", "Reading and filtering reference data in chunks.")
        input_df = _load_filtered_input_df(
            input_path,
            cfg,
            comparison_combinations,
            telemetry=telemetry,
            chunk_size=input_chunk_size,
        )
        if input_df.empty:
            raise ValueError("No input particles remain after filtering and applying the cap.")
        resample_size = len(input_df)
        _log("input", f"Reference and resample size: {resample_size} particles.")
        for size in cfg.subsample_sizes:
            if size > resample_size:
                raise ValueError(
                    f"Subsample size {size} exceeds the selected input size {resample_size}."
                )

    if not slim_mode:
        with telemetry.stage("subsamples"):
            _log("subsamples", "Generating requested subsamples.")
            subsamples_created = 0
            subsamples_skipped = 0
            for size_index, size in enumerate(cfg.subsample_sizes):
                step_start = time.perf_counter()
                sample_path = out_dir / f"subsample_n{size}.mcpl.gz"
                if sample_path.is_file():
                    subsamples_skipped += 1
                    _log("subsamples", f"Skipping existing subsample: {sample_path}")
                    telemetry.record_step(
                        "subsamples",
                        f"subsample_n{size}",
                        time.perf_counter() - step_start,
                        status="skipped",
                    )
                    continue
                sample_seed = cfg.subsample_seed + size_index
                sample_df = input_df.sample(
                    n=size,
                    replace=False,
                    random_state=sample_seed,
                )
                _atomic_write_subsample_mcpl(
                    sample_df,
                    sample_path,
                    out_dir,
                    verbose=subsample_verbose,
                )
                del sample_df
                subsamples_created += 1
                _log("subsamples", f"Finished: {sample_path}")
                telemetry.record_step(
                    "subsamples",
                    f"subsample_n{size}",
                    time.perf_counter() - step_start,
                    status="created",
                )
            _log(
                "subsamples",
                f"Done: {subsamples_created} created, {subsamples_skipped} already present.",
            )

        with telemetry.stage("fits"):
            _log("fits", "Fitting requested models.")
            fits_created = 0
            fits_skipped = 0
            fits_failed = 0
            fit_chains = [
                (size, method)
                for size in cfg.subsample_sizes
                for method in cfg.bandwidth_methods
            ]

            if max_workers == 1:
                for size, method in fit_chains:
                    c, s, f = _fit_chain_for_size_and_method(
                        cfg,
                        out_dir,
                        size,
                        method,
                        verbose=fit_verbose,
                        fit_overrides=normalized_overrides,
                        telemetry=telemetry,
                        worker_index=None,
                    )
                    fits_created += c
                    fits_skipped += s
                    fits_failed += f
            else:
                worker_pool = (
                    len(fit_chains)
                    if max_workers is None
                    else min(max_workers, len(fit_chains))
                )
                worker_ids: Queue[int] = Queue()
                for wid in range(1, max(1, worker_pool) + 1):
                    worker_ids.put(wid)

                def _submit_chain(size: int, method: str):
                    wid = worker_ids.get()
                    try:
                        return _fit_chain_for_size_and_method(
                            cfg,
                            out_dir,
                            size,
                            method,
                            verbose=fit_verbose,
                            fit_overrides=normalized_overrides,
                            telemetry=telemetry,
                            worker_index=wid,
                        )
                    finally:
                        worker_ids.put(wid)

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(_submit_chain, size, method)
                        for size, method in fit_chains
                    ]
                    for future in as_completed(futures):
                        c, s, f = future.result()
                        fits_created += c
                        fits_skipped += s
                        fits_failed += f

            _log(
                "fits",
                f"Done: {fits_created} fitted, {fits_skipped} already present, "
                f"{fits_failed} failed.",
            )

        with telemetry.stage("resampling"):
            _log("resampling", "Resampling fitted models.")
            resamples_created = 0
            resamples_skipped = 0
            resamples_failed = 0
            for size in cfg.subsample_sizes:
                for method in cfg.bandwidth_methods:
                    for kernel in cfg.kernels:
                        stem = _model_name(size, method, kernel)
                        model_path = out_dir / f"{stem}.xml"
                        resample_path = out_dir / f"{stem}_resampled.mcpl.gz"
                        resample_start = time.perf_counter()
                        if resample_path.is_file():
                            resamples_skipped += 1
                            telemetry.record_step(
                                "resampling",
                                f"resample:{stem}",
                                time.perf_counter() - resample_start,
                                status="skipped",
                            )
                            continue
                        if not model_path.is_file():
                            resamples_failed += 1
                            _log("resampling", f"WARNING: Model file missing: {model_path}")
                            telemetry.record_step(
                                "resampling",
                                f"resample:{stem}",
                                time.perf_counter() - resample_start,
                                status="missing_model",
                            )
                            continue
                        try:
                            _atomic_resample_mcpl(
                                model_path=model_path,
                                target_path=resample_path,
                                amount=resample_size,
                                output_directory=out_dir,
                                verbose=resample_verbose,
                            )
                        except Exception as exc:
                            resamples_failed += 1
                            telemetry.record_step(
                                "resampling",
                                f"resample:{stem}",
                                time.perf_counter() - resample_start,
                                status="failed",
                            )
                            _log("resampling", f"WARNING: Resample failed for {stem}: {exc}")
                            continue
                        resample_elapsed = time.perf_counter() - resample_start
                        telemetry.record_step(
                            "resampling",
                            f"resample:{stem}",
                            resample_elapsed,
                            status="created",
                        )
                        resamples_created += 1

        with telemetry.stage("comparison"):
            staging_csv_dir = out_dir / ".slim_comparisons"
            existing_df = _load_all_existing_comparisons(results_path, staging_csv_dir)
            done_keys = _existing_comparison_keys(existing_df)

            available_pivots: list[tuple[Path, dict[str, object]]] = []
            skipped_comparisons = 0
            for method in cfg.bandwidth_methods:
                for kernel in cfg.kernels:
                    for size in cfg.subsample_sizes:
                        key = (int(size), str(method), str(kernel))
                        if key in done_keys:
                            skipped_comparisons += 1
                            continue
                        resample_path = (
                            out_dir / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
                        )
                        if resample_path.is_file():
                            available_pivots.append(
                                (
                                    resample_path,
                                    {
                                        "subsample_size": size,
                                        "bandwidth_method": method,
                                        "kernel": kernel,
                                    },
                                )
                            )
                        else:
                            _log(
                                "comparison",
                                f"WARNING: Excluding missing resampled pivot: {resample_path}",
                            )

            if skipped_comparisons:
                _log(
                    "comparison",
                    f"Skipping {skipped_comparisons} already-evaluated pivot(s).",
                )

            if available_pivots:
                delta_csv = out_dir / ".tmp_comparisons_delta.csv"
                try:
                    data_comparison.evaluate_pivots_against_reference(
                        pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                            [p for p, _ in available_pivots],
                            columns=set(input_df.columns),
                            chunk_size=input_chunk_size,
                        ),
                        reference_df=input_df,
                        columns=comparison_combinations,
                        metrics=cfg.comparison_metrics,
                        pivot_as_q=True,
                        scaling_factor=cfg.comparison_scaling_factor,
                        max_workers=max_workers,
                        verbose=comparison_verbose,
                        csv_path=delta_csv,
                        csv_metadata=[m for _, m in available_pivots],
                    )
                    delta_df = _read_csv_if_nonempty(delta_csv)
                    if delta_df is not None:
                        _persist_comparisons_locked(
                            results_path,
                            [delta_df],
                            staging_csv_dir=staging_csv_dir,
                        )
                finally:
                    if delta_csv.exists():
                        delta_csv.unlink()
            elif existing_df is not None and not results_path.is_file():
                _persist_comparisons_locked(results_path, [], staging_csv_dir=staging_csv_dir)
            elif not done_keys:
                _log("comparison", "WARNING: No resampled pivot files available.")

    else:
        staging_csv_dir = out_dir / ".slim_comparisons"
        staging_csv_dir.mkdir(parents=True, exist_ok=True)
        worker_pool = min(slim_concurrency, len(cfg.subsample_sizes))
        worker_ids: Queue[int] = Queue()
        for wid in range(1, max(1, worker_pool) + 1):
            worker_ids.put(wid)

        size_to_index = {size: idx for idx, size in enumerate(cfg.subsample_sizes)}
        part_lock = threading.Lock()

        def _process_single_size(size: int) -> None:
            wid = worker_ids.get()
            sample_path = out_dir / f"subsample_n{size}.mcpl.gz"
            resample_paths_for_size: list[tuple[Path, Path, str, str]] = []
            comparison_succeeded = False
            try:
                with telemetry.stage(f"slim_n{size}"):
                    expected_keys = {
                        (int(size), str(method), str(kernel))
                        for method in cfg.bandwidth_methods
                        for kernel in cfg.kernels
                    }
                    with _COMPARISONS_IO_LOCK:
                        existing_all = _load_all_existing_comparisons(
                            results_path, staging_csv_dir
                        )
                    done_keys = _existing_comparison_keys(existing_all)
                    part_csv = staging_csv_dir / f"comparisons_n{size}.csv"

                    if expected_keys.issubset(done_keys):
                        _log(
                            "comparison",
                            f"Skipping already-evaluated size={size}.",
                            worker=wid,
                        )
                        comparison_succeeded = True
                        return

                    # 1. Subsample
                    step_start = time.perf_counter()
                    if not sample_path.is_file():
                        sample_seed = cfg.subsample_seed + size_to_index[size]
                        sample_df = input_df.sample(
                            n=size,
                            replace=False,
                            random_state=sample_seed,
                        )
                        _atomic_write_subsample_mcpl(
                            sample_df,
                            sample_path,
                            out_dir,
                            verbose=subsample_verbose,
                        )
                        del sample_df
                        telemetry.record_step(
                            "subsamples",
                            f"subsample_n{size}",
                            time.perf_counter() - step_start,
                            worker=wid,
                            status="created",
                        )
                    else:
                        telemetry.record_step(
                            "subsamples",
                            f"subsample_n{size}",
                            time.perf_counter() - step_start,
                            worker=wid,
                            status="skipped",
                        )

                    # 2. Fit all bandwidth/kernel chains for this subsample size
                    for method in cfg.bandwidth_methods:
                        _fit_chain_for_size_and_method(
                            cfg,
                            out_dir,
                            size,
                            method,
                            verbose=fit_verbose,
                            fit_overrides=normalized_overrides,
                            telemetry=telemetry,
                            worker_index=wid,
                        )

                    # 3. Resample all models for this size
                    available_pivots: list[tuple[Path, dict[str, object]]] = []
                    for method in cfg.bandwidth_methods:
                        for kernel in cfg.kernels:
                            stem = _model_name(size, method, kernel)
                            model_path = out_dir / f"{stem}.xml"
                            resample_path = out_dir / f"{stem}_resampled.mcpl.gz"
                            resample_paths_for_size.append(
                                (resample_path, model_path, method, kernel)
                            )
                            resample_start = time.perf_counter()
                            if resample_path.is_file():
                                telemetry.record_step(
                                    "resampling",
                                    f"resample:{stem}",
                                    time.perf_counter() - resample_start,
                                    worker=wid,
                                    status="skipped",
                                )
                            elif not model_path.is_file():
                                _log(
                                    "resampling",
                                    f"WARNING: Model file missing: {model_path}",
                                    worker=wid,
                                )
                                telemetry.record_step(
                                    "resampling",
                                    f"resample:{stem}",
                                    time.perf_counter() - resample_start,
                                    worker=wid,
                                    status="missing_model",
                                )
                                continue
                            else:
                                try:
                                    _atomic_resample_mcpl(
                                        model_path=model_path,
                                        target_path=resample_path,
                                        amount=resample_size,
                                        output_directory=out_dir,
                                        verbose=resample_verbose,
                                    )
                                    telemetry.record_step(
                                        "resampling",
                                        f"resample:{stem}",
                                        time.perf_counter() - resample_start,
                                        worker=wid,
                                        status="created",
                                    )
                                except Exception as exc:
                                    telemetry.record_step(
                                        "resampling",
                                        f"resample:{stem}",
                                        time.perf_counter() - resample_start,
                                        worker=wid,
                                        status="failed",
                                    )
                                    _log(
                                        "resampling",
                                        f"WARNING: Resample failed for {stem}: {exc}",
                                        worker=wid,
                                    )
                                    continue

                            key = (int(size), str(method), str(kernel))
                            if key in done_keys:
                                continue
                            if resample_path.is_file():
                                available_pivots.append(
                                    (
                                        resample_path,
                                        {
                                            "subsample_size": size,
                                            "bandwidth_method": method,
                                            "kernel": kernel,
                                        },
                                    )
                                )

                    # 4. Extra processing hook before comparison / cleanup
                    if post_resample_hook is not None:
                        for resample_path, model_path, method, kernel in resample_paths_for_size:
                            if resample_path.is_file():
                                post_resample_hook(
                                    size,
                                    method,
                                    kernel,
                                    resample_path,
                                    model_path,
                                    out_dir,
                                )

                    # 5. Comparison for this subsample size
                    if available_pivots:
                        data_comparison.evaluate_pivots_against_reference(
                            pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                                [p for p, _ in available_pivots],
                                columns=set(input_df.columns),
                                chunk_size=input_chunk_size,
                            ),
                            reference_df=input_df,
                            columns=comparison_combinations,
                            metrics=cfg.comparison_metrics,
                            pivot_as_q=True,
                            scaling_factor=cfg.comparison_scaling_factor,
                            max_workers=1,
                            verbose=comparison_verbose,
                            csv_path=part_csv,
                            csv_metadata=[m for _, m in available_pivots],
                        )
                        part_df = _read_csv_if_nonempty(part_csv)
                        with part_lock:
                            if part_df is not None:
                                _persist_comparisons_locked(results_path, [part_df])
                        comparison_succeeded = True
                    elif expected_keys.issubset(done_keys):
                        comparison_succeeded = True
                    else:
                        _log(
                            "comparison",
                            f"WARNING: No resampled pivot files available for size={size}.",
                            worker=wid,
                        )
            finally:
                should_cleanup = cleanup_resampled_in_slim_mode and (
                    comparison_succeeded or not cleanup_only_on_success
                )
                if should_cleanup:
                    for resample_path, _, _, _ in resample_paths_for_size:
                        if resample_path.is_file():
                            resample_path.unlink()
                if cleanup_subsamples_in_slim_mode and sample_path.is_file():
                    sample_path.unlink()
                worker_ids.put(wid)

        with telemetry.stage("slim_pipeline"):
            with ThreadPoolExecutor(max_workers=worker_pool) as executor:
                futures = [
                    executor.submit(_process_single_size, size)
                    for size in cfg.subsample_sizes
                ]
                for future in as_completed(futures):
                    future.result()

            _persist_comparisons_locked(
                results_path, [], staging_csv_dir=staging_csv_dir
            )

    total_elapsed = time.perf_counter() - total_start
    total_polled_peak = total_poller.stop()
    with _METRICS_LOCK:
        total_peak, overall_peak = telemetry._merge_peak_locked("total", total_polled_peak)
    telemetry.write_summary_line(
        "total",
        total_elapsed,
        total_peak,
        overall_peak_bytes=overall_peak,
    )
    _log(
        "telemetry",
        f"Total time={total_elapsed:.3f}s; "
        f"peak RSS={_format_bytes(total_peak)} "
        f"(overall peak={_format_bytes(overall_peak)}).",
    )
    return str(out_dir)