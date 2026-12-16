"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
import json
from numbers import Integral
import os
from pathlib import Path
import resource
import sys
import threading
import time
from queue import Queue
import pandas as pd

from brightify import data_augmentation
from brightify import data_comparison



_WEIGHT_COL = "weight"

# ---------- BEGIN OF USER INPUT ------------------------------------------

@dataclass
class SweepConfig:
    """Configuration for MCPL subsampling, KDSource fitting, resampling, and comparison."""

    # I/O configuration
    output_directory: Path | None = None
    results_filename: str = "comparisons.csv"

    # Input file & particle selection
    input_mcpl_path: Path | None = None
    # Chunk size used when streaming input MCPL before filtering/concatenating.
    input_chunk_size: int = 100_000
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
    random_seed: int = 42
    bandwidth_methods: list[str] = field(default_factory=lambda: ["silv", "knn", "mlcv"])
    kernels: list[str] = field(default_factory=lambda: ["box", "epa", "gaussian"])

    # Optional per-(subsample size, bandwidth method, kernel) fit settings.
    fit_overrides: dict[tuple[int, str, str], dict[str, object]] = field(default_factory=dict)
    fit_verbose: bool = True

    resample_verbose: bool = True

    # Comparison parameters forwarded to data_comparison.evaluate_pivots_against_reference
    comparison_columns: list[str] = field(
        default_factory=lambda: ["ekin", "x", "y", "z", "ux", "uy", "uz"]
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
    comparison_verbose: bool = True

    # Shared worker limit for parallel fitting and pivot comparison (1 = sequential).
    max_workers: int | None = 1

    # Memory sampling interval in seconds while tracking stage peak RSS.
    memory_poll_interval: float = 0.05


# ---------- END OF USER INPUT --------------------------------------------

_LOG_LOCK = threading.Lock()
_METRICS_LOCK = threading.RLock()
_TELEMETRY_FILE_LOCK = threading.Lock()


def _log(stage: str, message: str, worker: int | None = None) -> None:
    worker_prefix = f"[w{worker}]" if worker is not None else ""
    with _LOG_LOCK:
        print(f"[{stage}]{worker_prefix} {message}", flush=True)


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


def _os_peak_rss_bytes() -> int | None:
    if hasattr(resource, "getrusage"):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if rss > 0:
            if sys.platform == "darwin":
                return int(rss)
            return int(rss) * 1024
    return None


def _current_rss_bytes() -> int | None:
    statm_path = Path("/proc/self/statm")
    try:
        if statm_path.is_file():
            parts = statm_path.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                if rss_pages > 0 and page_size > 0:
                    return rss_pages * int(page_size)
    except OSError:
        pass
    return _os_peak_rss_bytes()


class _RssPoller(threading.Thread):
    def __init__(self, interval: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.interval = max(0.005, float(interval))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._peak_bytes: int | None = _current_rss_bytes()

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            sample = _current_rss_bytes()
            if sample is not None:
                with self._lock:
                    if self._peak_bytes is None or sample > self._peak_bytes:
                        self._peak_bytes = sample

    def peak_bytes(self) -> int | None:
        sample = _current_rss_bytes()
        with self._lock:
            if sample is not None and (self._peak_bytes is None or sample > self._peak_bytes):
                self._peak_bytes = sample
            return self._peak_bytes

    def stop(self) -> int | None:
        self._stop_event.set()
        self.join(timeout=max(0.2, self.interval * 4))
        return self.peak_bytes()


@dataclass
class SweepReport:
    results_path: Path
    timings_seconds: dict[str, float] = field(default_factory=dict)
    task_timings_seconds: dict[str, float] = field(default_factory=dict)
    step_telemetry: list[dict[str, object]] = field(default_factory=list)
    peak_memory_bytes: int | None = None
    peak_memory_by_stage_bytes: dict[str, int | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.results_path = Path(self.results_path)

    def __fspath__(self) -> str:
        return os.fspath(self.results_path)

    def __str__(self) -> str:
        return str(self.results_path)

    def to_dict(self) -> dict[str, object]:
        return {
            "results_path": str(self.results_path),
            "timings_seconds": dict(self.timings_seconds),
            "task_timings_seconds": dict(self.task_timings_seconds),
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_human": _format_bytes(self.peak_memory_bytes),
            "peak_memory_by_stage_bytes": dict(self.peak_memory_by_stage_bytes),
            "peak_memory_by_stage_human": {
                stage: _format_bytes(mem)
                for stage, mem in self.peak_memory_by_stage_bytes.items()
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary_df(self) -> pd.DataFrame:
        stages = list(
            dict.fromkeys(
                [*self.timings_seconds.keys(), *self.peak_memory_by_stage_bytes.keys()]
            )
        )
        rows = []
        for stage in stages:
            mem = self.peak_memory_by_stage_bytes.get(stage)
            rows.append(
                {
                    "stage": stage,
                    "duration_seconds": self.timings_seconds.get(stage),
                    "peak_memory_bytes": mem,
                    "peak_memory_human": _format_bytes(mem),
                }
            )
        return pd.DataFrame(rows)

    def steps_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.step_telemetry)

def _append_telemetry_record(telemetry_path: Path | None, record: dict[str, object]) -> None:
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
        self.timings_seconds: dict[str, float] = {}
        self.task_timings_seconds: dict[str, float] = {}
        self.peak_memory_by_stage_bytes: dict[str, int | None] = {}
        self._overall_peak_bytes: int | None = _os_peak_rss_bytes() or _current_rss_bytes()
        self.step_telemetry: list[dict[str, object]] = []

    def record_step(
        self,
        stage: str,
        step: str,
        elapsed_seconds: float,
        worker: int | None = None,
        status: str = "ok",
    ) -> dict[str, object]:
        curr_rss = _current_rss_bytes()
        with _METRICS_LOCK:
            self.task_timings_seconds[step] = elapsed_seconds
            self._record_peak(stage, curr_rss)
            overall_peak = self._overall_peak_bytes
            record: dict[str, object] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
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
            self.step_telemetry.append(record)

        _append_telemetry_record(self.telemetry_path, record)
        _log(
            "telemetry",
            f"Step {step} ({status}) in {elapsed_seconds:.3f}s; RSS={_format_bytes(curr_rss)}.",
            worker=worker,
        )
        return record

    
    def write_summary_line(
        self,
        stage: str,
        duration_seconds: float,
        stage_peak_bytes: int | None,
    ) -> None:
        overall_peak = self.peak_memory_bytes()
        _append_telemetry_record(
            self.telemetry_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "duration_seconds": duration_seconds,
                "peak_memory_bytes": stage_peak_bytes,
                "peak_memory_human": _format_bytes(stage_peak_bytes),
                "overall_peak_memory_bytes": overall_peak,
                "overall_peak_memory_human": _format_bytes(overall_peak),
            },
        )

    def _record_peak(self, stage: str, polled_peak: int | None) -> int | None:
        os_peak = _os_peak_rss_bytes()
        curr_rss = _current_rss_bytes()
        stage_candidates = [v for v in (polled_peak, curr_rss, os_peak) if v is not None]
        stage_peak = max(stage_candidates) if stage_candidates else None

        with _METRICS_LOCK:
            overall_candidates = [
                v
                for v in (self._overall_peak_bytes, os_peak, curr_rss, polled_peak)
                if v is not None
            ]
            if overall_candidates:
                self._overall_peak_bytes = max(overall_candidates)

            prev_stage = self.peak_memory_by_stage_bytes.get(stage)
            if stage_peak is not None and (prev_stage is None or stage_peak > prev_stage):
                self.peak_memory_by_stage_bytes[stage] = stage_peak
            elif stage not in self.peak_memory_by_stage_bytes:
                self.peak_memory_by_stage_bytes[stage] = prev_stage

            return stage_peak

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
            stage_peak = self._record_peak(name, polled_peak)
            with _METRICS_LOCK:
                self.timings_seconds[name] = self.timings_seconds.get(name, 0.0) + elapsed
            self.write_summary_line(name, elapsed, stage_peak)
            _log(
                "telemetry",
                f"Stage {name!r} finished in {elapsed:.3f}s; "
                f"peak RSS={_format_bytes(stage_peak)} "
                f"(overall peak={_format_bytes(self._overall_peak_bytes)}).",
            )

    def record_task(self, name: str, elapsed_seconds: float) -> None:
        curr_rss = _current_rss_bytes()
        with _METRICS_LOCK:
            self.task_timings_seconds[name] = elapsed_seconds
            self._record_peak("fits", curr_rss)

    def peak_memory_bytes(self) -> int | None:
        candidates = [
            value
            for value in (
                self._overall_peak_bytes,
                _os_peak_rss_bytes(),
                _current_rss_bytes(),
            )
            if value is not None
        ]
        with _METRICS_LOCK:
            self._overall_peak_bytes = max(candidates) if candidates else None
            return self._overall_peak_bytes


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


def _comparison_combinations(cfg: SweepConfig) -> list[tuple[str, ...]]:
    columns = list(dict.fromkeys([*cfg.comparison_columns, *cfg.comparison_extra_columns]))
    requested_combinations: list[tuple[str, ...] | list[str]] = [(column,) for column in columns]
    requested_combinations.extend(combinations(columns, 2))
    requested_combinations.extend(cfg.comparison_extra_combinations)
    return data_comparison._normalize_combinations(
        requested_combinations,
        verbose=cfg.comparison_verbose,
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
    # Validate and compute projected columns upfront so empty filter results still validate formulas.
    target_cols = _required_comparison_columns(
        comparison_combinations, set(data_augmentation.ALL_MCPL_COLS_ORDERED)
    )
    filtered_chunks: list[pd.DataFrame] = []
    retained_count = 0
    range_filters = _input_filters(cfg)

    read_start = time.perf_counter()
    for chunk in data_augmentation.iter_df_chunks_from_mcpl(
        input_path,
        n=-1,
        chunk_size=cfg.input_chunk_size,
        columns=None,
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
    sample_df: pd.DataFrame, target_path: Path, output_directory: Path
) -> None:
    tmp_path = _staging_mcpl_path(output_directory, target_path)
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        data_augmentation.write_df_to_mcpl(sample_df, tmp_path, force=True)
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


def _validate_config(cfg: SweepConfig) -> None:
    if cfg.output_directory is None:
        raise ValueError("output_directory must not be None.")
    if cfg.input_mcpl_path is None:
        raise ValueError("input_mcpl_path must not be None.")
    input_path = Path(cfg.input_mcpl_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MCPL file does not exist: {input_path}")
    if (
        isinstance(cfg.input_chunk_size, bool)
        or not isinstance(cfg.input_chunk_size, Integral)
        or cfg.input_chunk_size <= 0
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
    if cfg.max_workers is not None and (
        isinstance(cfg.max_workers, bool)
        or not isinstance(cfg.max_workers, Integral)
        or cfg.max_workers <= 0
    ):
        raise ValueError("max_workers must be a positive integer or None.")
    if cfg.memory_poll_interval <= 0:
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
    cfg.fit_overrides = normalized_overrides

    if cfg.input_geometry is None and (
        cfg.input_importance is not None or cfg.input_scaling is not None
    ):
        raise ValueError("input_importance and input_scaling require input_geometry.")


def _fit_chain_for_size_and_method(
    cfg: SweepConfig,
    output_directory: Path,
    size: int,
    method: str,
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
        combination_overrides = cfg.fit_overrides.get((int(size), method, kernel), {})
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
                verbose=cfg.fit_verbose,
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


def run_sweep(cfg: SweepConfig) -> SweepReport:
    _validate_config(cfg)
    total_start = time.perf_counter()

    comparison_combinations = _comparison_combinations(cfg)
    input_path = Path(cfg.input_mcpl_path)  # type: ignore[arg-type]
    output_directory = Path(cfg.output_directory)  # type: ignore[arg-type]
    results_path = output_directory / cfg.results_filename
    output_directory.mkdir(parents=True, exist_ok=True)

    telemetry_path = results_path.with_name(f"{results_path.stem}_telemetry.jsonl")
    telemetry = _TelemetryTracker(
        poll_interval=cfg.memory_poll_interval,
        telemetry_path=telemetry_path,
    )

    with telemetry.stage("input"):
        _log("input", "Reading and filtering reference data in chunks.")
        input_df = _load_filtered_input_df(input_path, cfg, comparison_combinations)
        if input_df.empty:
            raise ValueError("No input particles remain after filtering and applying the cap.")
        resample_size = len(input_df)
        _log("input", f"Reference and resample size: {resample_size} particles.")
        for size in cfg.subsample_sizes:
            if size > resample_size:
                raise ValueError(
                    f"Subsample size {size} exceeds the selected input size {resample_size}."
                )

    with telemetry.stage("subsamples"):
        _log("subsamples", "Generating requested subsamples.")
        subsamples_created = 0
        subsamples_skipped = 0
        for size_index, size in enumerate(cfg.subsample_sizes):
            step_start = time.perf_counter()
            sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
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
            sample_seed = cfg.random_seed + size_index
            sample_df = input_df.sample(
                n=size,
                replace=False,
                random_state=sample_seed,
            )
            _atomic_write_subsample_mcpl(sample_df, sample_path, output_directory)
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

        if cfg.max_workers == 1:
            for size, method in fit_chains:
                c, s, f = _fit_chain_for_size_and_method(
                    cfg, output_directory, size, method, telemetry=telemetry, worker_index=None
                )
                fits_created += c
                fits_skipped += s
                fits_failed += f
        else:
            worker_pool = len(fit_chains) if cfg.max_workers is None else min(cfg.max_workers, len(fit_chains))
            worker_ids: Queue[int] = Queue()
            for wid in range(1, max(1, worker_pool) + 1):
                worker_ids.put(wid)

            def _submit_chain(size: int, method: str):
                wid = worker_ids.get()
                try:
                    return _fit_chain_for_size_and_method(
                        cfg,
                        output_directory,
                        size,
                        method,
                        telemetry=telemetry,
                        worker_index=wid,
                    )
                finally:
                    worker_ids.put(wid)

            with ThreadPoolExecutor(max_workers=cfg.max_workers) as executor:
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
                    model_path = output_directory / f"{stem}.xml"
                    resample_path = output_directory / f"{stem}_resampled.mcpl.gz"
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
                            output_directory=output_directory,
                            verbose=cfg.resample_verbose,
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
        available_pivots: list[tuple[Path, dict[str, object]]] = []
        for method in cfg.bandwidth_methods:
            for kernel in cfg.kernels:
                for size in cfg.subsample_sizes:
                    resample_path = (
                        output_directory
                        / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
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

        if available_pivots:
            resample_paths = [p for p, _ in available_pivots]
            pivot_meta = [m for _, m in available_pivots]
            data_comparison.evaluate_pivots_against_reference(
                pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                    resample_paths,
                    columns=set(input_df.columns),
                    chunk_size=cfg.input_chunk_size,
                ),
                reference_df=input_df,
                columns=comparison_combinations,
                metrics=cfg.comparison_metrics,
                pivot_as_q=True,
                scaling_factor=cfg.comparison_scaling_factor,
                max_workers=cfg.max_workers,
                verbose=cfg.comparison_verbose,
                csv_path=results_path,
                csv_metadata=pivot_meta,
            )
        else:
            _log("comparison", "WARNING: No resampled pivot files available.")

    telemetry.timings_seconds["total"] = time.perf_counter() - total_start
    peak_bytes = telemetry.peak_memory_bytes()
    with _METRICS_LOCK:
        telemetry.peak_memory_by_stage_bytes["total"] = peak_bytes
    telemetry.write_summary_line("total", telemetry.timings_seconds["total"], peak_bytes)
    _log(
        "telemetry",
        f"Total time={telemetry.timings_seconds['total']:.3f}s; "
        f"peak RSS={_format_bytes(peak_bytes)}.",
    )
    return SweepReport(
        results_path,
        timings_seconds=telemetry.timings_seconds,
        task_timings_seconds=telemetry.task_timings_seconds,
        step_telemetry=telemetry.step_telemetry,
        peak_memory_bytes=peak_bytes,
        peak_memory_by_stage_bytes=telemetry.peak_memory_by_stage_bytes,
    )