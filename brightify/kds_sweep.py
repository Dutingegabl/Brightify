"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from itertools import combinations
from numbers import Integral
import os
from pathlib import Path
import resource
import sys
import threading
import time

from brightify import data_augmentation
from brightify import data_comparison


# ---------- BEGIN OF USER INPUT ------------------------------------------

@dataclass
class SweepConfig:
    """Configuration for MCPL subsampling, KDSource fitting, resampling, and comparison."""

    # I/O configuration
    output_directory: Path = Path("./kds_sweep")
    results_filename: str = "kds_comparisons.csv"

    # Input file & particle selection
    input_mcpl_path: Path = Path("./examples/uniform/output.mcpl.gz")
    # "n", "e" or "p". Filters mixed-particle input before applying the cap.
    input_particle_type: str = "n"
    input_j: int = 1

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

    # Comparison parameters forwarded to data_comparison.evaluate_pivots_against_reference
    comparison_columns: list[str] = field(default_factory=lambda: ["x*y"])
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

def _log(stage: str, message: str) -> None:
    with _LOG_LOCK:
        print(f"[{stage}] {message}", flush=True)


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
    """Return process peak RSS in bytes via getrusage when supported."""
    if hasattr(resource, "getrusage"):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if rss > 0:
            # Linux reports ru_maxrss in KiB; macOS reports bytes.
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
    """Background thread that samples current RSS to capture per-stage peaks."""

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
    """Sweep result path along with stage/task timing and peak RSS memory telemetry."""

    results_path: Path
    timings_seconds: dict[str, float] = field(default_factory=dict)
    task_timings_seconds: dict[str, float] = field(default_factory=dict)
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

    def summary_df(self):
        """Return a pandas DataFrame summarizing stage durations and peak RSS memory."""
        import pandas as pd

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

class _TelemetryTracker:
    """Tracks stage/task timings and peak memory usage across a sweep."""

    def __init__(self, poll_interval: float = 0.05) -> None:
        self.poll_interval = poll_interval
        self.timings_seconds: dict[str, float] = {}
        self.task_timings_seconds: dict[str, float] = {}
        self.peak_memory_by_stage_bytes: dict[str, int | None] = {}
        self._overall_peak_bytes: int | None = _os_peak_rss_bytes() or _current_rss_bytes()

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


def _model_name(size: int, method: str, kernel: str) -> str:
    return f"n{size}_{method}_{kernel}"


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


def _filter_input_data(input_df, cfg: SweepConfig):
    particle_codes = {"n": 2112, "e": 11, "p": 2212}
    if cfg.input_particle_type not in particle_codes:
        raise ValueError("input_particle_type must be one of 'n', 'e', or 'p'.")
    if "pdgcode" not in input_df.columns:
        raise ValueError("Input DataFrame is missing required 'pdgcode' column.")

    initial_count = len(input_df)
    input_df = input_df.loc[input_df["pdgcode"] == particle_codes[cfg.input_particle_type]]
    _log(
        "input",
        f"Particle filter type={cfg.input_particle_type!r} "
        f"(pdgcode={particle_codes[cfg.input_particle_type]}): "
        f"{len(input_df)}/{initial_count} particles remain.",
    )

    filters = _input_filters(cfg)
    for column, bounds in filters.items():
        if bounds is None:
            continue
        if column not in input_df.columns:
            raise ValueError(
                f"Active filter for column {column!r} cannot be applied because "
                f"column {column!r} is not present in input data."
            )
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(
                f"input_filter_{column} must be None or a (minimum, maximum) pair."
            )
        lower, upper = bounds
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"input_filter_{column} minimum ({lower}) exceeds maximum ({upper})."
            )
        before_filter = len(input_df)
        if lower is not None:
            input_df = input_df.loc[input_df[column] >= lower]
        if upper is not None:
            input_df = input_df.loc[input_df[column] <= upper]
        _log(
            "input",
            f"Applied {column} range {bounds}: "
            f"{len(input_df)}/{before_filter} particles remain.",
        )

    if cfg.input_particle_cap is not None:
        before_cap = len(input_df)
        input_df = input_df.head(cfg.input_particle_cap)
        _log(
            "input",
            f"Applied particle cap={cfg.input_particle_cap}: "
            f"{len(input_df)}/{before_cap} filtered particles retained.",
        )
    _log(
        "input",
        f"Selected {len(input_df)}/{initial_count} particles "
        f"(type={cfg.input_particle_type!r}, cap={cfg.input_particle_cap}, "
        f"filters={sum(bounds is not None for bounds in filters.values())}).",
    )
    return input_df.reset_index(drop=True)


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
    """Build a temporary .mcpl.gz path inside output_directory for atomic replacement."""
    return output_directory / f".tmp_{target_path.name}"


def _atomic_write_subsample_mcpl(sample_df, target_path: Path, output_directory: Path) -> None:
    tmp_path = _staging_mcpl_path(output_directory, target_path)
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        data_augmentation.write_mcpl(sample_df, tmp_path, force=True)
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
        )
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _validate_config(cfg: SweepConfig) -> None:
    input_path = Path(cfg.input_mcpl_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MCPL file does not exist: {input_path}")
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
) -> tuple[int, int, int]:
    """Run initial fit and dependent kernel fits sequentially for a single (size, method) chain."""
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

        if model_path.is_file():
            skipped += 1
            _log(
                "fits",
                f"Skipping existing model: size={size}, method={method}, "
                f"kernel={kernel}, model={model_path}.",
            )
            previous_successful_fit = model_path
            continue

        _log(
            "fits",
            f"Fitting size={size}, method={method}, kernel={kernel}; "
            f"input={sample_path}, model={model_path}, bw_file={bw_path}, "
            f"pt={cfg.input_particle_type!r}, J={cfg.input_j}, "
            f"translation={cfg.input_trasl}, rotation={cfg.input_rot}, "
            f"switch_x2z={cfg.input_switch_x2z}, fit_options={fit_options}.",
        )
        fit_start = time.perf_counter()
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
                **fit_options,
            )
        except Exception as exc:
            failed += 1
            if telemetry is not None:
                telemetry.record_task(f"fit:{stem}", time.perf_counter() - fit_start)
            _log(
                "fits",
                f"WARNING: Fit failed for size={size}, method={method}, "
                f"kernel={kernel}: {exc}",
            )
            continue

        fit_elapsed = time.perf_counter() - fit_start
        if telemetry is not None:
            telemetry.record_task(f"fit:{stem}", fit_elapsed)
        created += 1
        _log("fits", f"Finished model: {model_xml_path} ({fit_elapsed:.3f}s)")
        previous_successful_fit = Path(model_xml_path)

    return created, skipped, failed


def run_sweep(cfg: SweepConfig) -> SweepReport:
    _validate_config(cfg)
    telemetry = _TelemetryTracker(poll_interval=cfg.memory_poll_interval)
    total_start = time.perf_counter()

    comparison_combinations = _comparison_combinations(cfg)
    input_path = Path(cfg.input_mcpl_path)
    output_directory = Path(cfg.output_directory)
    results_path = output_directory / cfg.results_filename

    active_filters = {
        column: bounds
        for column, bounds in _input_filters(cfg).items()
        if bounds is not None
    }
    _log(
        "config",
        f"Input={input_path.resolve()}, output={output_directory.resolve()}, "
        f"results={results_path.name}, particle_type={cfg.input_particle_type!r}, "
        f"cap={cfg.input_particle_cap}, filters={active_filters or 'none'}.",
    )
    geometry_setting = (
        "automatic"
        if cfg.input_geometry is None
        else f"provided {type(cfg.input_geometry).__name__}"
    )
    _log(
        "config",
        f"Sweep={len(cfg.subsample_sizes)} sizes x "
        f"{len(cfg.bandwidth_methods)} methods x {len(cfg.kernels)} kernels "
        f"(seed={cfg.random_seed}, J={cfg.input_j}, "
        f"geometry={geometry_setting}, translation={cfg.input_trasl}, "
        f"rotation={cfg.input_rot}, switch_x2z={cfg.input_switch_x2z}); "
        f"comparisons={len(comparison_combinations)} combinations, "
        f"metrics={cfg.comparison_metrics}, "
        f"max_workers={cfg.max_workers}.",
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    with telemetry.stage("input"):
        _log("input", "Reading reference data.")
        input_df = data_augmentation.read_df_from_mcpl(
            input_path,
            n=-1,
        )
        input_df = _filter_input_data(input_df, cfg)
        _validate_comparison_combinations(
            comparison_combinations,
            set(input_df.columns),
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

    # Create all requested subsamples before fitting any models.
    with telemetry.stage("subsamples"):
        _log("subsamples", "Generating requested subsamples.")
        subsamples_created = 0
        subsamples_skipped = 0
        for size_index, size in enumerate(cfg.subsample_sizes):
            sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
            if sample_path.is_file():
                subsamples_skipped += 1
                _log("subsamples", f"Skipping existing subsample: {sample_path}")
                continue
            sample_seed = cfg.random_seed + size_index
            _log(
                "subsamples",
                f"Creating size={size} from {resample_size} particles without replacement; "
                f"random_state={sample_seed}, output={sample_path}.",
            )
            sample_df = input_df.sample(
                n=size,
                replace=False,
                random_state=sample_seed,
            )
            _atomic_write_subsample_mcpl(sample_df, sample_path, output_directory)
            subsamples_created += 1
            _log("subsamples", f"Finished: {sample_path}")
        _log(
            "subsamples",
            f"Done: {subsamples_created} created, {subsamples_skipped} already present.",
        )

    # Each (size, method) chain runs sequentially across kernels so later kernels
    # can reuse bandwidths from earlier fits in that same chain, while distinct
    # (size, method) chains can run in parallel.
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
                    cfg,
                    output_directory,
                    size,
                    method,
                    telemetry=telemetry,
                )
                fits_created += c
                fits_skipped += s
                fits_failed += f
        else:
            with ThreadPoolExecutor(max_workers=cfg.max_workers) as executor:
                futures = [
                    executor.submit(
                        _fit_chain_for_size_and_method,
                        cfg,
                        output_directory,
                        size,
                        method,
                        telemetry,
                    )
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

    # Resample every fitted model only after the fit phase has completed.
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
                    if resample_path.is_file():
                        resamples_skipped += 1
                        _log(
                            "resampling",
                            f"Skipping existing resample: size={size}, method={method}, "
                            f"kernel={kernel}, file={resample_path}.",
                        )
                        continue
                    if not model_path.is_file():
                        resamples_failed += 1
                        _log(
                            "resampling",
                            f"WARNING: Skipping resample for size={size}, method={method}, "
                            f"kernel={kernel}; model file missing: {model_path}",
                        )
                        continue
                    _log(
                        "resampling",
                        f"Resampling size={size}, method={method}, kernel={kernel}; "
                        f"model={model_path}, amount={resample_size}, "
                        f"output={resample_path}.",
                    )
                    resample_start = time.perf_counter()
                    try:
                        _atomic_resample_mcpl(
                            model_path=model_path,
                            target_path=resample_path,
                            amount=resample_size,
                            output_directory=output_directory,
                        )
                    except Exception as exc:
                        resamples_failed += 1
                        telemetry.record_task(
                            f"resample:{stem}", time.perf_counter() - resample_start
                        )
                        _log(
                            "resampling",
                            f"WARNING: Resample failed for size={size}, method={method}, "
                            f"kernel={kernel}: {exc}",
                        )
                        continue
                    resample_elapsed = time.perf_counter() - resample_start
                    telemetry.record_task(f"resample:{stem}", resample_elapsed)
                    resamples_created += 1
                    _log("resampling", f"Finished: {resample_path} ({resample_elapsed:.3f}s)")
        _log(
            "resampling",
            f"Done: {resamples_created} generated, {resamples_skipped} already present, "
            f"{resamples_failed} skipped/failed.",
        )

    # Stream results through data_comparison, which skips rows already in CSV.
    with telemetry.stage("comparison"):
        _log(
            "comparison",
            f"Comparing {len(cfg.subsample_sizes)} sizes across "
            f"{len(cfg.bandwidth_methods) * len(cfg.kernels)} method/kernel pairs.",
        )
        for method in cfg.bandwidth_methods:
            for kernel in cfg.kernels:
                available_pivots: list[tuple[int, Path]] = []
                for size in cfg.subsample_sizes:
                    resample_path = (
                        output_directory
                        / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
                    )
                    if resample_path.is_file():
                        available_pivots.append((size, resample_path))
                    else:
                        _log(
                            "comparison",
                            f"WARNING: Excluding missing resampled pivot for "
                            f"size={size}, method={method}, kernel={kernel}: {resample_path}",
                        )

                if not available_pivots:
                    _log(
                        "comparison",
                        f"WARNING: No resampled pivot files available for "
                        f"method={method}, kernel={kernel}; skipping comparison batch.",
                    )
                    continue

                pivot_sizes = [size for size, _ in available_pivots]
                resample_paths = [path for _, path in available_pivots]
                _log(
                    "comparison",
                    f"Comparing method={method}, kernel={kernel}, "
                    f"pivot_sizes={pivot_sizes}, reference_size={resample_size}; "
                    f"combinations={len(comparison_combinations)} "
                    f"(univariate + pairs + extra), "
                    f"metrics={cfg.comparison_metrics}, "
                    f"max_workers={cfg.max_workers}, "
                    f"resample_files={resample_paths}.",
                )
                data_comparison.evaluate_pivots_against_reference(
                    pivot_dfs=data_augmentation.iter_dfs_from_mcpl(resample_paths),
                    reference_df=input_df,
                    columns=comparison_combinations,
                    metrics=cfg.comparison_metrics,
                    pivot_as_q=True,
                    scaling_factor=cfg.comparison_scaling_factor,
                    max_workers=cfg.max_workers,
                    verbose=cfg.comparison_verbose,
                    csv_path=results_path,
                    csv_metadata=[
                        {
                            "subsample_size": size,
                            "bandwidth_method": method,
                            "kernel": kernel,
                        }
                        for size in pivot_sizes
                    ],
                )

    telemetry.timings_seconds["total"] = time.perf_counter() - total_start
    peak_bytes = telemetry.peak_memory_bytes()
    with _METRICS_LOCK:
        telemetry.peak_memory_by_stage_bytes["total"] = peak_bytes
    _log(
        "telemetry",
        f"Total time={telemetry.timings_seconds['total']:.3f}s; "
        f"peak RSS={_format_bytes(peak_bytes)}.",
    )
    _log(
        "results",
        f"Incremental comparison results are in {results_path}.",
    )
    _log("complete", f"Sweep complete. Results: {results_path.resolve()}")
    return SweepReport(
        results_path,
        timings_seconds=telemetry.timings_seconds,
        task_timings_seconds=telemetry.task_timings_seconds,
        peak_memory_bytes=peak_bytes,
        peak_memory_by_stage_bytes=telemetry.peak_memory_by_stage_bytes,
    )