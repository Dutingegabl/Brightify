"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
from itertools import combinations
import json
from numbers import Integral
from pathlib import Path
import tomllib

from brightify import data_augmentation
from brightify import data_comparison


# ---------- BEGIN OF USER INPUT ------------------------------------------

@dataclass
class SweepConfig:
    """Configuration for MCPL subsampling, KDSource fitting, resampling, and comparison."""

    # I/O configuration
    output_directory: Path = Path("./subsample_sweep")
    results_filename: str = "comparison_results.csv"
    manifest_filename: str = "sweep_manifest.json"
    strict_manifest: bool = False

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
    input_particle_cap: int | None = 10_000

    # Optional fixed geometry (kdsource.geom.Geometry object).
    input_geometry: object = None
    input_importance: object = None
    input_scaling: object = None

    # Sweep parameters
    subsample_sizes: list[int] = field(default_factory=lambda: [100, 200, 500, 1000])
    random_seed: int = 42
    bandwidth_methods: list[str] = field(default_factory=lambda: ["silv"])  # "silv", "knn", "mlcv"
    kernels: list[str] = field(default_factory=lambda: ["box"])  # "gaussian", "epa", "box"

    # Optional per-(subsample size, bandwidth method, kernel) fit settings.
    fit_overrides: dict[tuple[int, str, str], dict[str, object]] = field(default_factory=dict)

    # Comparison parameters forwarded to data_comparison.evaluate_pivots_against_reference
    comparison_columns: list[str] = field(default_factory=lambda: ["x*y"])
    comparison_extra_columns: list[str] = field(default_factory=list)
    comparison_extra_combinations: list[tuple[str, ...]] = field(default_factory=list)
    comparison_metrics: list[str] | str | None = None
    comparison_scaling_factor: float = 1.0
    # Keep modest (e.g. 1-4) for large scaling factors or wide DataFrames.
    comparison_max_workers: int | None = 1
    comparison_verbose: bool = True


CONFIG = SweepConfig()

# ---------- END OF USER INPUT --------------------------------------------


def _log(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)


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


def _canonicalize_for_fingerprint(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {
            str(k): _canonicalize_for_fingerprint(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_fingerprint(item) for item in value]
    if isinstance(value, set):
        return sorted(_canonicalize_for_fingerprint(item) for item in value)
    return f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"


def _build_manifest_payload(
    cfg: SweepConfig,
    comparison_combinations: list[tuple[str, ...]],
) -> dict[str, object]:
    normalized_overrides = {
        f"{size}|{method}|{kernel}": overrides
        for (size, method, kernel), overrides in sorted(cfg.fit_overrides.items())
    }
    fingerprint_data = {
        "input_mcpl_path": str(Path(cfg.input_mcpl_path).resolve()),
        "input_particle_type": cfg.input_particle_type,
        "input_j": cfg.input_j,
        "filters": _input_filters(cfg),
        "input_trasl": cfg.input_trasl,
        "input_rot": cfg.input_rot,
        "input_switch_x2z": cfg.input_switch_x2z,
        "input_particle_cap": cfg.input_particle_cap,
        "input_geometry": cfg.input_geometry,
        "input_importance": cfg.input_importance,
        "input_scaling": cfg.input_scaling,
        "subsample_sizes": list(cfg.subsample_sizes),
        "random_seed": cfg.random_seed,
        "bandwidth_methods": list(cfg.bandwidth_methods),
        "kernels": list(cfg.kernels),
        "fit_overrides": normalized_overrides,
        "comparison_combinations": [list(c) for c in comparison_combinations],
        "comparison_metrics": cfg.comparison_metrics,
        "comparison_scaling_factor": cfg.comparison_scaling_factor,
    }
    canonical_json = json.dumps(
        _canonicalize_for_fingerprint(fingerprint_data),
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return {
        "fingerprint": digest,
        "settings": json.loads(canonical_json),
    }


def _check_and_write_manifest(
    manifest_path: Path,
    payload: dict[str, object],
    strict_manifest: bool,
) -> None:
    new_fp = payload["fingerprint"]
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            msg = f"Existing manifest {manifest_path} could not be parsed ({exc})."
            if strict_manifest:
                raise ValueError(msg) from exc
            _log("manifest", f"WARNING: {msg} Overwriting manifest.")
            manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return

        old_fp = existing.get("fingerprint")
        if old_fp != new_fp:
            msg = (
                f"Configuration fingerprint changed compared to {manifest_path} "
                f"(existing={old_fp}, current={new_fp}). Resuming into the same "
                f"output directory may retain stale CSV rows or artifacts from prior settings."
            )
            if strict_manifest:
                raise ValueError(
                    msg + " Use a new output_directory or set strict_manifest=False."
                )
            _log("manifest", f"WARNING: {msg}")
        else:
            _log("manifest", f"Manifest fingerprint matches ({new_fp[:12]}).")
    else:
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _log("manifest", f"Wrote run manifest: {manifest_path}")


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


def load_config_from_file(config_path: Path, base_config: SweepConfig | None = None) -> SweepConfig:
    """Load a SweepConfig from a JSON (.json) or TOML (.toml) file."""
    cfg = SweepConfig(**vars(base_config if base_config is not None else SweepConfig()))
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".toml":
        with path.open("rb") as f:
            raw_data = tomllib.load(f)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
    else:
        raise ValueError(f"Unsupported config file extension {path.suffix!r}; use .json or .toml.")

    if not isinstance(raw_data, dict):
        raise ValueError("Top-level config file content must be a mapping/object.")

    valid_fields = {f.name for f in SweepConfig.__dataclass_fields__.values()}
    unknown_keys = set(raw_data).difference(valid_fields)
    if unknown_keys:
        raise ValueError(f"Unknown configuration key(s) in {path}: {sorted(unknown_keys)!r}.")

    for key, val in raw_data.items():
        if key in {"output_directory", "input_mcpl_path"} and val is not None:
            setattr(cfg, key, Path(val))
        elif key == "comparison_extra_combinations" and val is not None:
            setattr(cfg, key, [tuple(item) for item in val])
        elif key == "fit_overrides" and val is not None:
            if not isinstance(val, dict):
                raise TypeError("fit_overrides in config file must be an object/dict.")
            parsed_overrides: dict[tuple[int, str, str], dict[str, object]] = {}
            for raw_k, raw_v in val.items():
                if isinstance(raw_k, str):
                    parts = [p.strip() for p in raw_k.split("|")]
                    if len(parts) != 3:
                        raise ValueError(
                            f"String fit_overrides key {raw_k!r} must have format "
                            "'size|method|kernel', e.g. '100|silv|epa'."
                        )
                    triple = _normalize_override_key((int(parts[0]), parts[1], parts[2]))
                else:
                    triple = _normalize_override_key(raw_k)
                parsed_overrides[triple] = raw_v
            cfg.fit_overrides = parsed_overrides
        else:
            setattr(cfg, key, val)

    return cfg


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


def run_sweep(cfg: SweepConfig | None = None) -> Path:
    active_cfg = cfg if cfg is not None else CONFIG
    _validate_config(active_cfg)

    comparison_combinations = _comparison_combinations(active_cfg)
    input_path = Path(active_cfg.input_mcpl_path)
    output_directory = Path(active_cfg.output_directory)
    results_path = output_directory / active_cfg.results_filename
    manifest_path = output_directory / active_cfg.manifest_filename

    active_filters = {
        column: bounds
        for column, bounds in _input_filters(active_cfg).items()
        if bounds is not None
    }
    _log(
        "config",
        f"Input={input_path.resolve()}, output={output_directory.resolve()}, "
        f"results={results_path.name}, particle_type={active_cfg.input_particle_type!r}, "
        f"cap={active_cfg.input_particle_cap}, filters={active_filters or 'none'}.",
    )
    geometry_setting = (
        "automatic"
        if active_cfg.input_geometry is None
        else f"provided {type(active_cfg.input_geometry).__name__}"
    )
    _log(
        "config",
        f"Sweep={len(active_cfg.subsample_sizes)} sizes x "
        f"{len(active_cfg.bandwidth_methods)} methods x {len(active_cfg.kernels)} kernels "
        f"(seed={active_cfg.random_seed}, J={active_cfg.input_j}, "
        f"geometry={geometry_setting}, translation={active_cfg.input_trasl}, "
        f"rotation={active_cfg.input_rot}, switch_x2z={active_cfg.input_switch_x2z}); "
        f"comparisons={len(comparison_combinations)} combinations, "
        f"metrics={active_cfg.comparison_metrics or 'all'}, "
        f"max_workers={active_cfg.comparison_max_workers}.",
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_payload = _build_manifest_payload(active_cfg, comparison_combinations)
    _check_and_write_manifest(
        manifest_path=manifest_path,
        payload=manifest_payload,
        strict_manifest=active_cfg.strict_manifest,
    )

    _log("input", "Reading reference data.")
    input_df = data_augmentation.read_df_from_mcpl(
        input_path,
        n=-1,
    )
    input_df = _filter_input_data(input_df, active_cfg)
    _validate_comparison_combinations(
        comparison_combinations,
        set(input_df.columns),
    )
    if input_df.empty:
        raise ValueError("No input particles remain after filtering and applying the cap.")
    resample_size = len(input_df)
    _log("input", f"Reference and resample size: {resample_size} particles.")
    for size in active_cfg.subsample_sizes:
        if size > resample_size:
            raise ValueError(
                f"Subsample size {size} exceeds the selected input size {resample_size}."
            )

    # Create all requested subsamples before fitting any models.
    _log("subsamples", "Generating requested subsamples.")
    subsamples_created = 0
    subsamples_skipped = 0
    for size_index, size in enumerate(active_cfg.subsample_sizes):
        sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
        if sample_path.is_file():
            subsamples_skipped += 1
            _log("subsamples", f"Skipping existing subsample: {sample_path}")
            continue
        sample_seed = active_cfg.random_seed + size_index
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

    # Fit all models. Keeping kernels adjacent lets each successful fit's
    # bandwidth be reused for the next kernel with the same method and size.
    _log("fits", "Fitting requested models.")
    fits_created = 0
    fits_skipped = 0
    fits_failed = 0
    for size in active_cfg.subsample_sizes:
        sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
        for method in active_cfg.bandwidth_methods:
            previous_successful_fit: Path | None = None
            for kernel in active_cfg.kernels:
                stem = _model_name(size, method, kernel)
                model_path = output_directory / f"{stem}.xml"
                bw_path = output_directory / f"{stem}.bws"

                fit_options: dict[str, object] = {
                    "scaling": active_cfg.input_scaling,
                    "importance": active_cfg.input_importance,
                }
                combination_overrides = active_cfg.fit_overrides.get(
                    (int(size), method, kernel), {}
                )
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
                    model_xml_path = model_path
                    fits_skipped += 1
                    _log(
                        "fits",
                        f"Skipping existing model: size={size}, method={method}, "
                        f"kernel={kernel}, model={model_path}.",
                    )
                    previous_successful_fit = model_xml_path
                    continue

                _log(
                    "fits",
                    f"Fitting size={size}, method={method}, kernel={kernel}; "
                    f"input={sample_path}, model={model_path}, bw_file={bw_path}, "
                    f"pt={active_cfg.input_particle_type!r}, J={active_cfg.input_j}, "
                    f"translation={active_cfg.input_trasl}, rotation={active_cfg.input_rot}, "
                    f"switch_x2z={active_cfg.input_switch_x2z}, fit_options={fit_options}.",
                )
                try:
                    model_xml_path, _ = data_augmentation.fit(
                        mcpl_file_path=sample_path,
                        xml_file_path=model_path,
                        bw_file_path=bw_path,
                        overwrite=False,
                        pt=active_cfg.input_particle_type,
                        trasl=active_cfg.input_trasl,
                        rot=active_cfg.input_rot,
                        switch_x2z=active_cfg.input_switch_x2z,
                        geometry=active_cfg.input_geometry,
                        bw=method,
                        J=active_cfg.input_j,
                        kernel=kernel,
                        **fit_options,
                    )
                except Exception as exc:
                    fits_failed += 1
                    _log(
                        "fits",
                        f"WARNING: Fit failed for size={size}, method={method}, "
                        f"kernel={kernel}: {exc}",
                    )
                    continue
                fits_created += 1
                _log("fits", f"Finished model: {model_xml_path}")
                previous_successful_fit = Path(model_xml_path)
    _log(
        "fits",
        f"Done: {fits_created} fitted, {fits_skipped} already present, "
        f"{fits_failed} failed.",
    )

    # Resample every fitted model only after the fit phase has completed.
    _log("resampling", "Resampling fitted models.")
    resamples_created = 0
    resamples_skipped = 0
    resamples_failed = 0
    for size in active_cfg.subsample_sizes:
        for method in active_cfg.bandwidth_methods:
            for kernel in active_cfg.kernels:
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
                try:
                    _atomic_resample_mcpl(
                        model_path=model_path,
                        target_path=resample_path,
                        amount=resample_size,
                        output_directory=output_directory,
                    )
                except Exception as exc:
                    resamples_failed += 1
                    _log(
                        "resampling",
                        f"WARNING: Resample failed for size={size}, method={method}, "
                        f"kernel={kernel}: {exc}",
                    )
                    continue
                resamples_created += 1
                _log("resampling", f"Finished: {resample_path}")
    _log(
        "resampling",
        f"Done: {resamples_created} generated, {resamples_skipped} already present, "
        f"{resamples_failed} skipped/failed.",
    )

    # Stream results through data_comparison, which skips rows already in CSV.
    _log(
        "comparison",
        f"Comparing {len(active_cfg.subsample_sizes)} sizes across "
        f"{len(active_cfg.bandwidth_methods) * len(active_cfg.kernels)} method/kernel pairs.",
    )
    for method in active_cfg.bandwidth_methods:
        for kernel in active_cfg.kernels:
            available_pivots: list[tuple[int, Path]] = []
            for size in active_cfg.subsample_sizes:
                resample_path = (
                    output_directory / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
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
                f"metrics={active_cfg.comparison_metrics or 'all'}, "
                f"max_workers={active_cfg.comparison_max_workers}, "
                f"resample_files={resample_paths}.",
            )
            data_comparison.evaluate_pivots_against_reference(
                pivot_dfs=data_augmentation.iter_dfs_from_mcpl(resample_paths),
                reference_df=input_df,
                columns=comparison_combinations,
                metrics=active_cfg.comparison_metrics,
                pivot_as_q=True,
                scaling_factor=active_cfg.comparison_scaling_factor,
                max_workers=active_cfg.comparison_max_workers,
                verbose=active_cfg.comparison_verbose,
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
    _log(
        "results",
        f"Incremental comparison results are in {results_path}.",
    )
    _log("complete", f"Sweep complete. Results: {results_path.resolve()}")
    return results_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep MCPL subsamples, fit KDSource models, resample, and compare results."
    )
    parser.add_argument(
        "config_positional",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a .json or .toml sweep configuration file.",
    )
    parser.add_argument(
        "--config",
        "-c",
        dest="config_option",
        type=Path,
        default=None,
        help="Path to a .json or .toml sweep configuration file.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    chosen_config = args.config_option or args.config_positional
    cfg_to_run = (
        load_config_from_file(chosen_config, base_config=CONFIG)
        if chosen_config is not None
        else CONFIG
    )
    print(f"Comparison results written to: {run_sweep(cfg_to_run)}")