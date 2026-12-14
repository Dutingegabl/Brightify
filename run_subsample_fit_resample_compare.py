"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

from itertools import combinations
from numbers import Integral
from pathlib import Path

from brightify import data_augmentation
from brightify import data_comparison


# ---------- BEGIN OF USER INPUT ------------------------------------------

# ---------------------------------------------------------------------------
# I/O configuration
# ---------------------------------------------------------------------------

# Output folder
OUTPUT_DIRECTORY = Path("./subsample_sweep")
RESULTS_FILENAME = "comparison_results.csv"

# INPUT FILE
INPUT_MCPL_PATH = Path("./examples/uniform/output.mcpl.gz")

# "n", "e" or "p". This filters mixed-particle input before applying the cap.
INPUT_PARTICLE_TYPE = "n"

# J forwarded to data_augmentation.fit
INPUT_J = 1

# Optional inclusive (minimum, maximum) filters; use None for an unbounded end.
# Allowed columns are "ekin", "x", "y", "z", "ux", "uy", and "uz".
INPUT_FILTER_EKIN = None
INPUT_FILTER_X = None
INPUT_FILTER_Y = None
INPUT_FILTER_Z = None
INPUT_FILTER_UX = None
INPUT_FILTER_UY = None
INPUT_FILTER_UZ = None

# These fit-time transformations are applied after filtering the raw MCPL
# columns above; they do not change the coordinate values used by those filters.
# Change them only if they improve how the fitted source interprets the data.
INPUT_TRASL = None
INPUT_ROT = None
INPUT_SWITCH_X2Z = False

# None reads the complete input (after filtering). Otherwise, only the first N input particles
# (after filtering) are used both as the subsampling pool and as the comparison reference.
INPUT_PARTICLE_CAP = 10_000

# Optional fixed geometry (kdsource.geom.Geometry object).
# If None, data_augmentation.fit automatically finds one.
INPUT_GEOMETRY = None

# Set importance and scaling. Requires knowledge of the variables list of the geometry.
# Only applicable if input_geometry is set. For automatic geometry, it can't be respected.
INPUT_IMPORTANCE = None
INPUT_SCALING = None

# ---------------------------------------------------------------------------
# SWEEP PARAMETERS:
# ---------------------------------------------------------------------------

# Each requested size is sampled without replacement from the input.
SUBSAMPLE_SIZES = [1_001, 1_002]
RANDOM_SEED = 42

# One fit is made for every bandwidth-method/kernel pair at every size.
BANDWIDTH_METHODS = ["silv", "knn", "mlcv"]
KERNELS = ["gaussian", "epa", "box"]


# Optional per-(subsample size, bandwidth method, kernel) fit settings.
# Supported keys in each value are "scaling", "importance", and "bw_kwargs".
# Bandwidth kwargs are used when that fit calculates a bandwidth;
# fits reusing a previous bandwidth do not optimize the bandwidth again.
# (Reusage only may happen for same size and method, but different kernel.)
FIT_OVERRIDES: dict[tuple[int, str, str], dict[str, object]] = {
    # (100, "silv", "gaussian"): {
    #     "scaling": [...],
    #     "importance": [...],
    #     "bw_kwargs": {...},
    # },
}

# ---------------------------------------------------------------------------
# Comparison parameters:
# ---------------------------------------------------------------------------

# Parameters forwarded to data_comparison.evaluate_pivots_against_reference.
COMPARISON_COLUMNS = ["ekin", "x", "y", "z", "ux", "uy", "uz"]
# All pairs of COMPARISON_COLUMNS and these extra columns are evaluated.
# Entries may be column names or supported math expressions.
COMPARISON_EXTRA_COLUMNS: list[str] = []
# Optional additional multi-column combinations, e.g. [("x", "y", "z")].
COMPARISON_EXTRA_COMBINATIONS: list[tuple[str, ...]] = []
COMPARISON_METRICS = None  # None selects every registered metric.
COMPARISON_SCALING_FACTOR = 1.0
COMPARISON_NORMALIZE_01 = False
COMPARISON_VERBOSE = True  # Enable data_comparison diagnostics.

# ---------- END OF USER INPUT --------------------------------------------


def _log(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)


def _input_filters() -> dict[str, tuple[float | None, float | None] | None]:
    return {
        "ekin": INPUT_FILTER_EKIN,
        "x": INPUT_FILTER_X,
        "y": INPUT_FILTER_Y,
        "z": INPUT_FILTER_Z,
        "ux": INPUT_FILTER_UX,
        "uy": INPUT_FILTER_UY,
        "uz": INPUT_FILTER_UZ,
    }


def _model_name(size: int, method: str, kernel: str) -> str:
    return f"n{size}_{method}_{kernel}"


def _comparison_combinations() -> list[tuple[str, ...]]:
    columns = list(dict.fromkeys([*COMPARISON_COLUMNS, *COMPARISON_EXTRA_COLUMNS]))
    requested_combinations = [(column,) for column in columns]
    requested_combinations.extend(combinations(columns, 2))
    requested_combinations.extend(COMPARISON_EXTRA_COMBINATIONS)
    return data_comparison._normalize_combinations(
        requested_combinations,
        verbose=COMPARISON_VERBOSE,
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


def _filter_input_data(input_df):
    particle_codes = {"n": 2112, "e": 11, "p": 2212}
    if INPUT_PARTICLE_TYPE not in particle_codes:
        raise ValueError("INPUT_PARTICLE_TYPE must be one of 'n', 'e', or 'p'.")

    initial_count = len(input_df)
    input_df = input_df.loc[input_df["pdgcode"] == particle_codes[INPUT_PARTICLE_TYPE]]
    _log(
        "input",
        f"Particle filter type={INPUT_PARTICLE_TYPE!r} "
        f"(pdgcode={particle_codes[INPUT_PARTICLE_TYPE]}): "
        f"{len(input_df)}/{initial_count} particles remain.",
    )
    for column, bounds in _input_filters().items():
        if bounds is None:
            continue
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(
                f"INPUT_FILTER_{column.upper()} must be None or a "
                "(minimum, maximum) pair."
            )
        lower, upper = bounds
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"INPUT_FILTER_{column.upper()} minimum exceeds its maximum."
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

    if INPUT_PARTICLE_CAP is not None:
        before_cap = len(input_df)
        input_df = input_df.head(INPUT_PARTICLE_CAP)
        _log(
            "input",
            f"Applied particle cap={INPUT_PARTICLE_CAP}: "
            f"{len(input_df)}/{before_cap} filtered particles retained.",
        )
    _log(
        "input",
        f"Selected {len(input_df)}/{initial_count} particles "
        f"(type={INPUT_PARTICLE_TYPE!r}, cap={INPUT_PARTICLE_CAP}, "
        f"filters={sum(bounds is not None for bounds in _input_filters().values())}).",
    )
    return input_df.reset_index(drop=True)


def run_sweep() -> Path:
    comparison_combinations = _comparison_combinations()
    input_path = Path(INPUT_MCPL_PATH)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MCPL file does not exist: {input_path}")
    if INPUT_PARTICLE_CAP is not None and (
        isinstance(INPUT_PARTICLE_CAP, bool)
        or not isinstance(INPUT_PARTICLE_CAP, Integral)
        or INPUT_PARTICLE_CAP <= 0
    ):
        raise ValueError("INPUT_PARTICLE_CAP must be a positive integer or None.")
    if not SUBSAMPLE_SIZES or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
        for size in SUBSAMPLE_SIZES
    ):
        raise ValueError("SUBSAMPLE_SIZES must contain positive integers.")
    if not BANDWIDTH_METHODS or not KERNELS:
        raise ValueError("BANDWIDTH_METHODS and KERNELS must not be empty.")
    valid_combinations = {
        (size, method, kernel)
        for size in SUBSAMPLE_SIZES
        for method in BANDWIDTH_METHODS
        for kernel in KERNELS
    }
    for combination, overrides in FIT_OVERRIDES.items():
        if combination not in valid_combinations:
            raise ValueError(f"FIT_OVERRIDES contains an unknown combination: {combination!r}")
        if not isinstance(overrides, dict):
            raise TypeError(f"FIT_OVERRIDES[{combination!r}] must be a dictionary.")
        unknown = set(overrides).difference({"scaling", "importance", "bw_kwargs"})
        if unknown:
            raise ValueError(
                f"Unknown fit override(s) for {combination!r}: {sorted(unknown)!r}"
            )
        if "bw_kwargs" in overrides and not isinstance(overrides["bw_kwargs"], dict):
            raise TypeError(
                f"FIT_OVERRIDES[{combination!r}]['bw_kwargs'] must be a dictionary."
            )
        if INPUT_GEOMETRY is None and any(
            overrides.get(name) is not None for name in ("scaling", "importance")
        ):
            raise ValueError(
                f"Scaling and importance overrides require INPUT_GEOMETRY; "
                f"invalid combination: {combination!r}"
            )
    if INPUT_GEOMETRY is None and (
        INPUT_IMPORTANCE is not None or INPUT_SCALING is not None
    ):
        raise ValueError("INPUT_IMPORTANCE and INPUT_SCALING require INPUT_GEOMETRY.")

    output_directory = Path(OUTPUT_DIRECTORY)
    results_path = output_directory / RESULTS_FILENAME
    active_filters = {
        column: bounds
        for column, bounds in _input_filters().items()
        if bounds is not None
    }
    _log(
        "config",
        f"Input={input_path.resolve()}, output={output_directory.resolve()}, "
        f"results={results_path.name}, particle_type={INPUT_PARTICLE_TYPE!r}, "
        f"cap={INPUT_PARTICLE_CAP}, filters={active_filters or 'none'}.",
    )
    geometry_setting = (
        "automatic"
        if INPUT_GEOMETRY is None
        else f"provided {type(INPUT_GEOMETRY).__name__}"
    )
    _log(
        "config",
        f"Sweep={len(SUBSAMPLE_SIZES)} sizes x {len(BANDWIDTH_METHODS)} methods "
        f"x {len(KERNELS)} kernels (seed={RANDOM_SEED}, J={INPUT_J}, "
        f"geometry={geometry_setting}, translation={INPUT_TRASL}, "
        f"rotation={INPUT_ROT}, switch_x2z={INPUT_SWITCH_X2Z}); "
        f"comparisons={len(comparison_combinations)} combinations, "
        f"metrics={COMPARISON_METRICS or 'all'}.",
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    _log("input", "Reading reference data.")
    input_df = data_augmentation.read_df_from_mcpl(
        input_path,
        n=-1,
    )
    input_df = _filter_input_data(input_df)
    _validate_comparison_combinations(
        comparison_combinations,
        set(input_df.columns),
    )
    if input_df.empty:
        raise ValueError("No input particles remain after filtering and applying the cap.")
    resample_size = len(input_df)
    _log("input", f"Reference and resample size: {resample_size} particles.")
    for size in SUBSAMPLE_SIZES:
        if size > resample_size:
            raise ValueError(
                f"Subsample size {size} exceeds the selected input size {resample_size}."
            )

    # Create all requested subsamples before fitting any models.
    _log("subsamples", "Generating requested subsamples.")
    subsamples_created = 0
    subsamples_skipped = 0
    for size_index, size in enumerate(SUBSAMPLE_SIZES):
        sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
        if sample_path.exists():
            subsamples_skipped += 1
            _log("subsamples", f"Skipping existing subsample: {sample_path}")
            continue
        sample_seed = RANDOM_SEED + size_index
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
        data_augmentation.write_mcpl(
            sample_df,
            sample_path,
            force=False,
        )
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
    for size in SUBSAMPLE_SIZES:
        sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
        for method in BANDWIDTH_METHODS:
            previous_successful_fit: Path | None = None
            for kernel in KERNELS:
                stem = _model_name(size, method, kernel)
                model_path = output_directory / f"{stem}.xml"
                bw_path = output_directory / f"{stem}.bws"

                fit_options: dict[str, object] = {
                    "scaling": INPUT_SCALING,
                    "importance": INPUT_IMPORTANCE,
                }
                combination_overrides = FIT_OVERRIDES.get(
                    (size, method, kernel), {}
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

                if model_path.exists():
                    model_xml_path = model_path
                    fits_skipped += 1
                    _log(
                        "fits",
                        f"Skipping existing model: size={size}, method={method}, "
                        f"kernel={kernel}, model={model_path}.",
                    )
                else:
                    _log(
                        "fits",
                        f"Fitting size={size}, method={method}, kernel={kernel}; "
                        f"input={sample_path}, model={model_path}, bw_file={bw_path}, "
                        f"pt={INPUT_PARTICLE_TYPE!r}, J={INPUT_J}, "
                        f"translation={INPUT_TRASL}, rotation={INPUT_ROT}, "
                        f"switch_x2z={INPUT_SWITCH_X2Z}, fit_options={fit_options}.",
                    )
                    model_xml_path, _ = data_augmentation.fit(
                        mcpl_file_path=sample_path,
                        xml_file_path=model_path,
                        bw_file_path=bw_path,
                        overwrite=False,
                        pt=INPUT_PARTICLE_TYPE,
                        trasl=INPUT_TRASL,
                        rot=INPUT_ROT,
                        switch_x2z=INPUT_SWITCH_X2Z,
                        geometry=INPUT_GEOMETRY,
                        bw=method,
                        J=INPUT_J,
                        kernel=kernel,
                        **fit_options,
                    )
                    fits_created += 1
                    _log("fits", f"Finished model: {model_xml_path}")
                previous_successful_fit = Path(model_xml_path)
    _log("fits", f"Done: {fits_created} fitted, {fits_skipped} already present.")

    # Resample every fitted model only after the fit phase has completed.
    _log("resampling", "Resampling fitted models.")
    resamples_created = 0
    resamples_skipped = 0
    for size in SUBSAMPLE_SIZES:
        for method in BANDWIDTH_METHODS:
            for kernel in KERNELS:
                stem = _model_name(size, method, kernel)
                model_path = output_directory / f"{stem}.xml"
                resample_path = output_directory / f"{stem}_resampled.mcpl.gz"
                if resample_path.exists():
                    resamples_skipped += 1
                    _log(
                        "resampling",
                        f"Skipping existing resample: size={size}, method={method}, "
                        f"kernel={kernel}, file={resample_path}.",
                    )
                    continue
                _log(
                    "resampling",
                    f"Resampling size={size}, method={method}, kernel={kernel}; "
                    f"model={model_path}, amount={resample_size}, "
                    f"output={resample_path}.",
                )
                data_augmentation.resample(
                    xml_file_path=model_path,
                    mcpl_file_path=resample_path,
                    amount=resample_size,
                    overwrite_if_exists=False,
                )
                resamples_created += 1
                _log("resampling", f"Finished: {resample_path}")
    _log(
        "resampling",
        f"Done: {resamples_created} generated, {resamples_skipped} already present.",
    )

    # Stream results through data_comparison, which skips rows already in CSV.
    _log(
        "comparison",
        f"Comparing {len(SUBSAMPLE_SIZES)} sizes across "
        f"{len(BANDWIDTH_METHODS) * len(KERNELS)} method/kernel pairs.",
    )
    for method in BANDWIDTH_METHODS:
        for kernel in KERNELS:
            resample_paths = [
                output_directory
                / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
                for size in SUBSAMPLE_SIZES
            ]
            _log(
                "comparison",
                f"Comparing method={method}, kernel={kernel}, "
                f"pivot_sizes={SUBSAMPLE_SIZES}, reference_size={resample_size}; "
                f"combinations={len(comparison_combinations)}, "
                f"metrics={COMPARISON_METRICS or 'all'}, "
                f"resample_files={resample_paths}.",
            )
            data_comparison.evaluate_pivots_against_reference(
                pivot_dfs=data_augmentation.iter_dfs_from_mcpl(resample_paths),
                reference_df=input_df,
                columns=comparison_combinations,
                metrics=COMPARISON_METRICS,
                pivot_as_q=True,
                scaling_factor=COMPARISON_SCALING_FACTOR,
                normalize_01=COMPARISON_NORMALIZE_01,
                verbose=COMPARISON_VERBOSE,
                csv_path=results_path,
                csv_metadata=[
                    {
                        "subsample_size": size,
                        "bandwidth_method": method,
                        "kernel": kernel,
                    }
                    for size in SUBSAMPLE_SIZES
                ],
            )
    _log(
        "results",
        f"Incremental comparison results are in {results_path}.",
    )
    _log("complete", f"Sweep complete. Results: {results_path.resolve()}")
    return results_path


if __name__ == "__main__":
    print(f"Comparison results written to: {run_sweep()}")
