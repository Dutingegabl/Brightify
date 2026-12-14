"""Sweep MCPL subsamples, fit KDSource models, resample, and compare results."""

from __future__ import annotations

import csv
from numbers import Integral
from pathlib import Path

from brightify import data_augmentation
from brightify import data_comparison


# ---------------------------------------------------------------------------
# I/O configuration
# ---------------------------------------------------------------------------

# Output folder
OUTPUT_DIRECTORY = Path("./subsample_sweep")
RESULTS_FILENAME = "comparison_results.csv"

# Existing subsamples, fit files, resamples, and comparison results are skipped
# or retained when False; True regenerates/replaces outputs in every stage.
OVERWRITE_OUTPUTS = False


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

# ---------------
# SWEEP PARAMETERS:
# ---------------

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


# Comparison parameters:

# Parameters forwarded to data_comparison.evaluate_pivots_against_reference.
COMPARISON_COLUMNS = ["ekin", "x", "y", "z", "ux", "uy", "uz"]
COMPARISON_METRICS = None  # None selects every registered metric.
COMPARISON_SCALING_FACTOR = 1.0
COMPARISON_NORMALIZE_01 = False
COMPARISON_VERBOSE = True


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
    return input_df.reset_index(drop=True)


def run_sweep() -> Path:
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
    _log("config", f"Input MCPL: {input_path.resolve()}")
    _log(
        "config",
        f"Output directory: {output_directory.resolve()}; "
        f"overwrite={OVERWRITE_OUTPUTS}; results={results_path.name}",
    )
    _log(
        "config",
        f"Input settings: particle_type={INPUT_PARTICLE_TYPE!r}, J={INPUT_J}, "
        f"particle_cap={INPUT_PARTICLE_CAP}, filters={active_filters or 'none'}, "
        f"translation={INPUT_TRASL}, rotation={INPUT_ROT}, "
        f"switch_x2z={INPUT_SWITCH_X2Z}",
    )
    geometry_setting = (
        "automatic"
        if INPUT_GEOMETRY is None
        else f"provided {type(INPUT_GEOMETRY).__name__}"
    )
    _log(
        "config",
        f"Fit sweep: sizes={SUBSAMPLE_SIZES}, methods={BANDWIDTH_METHODS}, "
        f"kernels={KERNELS}, random_seed={RANDOM_SEED}; geometry={geometry_setting}, "
        f"scaling={INPUT_SCALING}, importance={INPUT_IMPORTANCE}, "
        f"overrides={FIT_OVERRIDES}",
    )
    _log(
        "config",
        f"Comparison: columns={COMPARISON_COLUMNS}, "
        f"metrics={COMPARISON_METRICS or 'all'}, "
        f"scaling_factor={COMPARISON_SCALING_FACTOR}, "
        f"normalize_01={COMPARISON_NORMALIZE_01}, verbose={COMPARISON_VERBOSE}",
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "subsample_size",
        "bandwidth_method",
        "kernel",
        "metric",
        "columns",
        "score",
    ]
    result_rows: list[dict[str, object]] = []
    completed_comparisons: set[tuple[int, str, str]] = set()
    if results_path.exists() and not OVERWRITE_OUTPUTS:
        with results_path.open("r", newline="", encoding="utf-8") as result_file:
            for row in csv.DictReader(result_file):
                result_rows.append(row)
                completed_comparisons.add(
                    (
                        int(row["subsample_size"]),
                        row["bandwidth_method"],
                        row["kernel"],
                    )
                )
        _log(
            "comparison",
            f"Loaded {len(result_rows)} existing result rows; "
            f"{len(completed_comparisons)} combinations already compared.",
        )
    elif results_path.exists():
        _log("comparison", f"Will replace existing results file: {results_path}")

    _log("input", f"Reading and filtering input file: {input_path}")
    input_df = data_augmentation.read_df_from_mcpl(
        input_path,
        n=-1,
    )
    input_df = _filter_input_data(input_df)
    if input_df.empty:
        raise ValueError("No input particles remain after filtering and applying the cap.")
    resample_size = len(input_df)
    _log(
        "input",
        f"Reference and resample size: {resample_size} particles "
        f"(after particle and range filters, then cap).",
    )
    for size in SUBSAMPLE_SIZES:
        if size > resample_size:
            raise ValueError(
                f"Subsample size {size} exceeds the selected input size {resample_size}."
            )

    # Create all requested subsamples before fitting any models.
    _log("subsamples", "Starting subsample generation.")
    for size_index, size in enumerate(SUBSAMPLE_SIZES):
        sample_path = output_directory / f"subsample_n{size}.mcpl.gz"
        if sample_path.exists() and not OVERWRITE_OUTPUTS:
            _log("subsamples", f"Skipping existing subsample: {sample_path}")
            continue
        sample_seed = RANDOM_SEED + size_index
        _log(
            "subsamples",
            f"Creating size={size} from {resample_size} particles without replacement; "
            f"random_state={sample_seed}, output={sample_path}, "
            f"overwrite={OVERWRITE_OUTPUTS}.",
        )
        sample_df = input_df.sample(
            n=size,
            replace=False,
            random_state=sample_seed,
        )
        data_augmentation.write_mcpl(
            sample_df,
            sample_path,
            force=OVERWRITE_OUTPUTS,
        )
        _log("subsamples", f"Finished: {sample_path}")

    # Fit all models. Keeping kernels adjacent lets each successful fit's
    # bandwidth be reused for the next kernel with the same method and size.
    _log("fits", "Starting model fitting.")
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

                if model_path.exists() and not OVERWRITE_OUTPUTS:
                    model_xml_path = model_path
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
                        f"switch_x2z={INPUT_SWITCH_X2Z}, geometry={geometry_setting}, "
                        f"overwrite={OVERWRITE_OUTPUTS}, fit_options={fit_options}.",
                    )
                    model_xml_path, _ = data_augmentation.fit(
                        mcpl_file_path=sample_path,
                        xml_file_path=model_path,
                        bw_file_path=bw_path,
                        overwrite=OVERWRITE_OUTPUTS,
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
                    _log("fits", f"Finished model: {model_xml_path}")
                previous_successful_fit = Path(model_xml_path)

    # Resample every fitted model only after the fit phase has completed.
    _log("resampling", f"Starting resampling; each output has {resample_size} particles.")
    for size in SUBSAMPLE_SIZES:
        for method in BANDWIDTH_METHODS:
            for kernel in KERNELS:
                stem = _model_name(size, method, kernel)
                model_path = output_directory / f"{stem}.xml"
                resample_path = output_directory / f"{stem}_resampled.mcpl.gz"
                if resample_path.exists() and not OVERWRITE_OUTPUTS:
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
                    f"output={resample_path}, overwrite={OVERWRITE_OUTPUTS}.",
                )
                data_augmentation.resample(
                    xml_file_path=model_path,
                    mcpl_file_path=resample_path,
                    amount=resample_size,
                    overwrite_if_exists=OVERWRITE_OUTPUTS,
                )
                _log("resampling", f"Finished: {resample_path}")

    # Compare each method/kernel sweep as an ordered pivot range against the
    # shared reference. Sizes are the pivot dimension and vary innermost.
    _log("comparison", "Starting pivot comparisons.")
    for method in BANDWIDTH_METHODS:
        for kernel in KERNELS:
            pending_sizes = [
                size
                for size in SUBSAMPLE_SIZES
                if (size, method, kernel) not in completed_comparisons
            ]
            if not pending_sizes:
                _log(
                    "comparison",
                    f"Skipping method={method}, kernel={kernel}: "
                    "all sizes already have saved results.",
                )
                continue

            resample_paths = [
                output_directory
                / f"{_model_name(size, method, kernel)}_resampled.mcpl.gz"
                for size in pending_sizes
            ]
            _log(
                "comparison",
                f"Comparing method={method}, kernel={kernel}, "
                f"pivot_sizes={pending_sizes}, reference_size={resample_size}; "
                f"columns={COMPARISON_COLUMNS}, metrics={COMPARISON_METRICS or 'all'}, "
                f"scaling_factor={COMPARISON_SCALING_FACTOR}, "
                f"normalize_01={COMPARISON_NORMALIZE_01}, "
                f"resample_files={resample_paths}.",
            )
            pivot_dfs = data_augmentation.iter_dfs_from_mcpl(resample_paths)
            metrics = data_comparison.evaluate_pivots_against_reference(
                pivot_dfs=pivot_dfs,
                reference_df=input_df,
                columns=COMPARISON_COLUMNS,
                metrics=COMPARISON_METRICS,
                pivot_as_q=True,
                scaling_factor=COMPARISON_SCALING_FACTOR,
                normalize_01=COMPARISON_NORMALIZE_01,
                verbose=COMPARISON_VERBOSE,
            )
            metric_row_count = 0
            for metric_name, scores_by_columns in metrics.items():
                for column_key, scores in scores_by_columns.items():
                    for size, score in zip(pending_sizes, scores):
                        result_rows.append(
                            {
                                "subsample_size": size,
                                "bandwidth_method": method,
                                "kernel": kernel,
                                "metric": metric_name,
                                "columns": " | ".join(column_key),
                                "score": score,
                            }
                        )
                        metric_row_count += 1
            completed_comparisons.update(
                (size, method, kernel) for size in pending_sizes
            )
            _log(
                "comparison",
                f"Finished method={method}, kernel={kernel}; "
                f"sizes={pending_sizes}, metric_rows={metric_row_count}.",
            )

    _log("results", f"Writing {len(result_rows)} rows to {results_path}.")
    with results_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)
    _log("complete", f"Sweep complete. Results: {results_path.resolve()}")
    return results_path


if __name__ == "__main__":
    print(f"Comparison results written to: {run_sweep()}")
