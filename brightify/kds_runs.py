"""Run bandwidth/kernel sweeps and compare their resamples with an input.

The default sweep combines the ``silv``, ``knn``, and ``mlcv`` bandwidth
methods with the ``epa``, ``gaussian``, and ``box`` kernels for every requested
sample size. ``auto`` is supported when explicitly requested, but is not part
of the default sweep.

Input must be an MCPL/MCPL.GZ path. Run parameters, start time, and progress
are recorded in ``run_info.json``.
Fit models and bandwidth files are stored under ``fits/``; generated MCPL
files are stored under ``resamples/``. Fits reuse the first model's PList and
geometry, and reuse a method/sample-size bandwidth across kernels. Each
resample is read and compared to the common original input one at a time.

Fit outputs are named ``fit-{method}-{kernel}-{sample_size}.xml`` and
``fit-{method}-{kernel}-{sample_size}.bws``. Resamples are named
``resample-{method}-{kernel}-{sample_size}.mcpl.gz``.

The module prints flushed progress messages to stdout during execution.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterable
from numbers import Integral

from brightify import data_augmentation, data_comparison


DEFAULT_COMPARISON_COLUMNS = data_comparison.DEFAULT_COLUMNS
MCPL_DATA_COLUMNS = frozenset(data_augmentation.DEFAULT_COLUMNS_ORDER)
DEFAULT_BANDWIDTH_METHODS = ("silv", "knn", "mlcv")
DEFAULT_KERNELS = ("epa", "gaussian", "box")
_BANDWIDTH_METHODS = frozenset(("auto", *DEFAULT_BANDWIDTH_METHODS))
_KERNELS = frozenset(DEFAULT_KERNELS)
_FIT_OUTPUT_PARAMETERS = {
    "N",
    "mcpl_file_path",
    "xml_file_path",
    "bw_file_path",
    "copy_from_xml_path",
    "copy_fields",
    "bw",
    "kernel",
}


class Run:
    """Fit and compare a configurable bandwidth-method/kernel/sample-size sweep.

    The instance keeps the resolved MCPL input path. ``execute`` records run
    metadata, checks the available particle count, fits each configured
    combination, resamples each model to the full input count, and compares
    those resamples against the original input.
    """

    def __init__(
        self,
        reference_mcpl,
        run_dir,
        sample_sizes,
        fit_parameters=None,
        name=None,
        bandwidth_methods=None,
        kernels=None,
    ):
        """Create a run without reading or fitting the input.

        Parameters
        ----------
        reference_mcpl : str or pathlib.Path
            Path to the MCPL input file. DataFrame inputs are not supported.
            The path is expanded and resolved; file existence is checked by
            :meth:`execute`.
        run_dir : str or pathlib.Path
            Directory for generated fit models, bandwidth files, and
            resampled MCPL files. Existing output paths cause execution to
            fail rather than be overwritten.
        sample_sizes : iterable of int
            Distinct positive particle counts to fit. The counts are checked
            against the input size when the run executes.
        fit_parameters : dict, optional
            Additional keyword arguments forwarded to
            :func:`data_augmentation.fit`, such as ``geometry``, ``pt``,
            ``trasl``, ``rot``, ``scaling``, ``importance``, or ``bw_kwargs``.
            Run-controlled arguments (including ``N``, paths, ``bw``,
            ``kernel``, and XML-copy options) cannot be set here.
        name : str, optional
            Label included in progress messages. Defaults to the run
            directory's name.
        bandwidth_methods : iterable of str, optional
            Bandwidth methods to evaluate. Defaults to ``("silv", "knn",
            "mlcv")``. The supported names are those three plus ``"auto"``;
            auto is available only when explicitly selected.
        kernels : iterable of str, optional
            Kernels to evaluate. Defaults to ``("epa", "gaussian", "box")``.

        Raises
        ------
        ValueError
            If sample sizes, methods, kernels, or run-controlled fit
            parameters are invalid.
        TypeError
            If ``reference_mcpl`` is not a filesystem path.
        """
        try:
            self.reference_mcpl = Path(reference_mcpl).expanduser().resolve()
        except TypeError as exc:
            raise TypeError(
                "reference_mcpl must be a path to an MCPL file; "
                "DataFrame inputs are not supported"
            ) from exc
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.sample_sizes = self._validate_sample_sizes(sample_sizes)
        self.bandwidth_methods = self._validate_choices(
            DEFAULT_BANDWIDTH_METHODS
            if bandwidth_methods is None
            else bandwidth_methods,
            "bandwidth_methods",
            _BANDWIDTH_METHODS,
        )
        self.kernels = self._validate_choices(
            DEFAULT_KERNELS if kernels is None else kernels,
            "kernels",
            _KERNELS,
        )
        self.fit_parameters = dict(fit_parameters or {})
        self.name = name or self.run_dir.name or "run"
        self.result = None
        self._run_info_path = self.run_dir / "run_info.json"
        self._run_info = None

        reserved = _FIT_OUTPUT_PARAMETERS.intersection(self.fit_parameters)
        if reserved:
            raise ValueError(
                "fit_parameters cannot set run-controlled parameter(s): {}".format(
                    ", ".join(sorted(reserved))
                )
            )

    @staticmethod
    def _validate_choices(values, name, allowed):
        """Return a non-empty, duplicate-free tuple of supported string choices."""
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise ValueError("{} must be a non-empty iterable".format(name))
        choices = list(values)
        if not choices:
            raise ValueError("{} must not be empty".format(name))
        for choice in choices:
            if not isinstance(choice, str) or choice not in allowed:
                raise ValueError(
                    "{} entries must be one of: {}".format(
                        name, ", ".join(sorted(allowed))
                    )
                )
        if len(set(choices)) != len(choices):
            raise ValueError("{} must not contain duplicates".format(name))
        return tuple(choices)

    @classmethod
    def _validate_sample_sizes(cls, sample_sizes):
        """Validate and retain the ordered, unique positive sample counts."""
        if isinstance(sample_sizes, (str, bytes)) or not isinstance(
            sample_sizes, Iterable
        ):
            raise ValueError("sample_sizes must be a non-empty iterable of integers")
        sizes = list(sample_sizes)
        if not sizes:
            raise ValueError("At least one sample size is required")
        for size in sizes:
            if isinstance(size, bool) or not isinstance(size, Integral) or size <= 0:
                raise ValueError("sample size must be a positive integer")
        if len(set(sizes)) != len(sizes):
            raise ValueError("sample_sizes must not contain duplicates")
        return tuple(sizes)

    def _save_run_info(self, initial=False):
        """Persist run metadata, replacing progress updates atomically."""
        self._run_info["updated_at"] = datetime.now(timezone.utc).isoformat()
        if initial:
            with self._run_info_path.open("x", encoding="utf-8") as stream:
                json.dump(self._run_info, stream, indent=2, default=repr)
                stream.write("\n")
            return

        temporary_path = self._run_info_path.with_name(
            self._run_info_path.name + ".tmp"
        )
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(self._run_info, stream, indent=2, default=repr)
            stream.write("\n")
        temporary_path.replace(self._run_info_path)

    def _record_progress(self, **updates):
        self._run_info["progress"].update(updates)
        self._save_run_info()

    def execute(
        self,
        columns=DEFAULT_COMPARISON_COLUMNS,
        metrics=None,
        scaling_factor=1.0,
        normalize_01=False,
        pivot_as_q=True,
        rng=42,
        verbose=False,
    ):
        """Execute the configured sweep and record its parameters and progress.

        The input must be an MCPL file. A run record is created before
        execution and updated on progress, completion, or failure. Other
        execution arguments are documented in :meth:`_execute`.

        Raises
        ------
        RuntimeError
            If the run was already executed.
        FileExistsError
            If this run directory already contains a run record.
        """
        if self.result is not None:
            raise RuntimeError("This Run has already been executed")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self._run_info_path.exists():
            raise FileExistsError(
                "Run information file already exists: {}".format(self._run_info_path)
            )

        self._run_info = {
            "status": "in_progress",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": None,
            "parameters": {
                "name": self.name,
                "run_dir": str(self.run_dir),
                "input": {"type": "mcpl", "path": str(self.reference_mcpl)},
                "sample_sizes": self.sample_sizes,
                "bandwidth_methods": self.bandwidth_methods,
                "kernels": self.kernels,
                "fit_parameters": self.fit_parameters,
                "comparison": {
                    "columns": columns,
                    "metrics": metrics,
                    "scaling_factor": scaling_factor,
                    "normalize_01": normalize_01,
                    "pivot_as_q": pivot_as_q,
                    "rng": rng,
                    "verbose": verbose,
                },
            },
            "progress": {
                "stage": "starting",
                "completed_evaluations": 0,
                "total_evaluations": (
                    len(self.bandwidth_methods)
                    * len(self.kernels)
                    * len(self.sample_sizes)
                ),
            },
        }
        self._save_run_info(initial=True)
        try:
            result = self._execute(
                columns=columns,
                metrics=metrics,
                scaling_factor=scaling_factor,
                normalize_01=normalize_01,
                pivot_as_q=pivot_as_q,
                rng=rng,
                verbose=verbose,
            )
            self._run_info["status"] = "completed"
            self._run_info["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._record_progress(stage="completed")
            return result
        except Exception as exc:
            self._run_info["status"] = "failed"
            self._run_info["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            try:
                self._save_run_info()
            except Exception as status_exc:
                raise RuntimeError(
                    "Run failed with {}: {}; failure status could not be "
                    "saved: {}".format(type(exc).__name__, exc, status_exc)
                ) from status_exc
            raise

    def _execute(
        self,
        columns=DEFAULT_COMPARISON_COLUMNS,
        metrics=None,
        scaling_factor=1.0,
        normalize_01=False,
        pivot_as_q=True,
        rng=42,
        verbose=False,
    ):
        """Execute all configured fits, resamples, and comparisons.

        The evaluation iteration order is bandwidth method, kernel, then
        ``sample_sizes`` order. PList and geometry are copied from the first
        successful model for subsequent fits. For each method/sample-size
        pair, the first kernel computes the bandwidth; the other kernels reuse
        its saved numerical bandwidth and scaling while retaining their own
        kernel.

        Progress is printed to stdout and flushed before and after each fit,
        resample, and comparison stage. A comparison pivot is loaded at a
        time, against the common reference DataFrame.

        Parameters
        ----------
        columns : str or iterable, optional
            Column names, supported formulas, or combinations passed directly
            to :func:`data_comparison.evaluate_pivots_against_reference`.
            Defaults to ``DEFAULT_COMPARISON_COLUMNS``.
        metrics : str or iterable of str, optional
            Comparison metric names passed to the comparison function.
        scaling_factor : float, default 1.0
            Comparison scaling factor.
        normalize_01 : bool, default False
            Request normalized comparison scores.
        pivot_as_q : bool, default True
            Select whether each resample is treated as the pivot or reference
            side of directional comparisons.
        rng : int or None, default 42
            Random seed passed to each resampling operation.
        verbose : bool, default False
            Verbosity setting passed to the comparison function. Run progress
            messages are printed regardless of this setting.

        Returns
        -------
        dict
            Run metadata and output paths, plus ``metrics`` from the
            comparison function. ``fit_paths``, ``bandwidth_paths``, and
            ``resampled_paths`` are nested mappings in the form
            ``[method][kernel][sample_size]``. Metric-array positions follow
            the returned ``evaluation_order`` tuple of
            ``(method, kernel, sample_size)`` entries.

        Raises
        ------
        RuntimeError
            If this instance has already completed an execution.
        FileNotFoundError
            If the MCPL input path does not exist.
        FileExistsError
            If a generated output path already exists.
        ValueError
            If the input is empty, a requested sample size exceeds the input,
            or ``rng`` is invalid. Errors raised by the augmentation and
            comparison functions are propagated.
        """
        if self.result is not None:
            raise RuntimeError("This Run has already been executed")
        if not self.reference_mcpl.is_file():
            raise FileNotFoundError(
                "Reference MCPL file not found: {}".format(self.reference_mcpl)
            )
        if isinstance(rng, bool) or (rng is not None and not isinstance(rng, int)):
            raise ValueError("rng must be an integer or None")

        fits_dir = self.run_dir / "fits"
        resamples_dir = self.run_dir / "resamples"
        output_paths = [
            path
            for method in self.bandwidth_methods
            for kernel in self.kernels
            for sample_size in self.sample_sizes
            for path in (
                fits_dir
                / "fit-{}-{}-{}.xml".format(method, kernel, sample_size),
                fits_dir
                / "fit-{}-{}-{}.bws".format(method, kernel, sample_size),
                resamples_dir
                / "resample-{}-{}-{}.mcpl.gz".format(method, kernel, sample_size),
            )
        ]
        existing_outputs = [path for path in output_paths if path.exists()]
        if existing_outputs:
            raise FileExistsError(
                "Run output already exists: {}".format(existing_outputs[0])
            )

        total_evaluations = (
            len(self.bandwidth_methods) * len(self.kernels) * len(self.sample_sizes)
        )
        print(
            "[{}] Starting run: sample sizes {} across {} evaluations.".format(
                self.name, self.sample_sizes, total_evaluations
            ),
            flush=True,
        )
        print(
            "[{}] Counting particles in {}.".format(
                self.name, self.reference_mcpl
            ),
            flush=True,
        )
        count_df = data_augmentation.read_df_from_mcpl(
            self.reference_mcpl, n=-1, columns={"weight"}
        )
        reference_count = len(count_df)
        del count_df
        if reference_count == 0:
            raise ValueError("The input contains no particles")
        too_large = [size for size in self.sample_sizes if size > reference_count]
        if too_large:
            raise ValueError(
                "Sample sizes exceed the {} available input particles: {}".format(
                    reference_count, too_large
                )
            )
        print(
            "[{}] Input contains {} particles.".format(self.name, reference_count),
            flush=True,
        )
        self._record_progress(stage="input_validated", input_count=reference_count)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        fits_dir.mkdir(exist_ok=True)
        resamples_dir.mkdir(exist_ok=True)

        fit_input_mcpl = self.reference_mcpl

        fit_paths = {
            method: {kernel: {} for kernel in self.kernels}
            for method in self.bandwidth_methods
        }
        bandwidth_paths = {
            method: {kernel: {} for kernel in self.kernels}
            for method in self.bandwidth_methods
        }
        resampled_paths = {
            method: {kernel: {} for kernel in self.kernels}
            for method in self.bandwidth_methods
        }
        evaluation_order = []
        shared_structure_model_path = None
        bandwidth_model_paths = {}

        for method in self.bandwidth_methods:
            for kernel in self.kernels:
                for sample_size in self.sample_sizes:
                    evaluation_number = len(evaluation_order) + 1
                    model_path = fits_dir / "fit-{}-{}-{}.xml".format(
                        method, kernel, sample_size
                    )
                    bandwidth_path = fits_dir / "fit-{}-{}-{}.bws".format(
                        method, kernel, sample_size
                    )

                    fit_parameters = dict(self.fit_parameters)
                    fit_parameters["N"] = sample_size
                    fit_parameters["bw"] = method
                    fit_parameters["kernel"] = kernel

                    bandwidth_key = (method, sample_size)
                    bandwidth_model_path = bandwidth_model_paths.get(bandwidth_key)
                    if bandwidth_model_path is not None:
                        fit_parameters["copy_from_xml_path"] = str(
                            bandwidth_model_path
                        )
                        fit_parameters["copy_fields"] = (
                            "PList",
                            "Geom",
                            "scaling",
                            "BW",
                        )
                    elif shared_structure_model_path is not None:
                        fit_parameters["copy_from_xml_path"] = str(
                            shared_structure_model_path
                        )
                        fit_parameters["copy_fields"] = ("PList", "Geom")

                    bandwidth_action = (
                        "reusing this method/sample-size bandwidth"
                        if bandwidth_model_path is not None
                        else "fitting the bandwidth"
                    )
                    print(
                        "[{}] Fit {}/{}: method={}, kernel={}, N={}; {}.".format(
                            self.name,
                            evaluation_number,
                            total_evaluations,
                            method,
                            kernel,
                            sample_size,
                            bandwidth_action,
                        ),
                        flush=True,
                    )
                    self._record_progress(
                        stage="fit_started",
                        current_evaluation=evaluation_number,
                        current_combination=[method, kernel, sample_size],
                    )
                    model_result, bw_result = data_augmentation.fit(
                        mcpl_file_path=str(fit_input_mcpl),
                        xml_file_path=str(model_path),
                        bw_file_path=str(bandwidth_path),
                        **fit_parameters
                    )
                    model_path = Path(model_result).resolve()
                    print(
                        "[{}] Fit {}/{} complete: {}.".format(
                            self.name, evaluation_number, total_evaluations, model_path
                        ),
                        flush=True,
                    )
                    self._record_progress(
                        stage="fit_completed",
                        current_evaluation=evaluation_number,
                        current_combination=[method, kernel, sample_size],
                    )
                    if shared_structure_model_path is None:
                        shared_structure_model_path = model_path
                    if bandwidth_model_path is None:
                        bandwidth_model_paths[bandwidth_key] = model_path

                    fit_paths[method][kernel][sample_size] = model_path
                    bandwidth_paths[method][kernel][sample_size] = (
                        Path(bw_result).resolve() if bw_result is not None else None
                    )

                    resampled_path = resamples_dir / (
                        "resample-{}-{}-{}.mcpl.gz".format(
                            method, kernel, sample_size
                        )
                    )
                    print(
                        "[{}] Resampling fit {}/{} to {} particles.".format(
                            self.name, evaluation_number, total_evaluations, reference_count
                        ),
                        flush=True,
                    )
                    self._record_progress(
                        stage="resample_started",
                        current_evaluation=evaluation_number,
                        current_combination=[method, kernel, sample_size],
                    )
                    data_augmentation.resample(
                        xml_file_path=str(model_path),
                        mcpl_file_path=str(resampled_path),
                        amount=reference_count,
                        rng=rng,
                        overwrite_if_exists=False,
                    )
                    resampled_paths[method][kernel][sample_size] = resampled_path
                    evaluation_order.append((method, kernel, sample_size))
                    print(
                        "[{}] Resample {}/{} complete: {}.".format(
                            self.name, evaluation_number, total_evaluations, resampled_path
                        ),
                        flush=True,
                    )
                    self._record_progress(
                        stage="resample_completed",
                        completed_evaluations=evaluation_number,
                        current_combination=[method, kernel, sample_size],
                    )

        print(
            "[{}] Comparing {} resamples against the original input.".format(
                self.name, total_evaluations
            ),
            flush=True,
        )
        self._record_progress(stage="comparing")
        reference_df = data_augmentation.read_df_from_mcpl(
            self.reference_mcpl, n=-1, columns=set(MCPL_DATA_COLUMNS)
        )
        metrics_result = data_comparison.evaluate_pivots_against_reference(
            pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                (
                    resampled_paths[method][kernel][sample_size]
                    for method in self.bandwidth_methods
                    for kernel in self.kernels
                    for sample_size in self.sample_sizes
                ),
                columns=set(MCPL_DATA_COLUMNS),
            ),
            reference_df=reference_df,
            columns=columns,
            metrics=metrics,
            pivot_as_q=pivot_as_q,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
            verbose=verbose,
        )
        print(
            "[{}] Comparison complete.".format(self.name),
            flush=True,
        )
        self.result = {
            "name": self.name,
            "reference_mcpl": self.reference_mcpl,
            "run_info_path": self._run_info_path,
            "input_mcpl": fit_input_mcpl,
            "input_count": reference_count,
            "fit_input_mcpl": fit_input_mcpl,
            "bandwidth_methods": self.bandwidth_methods,
            "kernels": self.kernels,
            "sample_sizes": self.sample_sizes,
            "evaluation_order": tuple(evaluation_order),
            "fit_paths": fit_paths,
            "bandwidth_paths": bandwidth_paths,
            "resampled_paths": resampled_paths,
            "metrics": metrics_result,
        }
        print("[{}] Run completed successfully.".format(self.name), flush=True)
        return self.result


__all__ = [
    "DEFAULT_COMPARISON_COLUMNS",
    "DEFAULT_BANDWIDTH_METHODS",
    "DEFAULT_KERNELS",
    "Run",
]
