"""Run bandwidth/kernel sweeps and compare their resamples with an input.

The default sweep combines the ``silv``, ``knn``, and ``mlcv`` bandwidth
methods with the ``epa``, ``gaussian``, and ``box`` kernels for every requested
sample size. ``auto`` is supported when explicitly requested, but is not part
of the default sweep.

Input must be an MCPL/MCPL.GZ path. Run parameters, start time, and progress
are recorded in ``run_info.json``.
The run creates a seeded randomized fit input under ``inputs/``; each sample
size uses the same randomized particle ordering across methods and kernels.
Fit models and bandwidth files are stored under ``fits/``; generated MCPL
files are stored under ``resamples/``. Independent method/sample-size groups
can be fitted concurrently while reusing the shared model and bandwidths.
An existing ``run_info.json`` allows the run to resume missing work.

Fit outputs are named ``fit-{method}-{kernel}-{sample_size}.xml`` and
``fit-{method}-{kernel}-{sample_size}.bws``. Resamples are named
``resample-{method}-{kernel}-{sample_size}.mcpl.gz``.

The module prints flushed progress messages to stdout during execution.
"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterable
from numbers import Integral

import numpy as np
import pandas as pd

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
_UNSET = object()
_UNSERIALIZABLE_KEY = "__brightify_unserializable__"


def _json_safe(value):
    """Convert run metadata to JSON values without hiding unrecoverable objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return {
        _UNSERIALIZABLE_KEY: True,
        "type": "{}.{}".format(type(value).__module__, type(value).__qualname__),
        "repr": repr(value),
    }


def _contains_unserializable(value):
    if isinstance(value, dict):
        return _UNSERIALIZABLE_KEY in value or any(
            _contains_unserializable(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_unserializable(item) for item in value)
    return False


def _combination_key(combination):
    return "{}|{}|{}".format(*combination)


def _temporary_path(path):
    if path.name.endswith(".mcpl.gz"):
        return path.with_name(path.name[:-8] + ".tmp.mcpl.gz")
    return path.with_name(path.stem + ".tmp" + path.suffix)


def _fit_worker(mcpl_file_path, xml_file_path, bw_file_path, fit_parameters):
    """Run one KDSource fit in an isolated pool worker."""
    return data_augmentation.fit(
        mcpl_file_path=mcpl_file_path,
        xml_file_path=xml_file_path,
        bw_file_path=bw_file_path,
        **fit_parameters
    )


class Run:
    """Fit and compare a configurable bandwidth-method/kernel/sample-size sweep.

    The instance keeps the resolved MCPL input path. ``execute`` records run
    metadata, checks the available particle count, fits each configured
    combination using a seeded randomized input, resamples each model to the
    full input count, and compares those resamples against the original input.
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
        workers=1,
        subsample_seed=42,
    ):
        """Create a run without reading or fitting the input.

        Parameters
        ----------
        reference_mcpl : str or pathlib.Path
            Path to the MCPL input file. DataFrame inputs are not supported.
            The path is expanded and resolved; file existence is checked by
            :meth:`execute`.
        run_dir : str or pathlib.Path
            Directory for generated fit models, bandwidth files, randomized fit
            input, and resampled MCPL files. A new run refuses existing outputs;
            an existing ``run_info.json`` resumes the saved run.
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
        workers : int, default 1
            Number of concurrent KDSource fitting processes. The initial fit
            creates the shared model; independent method/sample-size groups
            are then fitted in parallel.
        subsample_seed : int, default 42
            Seed used to create the randomized, repeatable particle ordering
            from which each requested fit size is selected.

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
        if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if (
            isinstance(subsample_seed, bool)
            or not isinstance(subsample_seed, Integral)
            or subsample_seed < 0
        ):
            raise ValueError("subsample_seed must be a non-negative integer")
        self.workers = int(workers)
        self.subsample_seed = int(subsample_seed)
        self.fit_parameters = dict(fit_parameters or {})
        self.name = name or self.run_dir.name or "run"
        self.result = None
        self._run_info_path = self.run_dir / "run_info.json"
        self._run_info = None
        self._resume_model_path = None
        self._stored_comparison = None

        reserved = _FIT_OUTPUT_PARAMETERS.intersection(self.fit_parameters)
        if reserved:
            raise ValueError(
                "fit_parameters cannot set run-controlled parameter(s): {}".format(
                    ", ".join(sorted(reserved))
                )
            )

    @classmethod
    def from_run_info(cls, run_dir):
        """Restore a run configuration from its ``run_info.json`` file.

        Non-JSON fit parameters that are represented by a saved KDSource model
        are recovered from that model's PList and geometry. Other unsupported
        objects cannot be reconstructed from JSON alone and raise ``ValueError``.
        """
        run_dir = Path(run_dir).expanduser().resolve()
        info_path = run_dir / "run_info.json"
        with info_path.open("r", encoding="utf-8") as stream:
            run_info = json.load(stream)
        parameters = run_info.get("parameters", {})
        input_parameters = parameters.get("input", {})
        if input_parameters.get("type") != "mcpl" or not input_parameters.get("path"):
            raise ValueError("run_info.json does not contain a supported MCPL input")

        fit_parameters = dict(parameters.get("fit_parameters", {}))
        template_path = run_info.get("progress", {}).get("shared_structure_model")
        if template_path is not None:
            template_path = Path(template_path)
        if template_path is None or not template_path.is_file():
            template_path = None
            for candidate in sorted((run_dir / "fits").glob("fit-*.xml")):
                try:
                    data_augmentation.load_source(candidate)
                except Exception:
                    continue
                template_path = candidate.resolve()
                break

        if _contains_unserializable(fit_parameters):
            recoverable_keys = {
                "geometry",
                "pt",
                "trasl",
                "rot",
                "switch_x2z",
                "scaling",
            }
            unresolved = [
                key
                for key, value in fit_parameters.items()
                if _contains_unserializable(value) and key not in recoverable_keys
            ]
            if unresolved or template_path is None:
                details = ", ".join(unresolved) or "fit_parameters"
                raise ValueError(
                    "Cannot restore non-JSON fit parameter(s) from run_info.json"
                    " without a usable KDSource XML model: {}".format(details)
                )
            for key in recoverable_keys:
                if key in fit_parameters and _contains_unserializable(fit_parameters[key]):
                    del fit_parameters[key]

        comparison = dict(parameters.get("comparison", {}))
        instance = cls(
            reference_mcpl=input_parameters["path"],
            run_dir=run_dir,
            sample_sizes=parameters["sample_sizes"],
            fit_parameters=fit_parameters,
            name=parameters.get("name"),
            bandwidth_methods=parameters.get(
                "bandwidth_methods", DEFAULT_BANDWIDTH_METHODS
            ),
            kernels=parameters.get("kernels", DEFAULT_KERNELS),
            workers=parameters.get("workers", 1),
            subsample_seed=parameters.get("subsample_seed", 42),
        )
        instance._run_info = run_info
        instance._resume_model_path = template_path
        instance._stored_comparison = comparison
        return instance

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
                json.dump(_json_safe(self._run_info), stream, indent=2)
                stream.write("\n")
            return

        temporary_path = self._run_info_path.with_name(
            self._run_info_path.name + ".tmp"
        )
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(self._run_info), stream, indent=2)
            stream.write("\n")
        temporary_path.replace(self._run_info_path)

    def _record_progress(self, **updates):
        self._run_info["progress"].update(updates)
        self._save_run_info()

    def _record_evaluation(self, combination, stage, **details):
        progress = self._run_info["progress"]
        key = _combination_key(combination)
        evaluation = progress.setdefault("evaluations", {}).setdefault(key, {})
        evaluation.update({"stage": stage, **details})
        completed = sum(
            item.get("stage") == "resample_completed"
            for item in progress["evaluations"].values()
        )
        evaluation_number = (
            self.bandwidth_methods.index(combination[0])
            * len(self.kernels)
            * len(self.sample_sizes)
            + self.kernels.index(combination[1]) * len(self.sample_sizes)
            + self.sample_sizes.index(combination[2])
            + 1
        )
        self._record_progress(
            stage=stage,
            completed_evaluations=completed,
            current_evaluation=evaluation_number,
            current_combination=list(combination),
        )

    def _create_randomized_fit_input(self, input_count):
        """Create a stable randomized prefix large enough for all requested fits."""
        particle_count = min(input_count, max(100_000, max(self.sample_sizes)))
        output_path = (
            self.run_dir
            / "inputs"
            / "fit-input-{}-{}.mcpl.gz".format(
                self.subsample_seed, particle_count
            )
        )
        if output_path.is_file():
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = _temporary_path(output_path)
        if temporary_path.exists():
            temporary_path.unlink()

        selection = np.random.default_rng(self.subsample_seed).choice(
            input_count, size=particle_count, replace=False
        )
        output_rank = np.argsort(selection)
        sorted_selection = selection[output_rank]
        frames = []
        offset = 0
        source = data_augmentation.mcpl.MCPLFile(
            str(self.reference_mcpl), blocklength=100_000
        )
        for particle_block in source.particle_blocks:
            block_count = len(particle_block.ekin)
            first = int(np.searchsorted(sorted_selection, offset, side="left"))
            last = int(
                np.searchsorted(
                    sorted_selection, offset + block_count, side="left"
                )
            )
            if first != last:
                indices = sorted_selection[first:last] - offset
                block_data = {
                    column: getattr(particle_block, column)[indices]
                    for column in MCPL_DATA_COLUMNS
                    if getattr(particle_block, column, None) is not None
                }
                frame = pd.DataFrame(block_data)
                frame["__brightify_order"] = output_rank[first:last]
                frames.append(frame)
            offset += block_count
        if offset != input_count:
            raise RuntimeError(
                "Input particle count changed while creating the fit subsample"
            )
        if not frames:
            raise RuntimeError("Could not select particles from the MCPL input")
        shuffled = pd.concat(frames, ignore_index=True)
        if len(shuffled) != particle_count:
            raise RuntimeError(
                "Randomized fit input contains {} of {} selected particles".format(
                    len(shuffled), particle_count
                )
            )
        shuffled.sort_values("__brightify_order", inplace=True)
        shuffled.drop(columns="__brightify_order", inplace=True)
        data_augmentation.write_mcpl(shuffled, temporary_path)
        temporary_path.replace(output_path)
        return output_path

    def execute(
        self,
        columns=_UNSET,
        metrics=_UNSET,
        scaling_factor=_UNSET,
        normalize_01=_UNSET,
        pivot_as_q=_UNSET,
        rng=_UNSET,
        verbose=_UNSET,
    ):
        """Execute or resume the configured sweep.

        An existing ``run_info.json`` is treated as a resumable run. Use
        :meth:`from_run_info` to reconstruct its configuration without
        repeating constructor arguments. Omitted comparison arguments retain
        their saved values during resume.

        Raises
        ------
        RuntimeError
            If the run was already executed.
        ValueError
            If an existing run uses a different configuration.
        """
        if self.result is not None:
            raise RuntimeError("This Run has already been executed")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        comparison_names = (
            "columns",
            "metrics",
            "scaling_factor",
            "normalize_01",
            "pivot_as_q",
            "rng",
            "verbose",
        )
        supplied = dict(zip(comparison_names, (
            columns,
            metrics,
            scaling_factor,
            normalize_01,
            pivot_as_q,
            rng,
            verbose,
        )))
        is_resuming = self._run_info_path.exists()

        if is_resuming:
            if self._run_info is None:
                with self._run_info_path.open("r", encoding="utf-8") as stream:
                    self._run_info = json.load(stream)
            parameters = self._run_info.get("parameters", {})
            if self._stored_comparison is None:
                current = {
                    "name": self.name,
                    "run_dir": str(self.run_dir),
                    "input": {"type": "mcpl", "path": str(self.reference_mcpl)},
                    "sample_sizes": self.sample_sizes,
                    "bandwidth_methods": self.bandwidth_methods,
                    "kernels": self.kernels,
                    "fit_parameters": self.fit_parameters,
                    "workers": self.workers,
                    "subsample_seed": self.subsample_seed,
                }
                saved = {
                    key: parameters.get(key)
                    for key in current
                }
                if json.dumps(_json_safe(current), sort_keys=True) != json.dumps(
                    _json_safe(saved), sort_keys=True
                ):
                    raise ValueError(
                        "Existing run configuration differs; use "
                        "Run.from_run_info(run_dir) to resume it"
                    )

            saved_comparison = dict(
                self._stored_comparison
                if self._stored_comparison is not None
                else parameters.get("comparison", {})
            )
            effective = {}
            for name in comparison_names:
                value = supplied[name]
                if value is _UNSET:
                    effective[name] = saved_comparison.get(
                        name,
                        DEFAULT_COMPARISON_COLUMNS if name == "columns" else None,
                    )
                else:
                    if name in saved_comparison and json.dumps(
                        _json_safe(value), sort_keys=True
                    ) != json.dumps(_json_safe(saved_comparison[name]), sort_keys=True):
                        raise ValueError(
                            "Cannot change '{}' when resuming a run".format(name)
                        )
                    effective[name] = value
            self._stored_comparison = saved_comparison
            self._run_info["status"] = "in_progress"
            self._run_info.pop("error", None)
            self._run_info["resumed_at"] = datetime.now(timezone.utc).isoformat()
            self._save_run_info()
        else:
            effective = {
                name: (
                    DEFAULT_COMPARISON_COLUMNS
                    if name == "columns" and supplied[name] is _UNSET
                    else None
                    if name == "metrics" and supplied[name] is _UNSET
                    else 1.0
                    if name == "scaling_factor" and supplied[name] is _UNSET
                    else False
                    if name in ("normalize_01", "verbose") and supplied[name] is _UNSET
                    else True
                    if name == "pivot_as_q" and supplied[name] is _UNSET
                    else 42
                    if name == "rng" and supplied[name] is _UNSET
                    else supplied[name]
                )
                for name in comparison_names
            }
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
                    "workers": self.workers,
                    "subsample_seed": self.subsample_seed,
                    "comparison": effective,
                },
                "progress": {
                    "stage": "starting",
                    "completed_evaluations": 0,
                    "total_evaluations": (
                        len(self.bandwidth_methods)
                        * len(self.kernels)
                        * len(self.sample_sizes)
                    ),
                    "evaluations": {},
                },
            }
            self._stored_comparison = effective
            self._save_run_info(initial=True)

        try:
            result = self._execute(
                **effective,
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
        ``sample_sizes`` order. The initial fit creates a shared PList and
        geometry. Independent method/sample-size groups calculate their first
        kernel bandwidth concurrently; later kernels in each group reuse that
        saved bandwidth and scaling. Fits use a repeatable randomized prefix
        of the reference MCPL, while comparisons use the original input.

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
        workers : int, configured on the ``Run``
            Number of concurrent fit processes. Resampling and comparisons
            remain coordinated by the parent process.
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
            If outputs exist without a corresponding run information file.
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

        total_evaluations = (
            len(self.bandwidth_methods) * len(self.kernels) * len(self.sample_sizes)
        )
        fits_dir = self.run_dir / "fits"
        resamples_dir = self.run_dir / "resamples"
        fits_dir.mkdir(parents=True, exist_ok=True)
        resamples_dir.mkdir(parents=True, exist_ok=True)
        combinations = [
            (method, kernel, size)
            for method in self.bandwidth_methods
            for kernel in self.kernels
            for size in self.sample_sizes
        ]
        paths = {
            combo: (
                fits_dir / "fit-{}-{}-{}.xml".format(*combo),
                fits_dir / "fit-{}-{}-{}.bws".format(*combo),
                resamples_dir / "resample-{}-{}-{}.mcpl.gz".format(*combo),
            )
            for combo in combinations
        }
        resuming = "resumed_at" in self._run_info
        if not resuming:
            existing = [
                path for output_set in paths.values() for path in output_set
                if path.exists()
            ]
            if existing:
                raise FileExistsError(
                    "Run output already exists: {}".format(existing[0])
                )

        print(
            "[{}] Starting run: sample sizes {} across {} evaluations.".format(
                self.name, self.sample_sizes, total_evaluations
            ),
            flush=True,
        )
        print("[{}] Counting particles in {}.".format(self.name, self.reference_mcpl), flush=True)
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
        randomized_count = min(
            reference_count, max(100_000, max(self.sample_sizes))
        )
        expected_fit_input = (
            self.run_dir
            / "inputs"
            / "fit-input-{}-{}.mcpl.gz".format(
                self.subsample_seed, randomized_count
            )
        )
        if not resuming and expected_fit_input.exists():
            raise FileExistsError(
                "Randomized fit input already exists: {}".format(expected_fit_input)
            )
        self._record_progress(stage="input_validated", input_count=reference_count)

        fit_input_mcpl = self._create_randomized_fit_input(reference_count).resolve()
        self._record_progress(randomized_fit_input=str(fit_input_mcpl))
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
        anchor = combinations[0]
        shared_model = None

        def find_shared_model():
            candidates = [self._resume_model_path] if self._resume_model_path else []
            candidates.extend(path[0] for path in paths.values())
            for candidate in candidates:
                if candidate is None or not candidate.is_file():
                    continue
                try:
                    data_augmentation.load_source(candidate)
                except Exception:
                    continue
                return candidate.resolve()
            return None

        def emit_fit_event(combo, stage, model_path=None):
            number = combinations.index(combo) + 1
            if stage == "fit_started":
                print(
                    "[{}] Fit {}/{}: method={}, kernel={}, N={}.".format(
                        self.name, number, total_evaluations, *combo
                    ),
                    flush=True,
                )
            elif stage == "fit_completed":
                print(
                    "[{}] Fit {}/{} complete: {}.".format(
                        self.name, number, total_evaluations, model_path
                    ),
                    flush=True,
                )
            self._record_evaluation(
                combo,
                stage,
                **({"fit_path": str(model_path)} if model_path else {}),
            )

        def fit_one(combo, copy_from=None, copy_fields=None, executor=None):
            model_path, bandwidth_path, resampled_path = paths[combo]
            if resampled_path.exists() and not model_path.exists():
                raise ValueError(
                    "Resample exists without its model: {}".format(resampled_path)
                )
            if model_path.is_file():
                data_augmentation.load_source(model_path)
                for temporary in (
                    _temporary_path(model_path),
                    _temporary_path(bandwidth_path),
                ):
                    if temporary.exists():
                        temporary.unlink()
                emit_fit_event(combo, "fit_completed", model_path.resolve())
                return None

            temporary_model = _temporary_path(model_path)
            temporary_bandwidth = _temporary_path(bandwidth_path)
            for temporary in (temporary_model, temporary_bandwidth):
                if temporary.exists():
                    temporary.unlink()
            method, kernel, sample_size = combo
            fit_parameters = dict(self.fit_parameters)
            fit_parameters.update(
                {"N": sample_size, "bw": method, "kernel": kernel}
            )
            if copy_from is not None:
                for parameter in ("geometry", "pt", "trasl", "rot", "switch_x2z"):
                    fit_parameters.pop(parameter, None)
                fit_parameters["copy_from_xml_path"] = str(copy_from)
                fit_parameters["copy_fields"] = tuple(copy_fields)
            emit_fit_event(combo, "fit_started")
            arguments = (
                str(fit_input_mcpl),
                str(temporary_model),
                str(temporary_bandwidth),
                fit_parameters,
            )
            if executor is None:
                result = _fit_worker(*arguments)
                complete_fit(combo, result)
                return None
            return executor.submit(_fit_worker, *arguments)

        def complete_fit(combo, result):
            model_result, bandwidth_result = result
            source_model = Path(model_result)
            if not source_model.is_file():
                raise RuntimeError("KDSource did not create model {}".format(source_model))
            model_path, bandwidth_path, _ = paths[combo]
            source_model.replace(model_path)
            if bandwidth_result is not None:
                source_bandwidth = Path(bandwidth_result)
                if source_bandwidth.is_file():
                    source_bandwidth.replace(bandwidth_path)
            data_augmentation.load_source(model_path)
            emit_fit_event(combo, "fit_completed", model_path.resolve())
            return model_path.resolve()

        def run_fit_batch(jobs, executor):
            futures = {}
            failures = []
            for combo, copy_from, copy_fields in jobs:
                try:
                    future = fit_one(combo, copy_from, copy_fields, executor)
                    if future is not None:
                        futures[future] = combo
                except Exception as exc:
                    failures.append(exc)
            for future in as_completed(futures):
                combo = futures[future]
                try:
                    complete_fit(combo, future.result())
                except Exception as exc:
                    failures.append(exc)
            if failures:
                raise failures[0]

        template_path = find_shared_model()
        with (
            ProcessPoolExecutor(max_workers=self.workers)
            if self.workers > 1
            else nullcontext(None)
        ) as executor:
            anchor_model_path = paths[anchor][0]
            if anchor_model_path.is_file():
                data_augmentation.load_source(anchor_model_path)
                emit_fit_event(anchor, "fit_completed", anchor_model_path.resolve())
            else:
                fit_one(
                    anchor,
                    copy_from=(
                        template_path if template_path != anchor_model_path else None
                    ),
                    copy_fields=("PList", "Geom"),
                    executor=None,
                )
                template_path = anchor_model_path.resolve()
            shared_model = anchor_model_path.resolve()
            self._resume_model_path = shared_model
            self._record_progress(shared_structure_model=str(shared_model))

            first_kernel = self.kernels[0]
            first_kernel_jobs = [
                (
                    (method, first_kernel, size),
                    shared_model,
                    ("PList", "Geom"),
                )
                for method in self.bandwidth_methods
                for size in self.sample_sizes
                if (method, first_kernel, size) != anchor
            ]
            run_fit_batch(first_kernel_jobs, executor)

            later_kernel_jobs = [
                (
                    (method, kernel, size),
                    paths[(method, first_kernel, size)][0],
                    ("PList", "Geom", "scaling", "BW"),
                )
                for method in self.bandwidth_methods
                for size in self.sample_sizes
                for kernel in self.kernels[1:]
            ]
            run_fit_batch(later_kernel_jobs, executor)

        for combo in combinations:
            model_path, bandwidth_path, resampled_path = paths[combo]
            if not model_path.is_file():
                raise RuntimeError("Fit output is missing: {}".format(model_path))
            fit_paths[combo[0]][combo[1]][combo[2]] = model_path.resolve()
            bandwidth_paths[combo[0]][combo[1]][combo[2]] = (
                bandwidth_path.resolve() if bandwidth_path.is_file() else None
            )
            if resampled_path.is_file():
                resampled_paths[combo[0]][combo[1]][combo[2]] = resampled_path
                self._record_evaluation(
                    combo, "resample_completed", resample_path=str(resampled_path)
                )
                continue
            temporary_resample = _temporary_path(resampled_path)
            if temporary_resample.exists():
                temporary_resample.unlink()
            number = combinations.index(combo) + 1
            print(
                "[{}] Resampling fit {}/{} to {} particles.".format(
                    self.name, number, total_evaluations, reference_count
                ),
                flush=True,
            )
            self._record_evaluation(combo, "resample_started")
            data_augmentation.resample(
                xml_file_path=str(model_path),
                mcpl_file_path=str(temporary_resample),
                amount=reference_count,
                rng=rng,
                overwrite_if_exists=False,
            )
            temporary_resample.replace(resampled_path)
            resampled_paths[combo[0]][combo[1]][combo[2]] = resampled_path
            print(
                "[{}] Resample {}/{} complete: {}.".format(
                    self.name, number, total_evaluations, resampled_path
                ),
                flush=True,
            )
            self._record_evaluation(
                combo, "resample_completed", resample_path=str(resampled_path)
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
        print("[{}] Comparison complete.".format(self.name), flush=True)
        evaluation_order = tuple(combinations)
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
            "evaluation_order": evaluation_order,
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
