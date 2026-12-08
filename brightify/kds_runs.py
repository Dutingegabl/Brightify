"""Reproducible, inspectable runs around Brightify's MCPL/KDSource workflow."""

import json
import hashlib
import math
import os
import tempfile
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
import matplotlib.pyplot as plt
from brightify import data_augmentation, data_comparison


DEFAULT_COMPARISON_COLUMNS = ("ekin", "x", "y", "z", "ux", "uy", "uz")
METADATA_VERSION = 1


def _json_safe(value, active=None):
    """Convert common Python and NumPy values to JSON-compatible values."""
    if active is None:
        active = set()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)

    cls = type(value)
    descriptor = {"__type__": "{}.{}".format(cls.__module__, cls.__qualname__)}
    object_id = id(value)
    if object_id in active:
        descriptor["repr"] = repr(value)
        return descriptor

    active.add(object_id)
    try:
        if isinstance(value, dict):
            return {
                str(key): _json_safe(item, active) for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            items = list(value)
            if isinstance(value, set):
                items.sort(key=repr)
            return [_json_safe(item, active) for item in items]
        if hasattr(value, "tolist"):
            return _json_safe(value.tolist(), active)
        if hasattr(value, "item"):
            return _json_safe(value.item(), active)
        try:
            attributes = vars(value)
        except TypeError:
            attributes = None
        if attributes:
            descriptor["attributes"] = _json_safe(attributes, active)
        else:
            descriptor["repr"] = repr(value)
        return descriptor
    finally:
        active.remove(object_id)


def _file_info(path):
    path = Path(path).expanduser().resolve()
    info = {"path": str(path)}
    if path.is_file():
        stat = path.stat()
        info.update({"size_bytes": stat.st_size, "modified_ns": stat.st_mtime_ns})
    return info


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _reference_label(path):
    name = Path(path).name
    for suffix in (".mcpl.gz", ".mcpl"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name or "reference_1"


class RunResult:
    """Artifacts and stage records produced by a :class:`Run`."""

    def __init__(
        self,
        model_path=None,
        bws_path=None,
        generated_mcpl=None,
        stages=None,
        timings=None,
        comparisons=None,
    ):
        self.model_path = Path(model_path) if model_path else None
        self.bws_path = Path(bws_path) if bws_path else None
        self.generated_mcpl = Path(generated_mcpl) if generated_mcpl else None
        self.stages = dict(stages or {})
        self.timings = dict(timings or {})
        self.sort_stages_and_timings()
        self.comparisons = list(comparisons or [])

    def sort_stages_and_timings(self):
        self.stages = {k: v for k, v in sorted(self.stages.items(), key=lambda item: item[1].get("started_at", ""))}
        self.timings = {k: v for k, v in sorted(self.timings.items(), key=lambda item: self.stages.get(item[0], {}).get("started_at", ""))}

    @property
    def status(self):
        statuses = [stage.get("status") for stage in self.stages.values()]
        if "failed" in statuses:
            return "failed"
        if "running" in statuses:
            return "running"
        if "completed" in statuses:
            return "completed"
        return "pending"

    def to_dict(self):
        return {
            "status": self.status,
            "model_path": str(self.model_path) if self.model_path else None,
            "bws_path": str(self.bws_path) if self.bws_path else None,
            "generated_mcpl": (
                str(self.generated_mcpl) if self.generated_mcpl else None
            ),
            "stages": _json_safe(self.stages),
            "timings": _json_safe(self.timings),
            "comparisons": _json_safe(self.comparisons),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            model_path=data.get("model_path"),
            bws_path=data.get("bws_path"),
            generated_mcpl=data.get("generated_mcpl"),
            stages=data.get("stages"),
            timings=data.get("timings"),
            comparisons=data.get("comparisons"),
        )


class ComparisonResult:
    """Metrics and provenance for comparing two MCPL datasets."""

    def __init__(
        self,
        run_id,
        reference_id,
        generated_path,
        reference_path,
        columns,
        scaling_factor,
        normalize_01,
        metrics,
        created_at=None,
        resample_parameters=None,
        comparison_id=None,
    ):
        self.run_id = run_id
        self.comparison_id = comparison_id
        self.reference_id = reference_id
        self.generated_path = Path(generated_path)
        self.reference_path = Path(reference_path)
        self.columns = tuple(columns)
        self.scaling_factor = scaling_factor
        self.normalize_01 = normalize_01
        self.metrics = metrics
        self.created_at = created_at or _timestamp()
        self.resample_parameters = dict(resample_parameters or {})

    def to_dict(self):
        return {
            "run_id": self.run_id,
            "comparison_id": self.comparison_id,
            "reference_id": self.reference_id,
            "generated_path": str(self.generated_path),
            "reference_path": str(self.reference_path),
            "columns": list(self.columns),
            "scaling_factor": _json_safe(self.scaling_factor),
            "normalize_01": self.normalize_01,
            "metrics": _json_safe(self.metrics),
            "created_at": self.created_at,
            "resample_parameters": _json_safe(self.resample_parameters),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            run_id=data["run_id"],
            reference_id=data.get("reference_id"),
            generated_path=data["generated_path"],
            reference_path=data["reference_path"],
            columns=data["columns"],
            scaling_factor=data["scaling_factor"],
            normalize_01=data["normalize_01"],
            metrics=data["metrics"],
            created_at=data.get("created_at"),
            resample_parameters=data.get("resample_parameters"),
            comparison_id=data.get("comparison_id"),
        )

    def plot(self, group, metric, columns=None, ax=None):
        """Plot one metric's per-column values and return ``(figure, axes)``."""

        values = None
        group_metrics = self.metrics.get(group, {})
        if metric in group_metrics:
            values = group_metrics[metric]
        if values is None:
            raise KeyError("Metric {!r} is not present in this comparison".format(metric))

        if isinstance(values, dict):
            selected = columns if columns is not None else sorted(values)
            labels = []
            scores = []
            for column in selected:
                value = values.get(column)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    labels.append(str(column))
                    scores.append(float(value))
            if not scores:
                raise ValueError(
                    "Metric {!r} has no numeric values for the selected columns".format(
                        metric
                    )
                )
        elif isinstance(values, (int, float)) and math.isfinite(float(values)):
            labels = [metric]
            scores = [float(values)]
        else:
            raise ValueError("Metric {!r} does not contain plottable values".format(metric))

        if ax is None:
            figure, ax = plt.subplots()
        else:
            figure = ax.figure
        ax.bar(labels, scores)
        ax.set_ylabel(metric)
        ax.set_title("{}: {} vs {}".format(metric, self.run_id, self.reference_id))
        figure.tight_layout()
        return figure, ax


class Run:
    """One reproducible fit/resample run and its persisted results.

    ``run_dir`` is dedicated to this run. Its ``run.json`` manifest is updated
    as stages finish; MCPL and XML files remain separate, normal artifacts.
    Unless ``name`` is supplied, the run's display name is the basename of
    ``run_dir``. The unique ``id`` remains independent of this display name.
    """

    def __init__(
        self,
        input_mcpl,
        run_dir,
        fit_parameters=None,
        name=None,
        run_id=None,
    ):
        self.id = run_id or uuid.uuid4().hex
        self.input_mcpl = Path(input_mcpl).expanduser().resolve()
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.name = name or self.run_dir.name or "run"
        self.model_path = self.run_dir / "model.xml"
        self.bws_path = self.run_dir / "model.bws"
        # Deprecated compatibility alias. New code should use comparisons in run.result.
        self.generated_mcpl_path = self.run_dir / "generated.mcpl.gz"
        self.fit_parameters = dict(fit_parameters or {})
        # Deprecated compatibility field for manifests created before on-demand resampling.
        self.resample_parameters = {}
        self.created_at = _timestamp()
        self.result = RunResult()
        self.metadata_path = self.run_dir / "run.json"

        if self.metadata_path.exists():
            raise FileExistsError(
                "Run manifest already exists: {}".format(self.metadata_path)
            )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.save()

    @property
    def status(self):
        return self.result.status

    @property
    def input_mcpl_path(self):
        """The input MCPL path, with an explicit path-oriented name."""
        return self.input_mcpl

    @property
    def latest_generated_mcpl_path(self):
        """The latest cache file created for a comparison, if one exists."""
        return self.result.generated_mcpl

    def to_dict(self):
        return {
            "metadata_version": METADATA_VERSION,
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "input_mcpl": _file_info(self.input_mcpl),
            "run_dir": str(self.run_dir),
            "fit_parameters": _json_safe(self.fit_parameters),
            "resample_parameters": _json_safe(self.resample_parameters),
            "result": self.result.to_dict(),
        }

    def save(self):
        """Atomically write the run manifest and return its path."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".run-", suffix=".json.tmp", dir=str(self.run_dir)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(self.to_dict(), file, indent=2, sort_keys=True)
                file.write("\n")
            os.replace(temporary_path, str(self.metadata_path))
        except Exception:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise
        return self.metadata_path

    @classmethod
    def load(cls, manifest_path):
        """Load a manifest for inspection and comparisons.

        Arbitrary runtime objects in parameters, such as KDSource geometry
        instances, are preserved as descriptive JSON data, not reconstructed.
        """
        manifest_path = Path(manifest_path).expanduser().resolve()
        with manifest_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        version = data.get("metadata_version")
        if version != METADATA_VERSION:
            raise ValueError(
                "Unsupported run metadata version: {!r}".format(version)
            )

        run = cls.__new__(cls)
        run.id = data["id"]
        run.name = data.get("name", run.id)
        run.created_at = data["created_at"]
        run.input_mcpl = Path(data["input_mcpl"]["path"])
        run.run_dir = Path(data.get("run_dir", manifest_path.parent))
        run.fit_parameters = data.get("fit_parameters", {})
        run.resample_parameters = data.get("resample_parameters", {})
        result_data = data.get("result", {})
        run.result = RunResult.from_dict(result_data)
        run.model_path = run.result.model_path or run.run_dir / "model.xml"
        run.bws_path = run.result.bws_path or run.run_dir / "model.bws"
        run.generated_mcpl_path = (
            run.result.generated_mcpl or run.run_dir / "generated.mcpl.gz"
        )
        run.metadata_path = manifest_path
        return run

    def _begin_stage(self, name):
        stage = {"status": "running", "started_at": _timestamp()}
        self.result.stages[name] = stage
        self.result.sort_stages_and_timings()
        self.save()
        return time.perf_counter()

    def _finish_stage(self, name, started, error=None):
        stage = self.result.stages[name]
        stage["finished_at"] = _timestamp()
        stage["duration_seconds"] = time.perf_counter() - started
        stage["status"] = "failed" if error is not None else "completed"
        if error is not None:
            stage["error"] = "{}: {}".format(type(error).__name__, error)
        self.result.timings[name] = stage["duration_seconds"]
        self.result.sort_stages_and_timings()
        self.save()

    def _model_fingerprint(self):
        if self.result.model_path is None or not self.result.model_path.is_file():
            return None
        digest = hashlib.sha256()
        with self.result.model_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def fit(self, **overrides):
        """Fit a KDSource model using ``data_augmentation.fit``."""
        if not self.input_mcpl.is_file():
            raise FileNotFoundError("Input MCPL file not found: {}".format(self.input_mcpl))
        if self.model_path.exists():
            raise FileExistsError("Model file already exists: {}".format(self.model_path))
        if self.bws_path.exists():
            raise FileExistsError("Bandwidths file already exists: {}".format(self.bws_path))


        self.fit_parameters.update(overrides)
        started = self._begin_stage("fit")
        try:
            model_path, bws_path = data_augmentation.fit(
                mcpl_file_path=str(self.input_mcpl),
                xml_file_path=str(self.model_path),
                bw_file_path=str(self.bws_path),
                **self.fit_parameters
            )
        except Exception as error:
            self._finish_stage("fit", started, error)
            raise
        self.result.model_path = Path(model_path)
        self.result.bws_path = Path(bws_path) if bws_path is not None else None
        self._finish_stage("fit", started)
        return self.result.model_path, self.result.bws_path

    def compare_to(
        self,
        reference,
        columns=None,
        scaling_factor=1.0,
        normalize_01=True,
        verbose=False,
        amount=None,
        rng=42,
        reference_run_generated=False,
        reference_id=None,
    ):
        """Resample this run's fitted model and compare the sample to ``reference``.

        ``reference`` may be an MCPL path or another :class:`Run`. A Run
        reference means its input MCPL by default; set
        ``reference_run_generated=True`` to compare against that Run's latest
        generated sample instead. This option only affects Run references.

        ``reference_id`` is a short label saved with the comparison and used
        to group results in :class:`RunsAnalysis`; it does not select the
        reference file. For Run references it defaults to ``reference.name``;
        for file paths it defaults to the filename without the MCPL suffix.

        The data being resampled is always this Run's fitted model. A fixed
        integer ``rng`` reuses a deterministic cached sample, while
        ``rng=None`` creates a fresh random sample for each call.
        """
        if amount is None:
            raise TypeError("amount is required when comparing a run")
        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
            raise ValueError("amount must be a positive integer")
        if self.result.model_path is None or not self.result.model_path.is_file():
            raise RuntimeError("Fit a model successfully before comparing this run")

        if isinstance(reference, Run):
            generated_reference = (
                reference.result.generated_mcpl
                if reference.result.generated_mcpl is not None
                and reference.result.generated_mcpl.is_file()
                else None
            )
            reference_path = (
                generated_reference
                if reference_run_generated and generated_reference is not None
                else reference.input_mcpl
            )
            reference_id = reference_id or reference.name
        else:
            reference_path = Path(reference).expanduser().resolve()
            if reference_id is None:
                reference_id = _reference_label(reference_path)
        if not Path(reference_path).is_file():
            raise FileNotFoundError("Reference MCPL file not found: {}".format(reference_path))

        selected_columns = tuple(
            DEFAULT_COMPARISON_COLUMNS if columns is None else columns
        )
        comparison_number = len(self.result.comparisons) + 1
        stage_name = "compare_{}".format(comparison_number)
        resample_parameters = {"amount": amount, "rng": _json_safe(rng)}

        comparison_dir = self.run_dir / "comparisons"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        reusable_rng = isinstance(rng, int) and not isinstance(rng, bool)
        if reusable_rng:
            key = json.dumps(
                {
                    "model": self._model_fingerprint(),
                    **resample_parameters,
                },
                sort_keys=True,
            )
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            generated_path = comparison_dir / "resample-{}.mcpl.gz".format(digest)
        else:
            generated_path = comparison_dir / "resample-{}.mcpl.gz".format(
                uuid.uuid4().hex
            )

        if not generated_path.is_file():
            resample_stage = "resample_{}".format(comparison_number)
            started_resample = self._begin_stage(resample_stage)
            try:
                data_augmentation.resample(
                    xml_file_path=str(self.result.model_path),
                    mcpl_file_path=str(generated_path),
                    amount=amount,
                    rng=rng,
                    overwrite_if_exists=False,
                )
            except Exception as error:
                self._finish_stage(resample_stage, started_resample, error)
                raise
            self._finish_stage(resample_stage, started_resample)

        self.result.generated_mcpl = generated_path
        started = self._begin_stage(stage_name)
        try:
            columns_to_read = set(selected_columns) | {"weight"}
            generated_data = data_augmentation.read_df_from_mcpl(
                generated_path, columns=columns_to_read
            )
            reference_data = data_augmentation.read_df_from_mcpl(
                reference_path, columns=columns_to_read
            )
            metrics = data_comparison.evaluate_all_metrics(
                df_p=generated_data,
                df_q=reference_data,
                columns=list(dict.fromkeys(selected_columns)),  # preserves order (or use selected_columns directly)
                scaling_factor=scaling_factor,
                normalize_01=normalize_01,  # set to True if you want all outputs in [0, 1]
                verbose=verbose,
            )
            comparison = ComparisonResult(
                run_id=self.id,
                comparison_id="compare_{}".format(comparison_number),
                reference_id=reference_id,
                generated_path=generated_path,
                reference_path=reference_path,
                columns=selected_columns,
                scaling_factor=scaling_factor,
                normalize_01=normalize_01,
                metrics=metrics,
                resample_parameters=resample_parameters,
            )
            self.result.comparisons.append(comparison.to_dict())
        except Exception as error:
            self._finish_stage(stage_name, started, error)
            raise
        self._finish_stage(stage_name, started)
        return comparison

    def plot_metrics(self, group="univariate", metric="wasserstein", comparison_index=-1, columns=None, ax=None):
        """Plot a metric from a saved comparison and return ``(figure, axes)``.
        Allowed values for ``group`` are ``"univariate"`` and ``"multivariate"``.
        """
        try:
            data = self.result.comparisons[comparison_index]
        except IndexError:
            raise IndexError("This run has no comparison at that index")
        return ComparisonResult.from_dict(data).plot(group, metric, columns=columns, ax=ax)

    @classmethod
    def analyze_runs(cls, runs):
        """Organize saved comparison metrics without combining metric scales."""
        return RunsAnalysis(runs)


def compare_runs(
    run,
    reference,
    columns=None,
    scaling_factor=1.0,
    normalize_01=True,
    verbose=False,
    amount=None,
    rng=42,
    reference_run_generated=False,
    reference_id=None,
):
    """Convenience function equivalent to ``run.compare_to(reference, ...)``."""
    return run.compare_to(
        reference=reference,
        columns=columns,
        scaling_factor=scaling_factor,
        normalize_01=normalize_01,
        verbose=verbose,
        amount=amount,
        rng=rng,
        reference_run_generated=reference_run_generated,
        reference_id=reference_id,
    )


class RunsAnalysis:
    """Organize comparison metrics by reference and calculation settings."""

    def __init__(self, runs):
        runs = list(runs)
        if not runs:
            raise ValueError("At least one run is required for analysis")
        if any(not run.result.comparisons for run in runs):
            raise ValueError("Every run must have at least one saved comparison")

        self.references = {}
        for run in runs:
            for comparison in run.result.comparisons:
                reference_path = comparison.get("reference_path")
                if not reference_path:
                    raise ValueError("A saved comparison is missing reference_path")
                reference_path = str(reference_path)
                reference_id = comparison.get("reference_id")
                if not reference_id or reference_id == reference_path:
                    reference_id = _reference_label(reference_path)
                existing = self.references.get(reference_id)
                if existing and existing["reference_path"] != reference_path:
                    raise ValueError(
                        "Reference id {!r} is used for multiple paths; pass "
                        "distinct reference_id values to compare_to()".format(
                            reference_id
                        )
                    )

                reference = self.references.setdefault(
                    reference_id,
                    {
                        "reference_id": reference_id,
                        "reference_path": reference_path,
                        "metric_groups": {},
                    },
                )
                normalized = bool(comparison.get("normalize_01", False))
                scaling_factor = comparison.get("scaling_factor", 1.0)
                metric_settings = (normalized, scaling_factor)
                group = reference["metric_groups"].setdefault(
                    metric_settings,
                    {
                        "normalize_01": normalized,
                        "scaling_factor": scaling_factor,
                        "comparisons": [],
                    },
                )
                group["comparisons"].append(
                    {
                        "run_id": run.id,
                        "run_name": run.name,
                        "comparison_id": comparison.get("comparison_id"),
                        "generated_path": comparison.get("generated_path"),
                        "reference_path": reference_path,
                        "created_at": comparison.get("created_at"),
                        "normalize_01": bool(
                            comparison.get("normalize_01", False)
                        ),
                        "scaling_factor": scaling_factor,
                        "fit_parameters": self._flatten_parameters(
                            run.fit_parameters, "fit"
                        ),
                        "resample_parameters": self._flatten_parameters(
                            comparison.get("resample_parameters", {}),
                            "resample",
                        ),
                        "metrics": comparison.get("metrics", {}),
                    }
                )

        self.summary = {
            "run_count": len({run.id for run in runs}),
            "reference_count": len(self.references),
            "references": {
                reference_id: {
                    "reference_id": reference["reference_id"],
                    "reference_path": reference["reference_path"],
                    "metric_groups": {
                        self._metric_group_key(normalized, scaling_factor): {
                            "normalize_01": group["normalize_01"],
                            "scaling_factor": group["scaling_factor"],
                            "comparison_count": len(group["comparisons"]),
                            "metric_summary": self._summarize_metrics(
                                group["comparisons"]
                            ),
                            "comparisons": list(group["comparisons"]),
                        }
                        for (normalized, scaling_factor), group in sorted(
                            reference["metric_groups"].items()
                        )
                    },
                }
                for reference_id, reference in sorted(self.references.items())
            },
        }

    @staticmethod
    def _metric_group_key(normalize_01, scaling_factor):
        return "normalize_01={};scaling_factor={}".format(
            str(normalize_01).lower(),
            scaling_factor,
        )

    @staticmethod
    def _flatten_parameters(parameters, prefix):
        flattened = {}
        for name, value in parameters.items():
            key = "{}.{}".format(prefix, name)
            if isinstance(value, dict):
                flattened.update(
                    RunsAnalysis._flatten_parameters(value, key)
                )
            elif value is None or isinstance(value, (str, bool, int, float)):
                flattened[key] = value
        return flattened

    @staticmethod
    def _summarize_metrics(comparisons):
        values = {}
        for comparison in comparisons:
            metrics = comparison["metrics"]
            if not isinstance(metrics, dict):
                continue
            for group_name, group_metrics in metrics.items():
                if not isinstance(group_metrics, dict):
                    continue
                for metric_name, metric_values in group_metrics.items():
                    if isinstance(metric_values, dict):
                        for column, value in metric_values.items():
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                key = "{}.{}.{}".format(
                                    group_name, metric_name, column
                                )
                                values.setdefault(key, []).append(float(value))
                    elif isinstance(metric_values, (int, float)) and not isinstance(
                        metric_values, bool
                    ):
                        key = "{}.{}".format(group_name, metric_name)
                        values.setdefault(key, []).append(float(metric_values))
        return {
            name: {
                "count": len(samples),
                "mean": sum(samples) / len(samples),
                "min": min(samples),
                "max": max(samples),
            }
            for name, samples in sorted(values.items())
        }

    def to_dict(self):
        """Return metrics grouped by reference, normalization, and scaling factor."""
        return _json_safe(self.summary)

    def _select_reference(self, reference):
        if reference is None:
            if len(self.references) != 1:
                raise ValueError(
                    "Select a reference_id; analysis contains {} references".format(
                        len(self.references)
                    )
                )
            return next(iter(self.references))
        if reference not in self.references:
            raise KeyError("Unknown reference_id {!r}".format(reference))
        return reference

    def _select_comparisons(self, reference, normalize_01, scaling_factor):
        reference_id = self._select_reference(reference)
        groups = self.references[reference_id]["metric_groups"]
        if normalize_01 is None:
            normalization_modes = {key[0] for key in groups}
            if len(normalization_modes) != 1:
                raise ValueError(
                    "Select normalize_01=True or False; this reference has "
                    "comparisons with both normalization modes"
                )
            normalize_01 = next(iter(normalization_modes))

        scaling_groups = {
            key[1]: group
            for key, group in groups.items()
            if key[0] == normalize_01
        }
        if not scaling_groups:
            raise ValueError(
                "No comparisons for reference {!r} with normalize_01={!r}".format(
                    reference_id, normalize_01
                )
            )
        if scaling_factor is None:
            if len(scaling_groups) != 1:
                raise ValueError(
                    "Select scaling_factor; this reference has comparisons "
                    "with multiple scaling factors for normalize_01={!r}".format(
                        normalize_01
                    )
                )
            scaling_factor = next(iter(scaling_groups))
        if scaling_factor not in scaling_groups:
            raise ValueError(
                "No comparisons for reference {!r} with normalize_01={!r} "
                "and scaling_factor={!r}".format(
                    reference_id, normalize_01, scaling_factor
                )
            )
        return reference_id, scaling_groups[scaling_factor]["comparisons"]

    @staticmethod
    def _metric_values(comparison, group, metric, column):
        metric_values = comparison["metrics"].get(group, {}).get(metric)
        if isinstance(metric_values, dict):
            if column is None:
                if len(metric_values) != 1:
                    raise ValueError(
                        "Specify column for metric {!r}; it has {} values".format(
                            metric, len(metric_values)
                        )
                    )
                return next(iter(metric_values.values()))
            if column not in metric_values:
                raise KeyError("Unknown metric column {!r}".format(column))
            return metric_values[column]
        if metric_values is None:
            raise KeyError("Metric {!r} is not present in this comparison".format(metric))
        return metric_values

    def plot_metrics(
        self,
        metric,
        group="univariate",
        column=None,
        reference=None,
        normalize_01=None,
        scaling_factor=None,
        ax=None,
    ):
        """Plot one metric without mixing normalization or scaling settings."""
        reference_id, comparisons = self._select_comparisons(
            reference, normalize_01, scaling_factor
        )
        selected_normalization = comparisons[0]["normalize_01"]
        labels, values = [], []
        for comparison in comparisons:
            value = self._metric_values(comparison, group, metric, column)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                label = comparison["run_name"]
                if comparison["comparison_id"]:
                    label = "{} ({})".format(label, comparison["comparison_id"])
                labels.append(label)
                values.append(float(value))
        if not values:
            raise ValueError("Metric {!r} has no numeric values to plot".format(metric))
        if ax is None:
            figure, ax = plt.subplots()
        else:
            figure = ax.figure
        ax.bar(labels, values)
        ax.set_ylabel(metric)
        ax.set_title(
            "{}{} (scaling_factor={}) vs {}".format(
                metric,
                " (normalized)" if selected_normalization else " (not normalized)",
                comparisons[0]["scaling_factor"],
                reference_id,
            )
        )
        figure.tight_layout()
        return figure, ax

    def plot_parameter(
        self,
        parameters,
        metric,
        group="univariate",
        column=None,
        reference=None,
        normalize_01=None,
        scaling_factor=None,
        ax=None,
    ):
        """Plot metric values for every observed combination of parameters.

        Parameter names use their analysis prefixes, for example
        ``"fit.bandwidth"`` or ``"resample.amount"``. Normalization and
        scaling-factor settings are selected independently.
        """
        parameter_names = [parameters] if isinstance(parameters, str) else list(parameters)
        if not parameter_names:
            raise ValueError("At least one parameter is required")
        reference_id, comparisons = self._select_comparisons(
            reference, normalize_01, scaling_factor
        )
        labels, values = [], []
        for comparison in comparisons:
            all_parameters = dict(comparison["fit_parameters"])
            all_parameters.update(comparison["resample_parameters"])
            if any(name not in all_parameters for name in parameter_names):
                continue
            value = self._metric_values(comparison, group, metric, column)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            combination = ", ".join(
                "{}={}".format(name, all_parameters[name])
                for name in parameter_names
            )
            labels.append("{} ({})".format(combination, comparison["run_name"]))
            values.append(float(value))
        if not values:
            raise ValueError(
                "No comparisons contain all selected parameters and a numeric metric"
            )
        if ax is None:
            figure, ax = plt.subplots()
        else:
            figure = ax.figure
        ax.bar(labels, values)
        ax.set_xlabel(", ".join(parameter_names))
        ax.set_ylabel(metric)
        ax.set_title(
            "{} by parameter combination (normalize_01={}, scaling_factor={}) "
            "vs {}".format(
                metric,
                comparisons[0]["normalize_01"],
                comparisons[0]["scaling_factor"],
                reference_id,
            )
        )
        figure.tight_layout()
        return figure, ax


__all__ = [
    "ComparisonResult",
    "DEFAULT_COMPARISON_COLUMNS",
    "Run",
    "RunsAnalysis",
    "RunResult",
    "compare_runs",
]
