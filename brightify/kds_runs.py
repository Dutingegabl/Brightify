"""Reproducible, inspectable runs around Brightify's MCPL/KDSource workflow."""

import json
import math
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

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
    ):
        self.run_id = run_id
        self.reference_id = reference_id
        self.generated_path = Path(generated_path)
        self.reference_path = Path(reference_path)
        self.columns = tuple(columns)
        self.scaling_factor = scaling_factor
        self.normalize_01 = normalize_01
        self.metrics = metrics
        self.created_at = created_at or _timestamp()

    def to_dict(self):
        return {
            "run_id": self.run_id,
            "reference_id": self.reference_id,
            "generated_path": str(self.generated_path),
            "reference_path": str(self.reference_path),
            "columns": list(self.columns),
            "scaling_factor": _json_safe(self.scaling_factor),
            "normalize_01": self.normalize_01,
            "metrics": _json_safe(self.metrics),
            "created_at": self.created_at,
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
        )

    def plot(self, group, metric, columns=None, ax=None):
        """Plot one metric's per-column values and return ``(figure, axes)``."""
        import matplotlib.pyplot as plt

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


class RunsAnalysis:
    """Goodness metrics and fit/resampling insights grouped by reference data."""

    def __init__(self, runs):
        runs = list(runs)
        if not runs:
            raise ValueError("At least one run is required for analysis")
        if any(not run.result.comparisons for run in runs):
            raise ValueError("Every run must have at least one saved comparison")

        reference_groups = {}
        for run in runs:
            for comparison in run.result.comparisons:
                reference_path = comparison.get("reference_path")
                reference_id = comparison.get("reference_id")
                reference_key = str(
                    reference_path or reference_id or "<unknown reference>"
                )
                reference = reference_groups.setdefault(
                    reference_key,
                    {
                        "reference_path": reference_path,
                        "reference_ids": set(),
                        "comparison_count": 0,
                        "run_samples": {},
                    },
                )
                if reference_id is not None:
                    reference["reference_ids"].add(str(reference_id))
                reference["comparison_count"] += 1

                sample = reference["run_samples"].setdefault(
                    run.id,
                    {
                        "run_id": run.id,
                        "run_name": run.name,
                        "fit_parameters": self._flatten_parameters(
                            run.fit_parameters, "fit"
                        ),
                        "resample_parameters": self._flatten_parameters(
                            run.resample_parameters, "resample"
                        ),
                        "metric_samples": {},
                        "comparisons": [],
                    },
                )
                sample["comparisons"].append(
                    {
                        "generated_path": comparison.get("generated_path"),
                        "reference_path": reference_path,
                        "reference_id": reference_id,
                        "created_at": comparison.get("created_at"),
                        "normalize_01": comparison.get("normalize_01"),
                    }
                )
                self._collect_metrics(
                    comparison.get("metrics", {}), sample["metric_samples"]
                )

        self.references = {}
        for reference_key, reference in sorted(reference_groups.items()):
            comparisons = [
                comparison
                for sample in reference["run_samples"].values()
                for comparison in sample["comparisons"]
            ]
            normalized = all(
                comparison["normalize_01"] for comparison in comparisons
            )
            records = []
            for sample in reference["run_samples"].values():
                records.append(
                    {
                        **sample,
                        "comparison_count": len(sample["comparisons"]),
                        "generated_paths": sorted(
                            {
                                item["generated_path"]
                                for item in sample["comparisons"]
                                if item["generated_path"] is not None
                            }
                        ),
                        "metric_values": {
                            key: sum(values) / len(values)
                            for key, values in sample["metric_samples"].items()
                        },
                    }
                )
            if normalized and any(
                value < 0 or value > 1
                for record in records
                for value in record["metric_values"].values()
            ):
                raise ValueError(
                    "Metrics marked normalize_01 must be between 0 and 1"
                )

            self._score_records(records, normalized)
            self.references[reference_key] = {
                "reference_path": reference["reference_path"],
                "reference_ids": sorted(reference["reference_ids"]),
                "normalized_metrics": normalized,
                "records": records,
                "summary": self._summarize_reference(
                    reference["reference_path"],
                    reference["reference_ids"],
                    reference["comparison_count"],
                    records,
                    normalized,
                ),
            }

        self.summary = {
            "run_count": len(runs),
            "reference_count": len(self.references),
            "references": {
                key: reference["summary"]
                for key, reference in self.references.items()
            },
        }

    @staticmethod
    def _is_finite_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    @staticmethod
    def _rank_scores(values):
        """Return relative scores (1 is best) without assuming metric scales."""
        if len(values) == 1:
            return [(values[0][0], 0.5)]
        ordered = sorted(values, key=lambda item: item[1])
        scores = {}
        position = 0
        while position < len(ordered):
            end = position + 1
            while end < len(ordered) and ordered[end][1] == ordered[position][1]:
                end += 1
            average_rank = (position + end - 1) / 2
            score = 1 - average_rank / (len(ordered) - 1)
            for run_id, _ in ordered[position:end]:
                scores[run_id] = score
            position = end
        return list(scores.items())

    @classmethod
    def _collect_metrics(cls, metrics, samples):
        if not isinstance(metrics, dict):
            return
        for group, group_metrics in metrics.items():
            if not isinstance(group_metrics, dict):
                continue
            for metric, values in group_metrics.items():
                if isinstance(values, dict):
                    for column, value in values.items():
                        if cls._is_finite_number(value):
                            key = (str(group), str(metric), str(column))
                            samples.setdefault(key, []).append(float(value))
                elif cls._is_finite_number(values):
                    key = (str(group), str(metric), None)
                    samples.setdefault(key, []).append(float(values))

    @classmethod
    def _score_records(cls, records, normalized):
        metric_names = sorted(
            {key[:2] for record in records for key in record["metric_values"]}
        )
        component_scores = {key: {} for key in metric_names}
        for metric_name in metric_names:
            columns = sorted(
                {
                    key[2]
                    for record in records
                    for key in record["metric_values"]
                    if key[:2] == metric_name
                },
                key=lambda column: "" if column is None else column,
            )
            for column in columns:
                component = metric_name + (column,)
                available = [
                    (record["run_id"], record["metric_values"][component])
                    for record in records
                    if component in record["metric_values"]
                ]
                scores = (
                    [(run_id, 1 - value) for run_id, value in available]
                    if normalized
                    else cls._rank_scores(available)
                )
                for run_id, score in scores:
                    component_scores[metric_name].setdefault(run_id, []).append(score)

        for record in records:
            metric_scores = {}
            for metric_name in metric_names:
                values = component_scores[metric_name].get(record["run_id"], [])
                if values:
                    metric_scores["{}.{}".format(*metric_name)] = sum(values) / len(values)
            record["metric_scores"] = metric_scores
            record["goodness_score"] = (
                sum(metric_scores.values()) / len(metric_scores)
                if metric_scores
                else None
            )

    @staticmethod
    def _flatten_parameters(parameters, prefix):
        flattened = {}
        for name, value in parameters.items():
            key = "{}.{}".format(prefix, name)
            if isinstance(value, dict):
                flattened.update(RunsAnalysis._flatten_parameters(value, key))
            elif value is None or isinstance(value, (str, bool, int, float)):
                flattened[key] = value
        return flattened

    @staticmethod
    def _stats(values):
        if not values:
            return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {
            "count": len(values),
            "mean": mean,
            "std": math.sqrt(variance),
            "min": min(values),
            "max": max(values),
        }

    def _summarize_reference(
        self, reference_path, reference_ids, comparison_count, records, normalized
    ):
        metric_summary = {}
        for record in records:
            for key, value in record["metric_values"].items():
                metric_name = "{}.{}".format(key[0], key[1])
                column_name = key[2] if key[2] is not None else "value"
                metric_summary.setdefault(metric_name, {}).setdefault(
                    column_name, []
                ).append(value)
        metric_summary = {
            metric: {
                column: self._stats(values)
                for column, values in sorted(columns.items())
            }
            for metric, columns in sorted(metric_summary.items())
        }

        parameter_names = sorted(
            {
                key
                for record in records
                for key in (
                    set(record["fit_parameters"])
                    | set(record["resample_parameters"])
                )
            }
        )
        parameter_summary = {}
        for parameter in parameter_names:
            groups = {}
            numeric_values, goodness_values = [], []
            for record in records:
                values = dict(record["fit_parameters"])
                values.update(record["resample_parameters"])
                if parameter not in values or record["goodness_score"] is None:
                    continue
                value = values[parameter]
                group_key = json.dumps(_json_safe(value), sort_keys=True)
                groups.setdefault(group_key, {"value": value, "scores": []})
                groups[group_key]["scores"].append(record["goodness_score"])
                if self._is_finite_number(value):
                    numeric_values.append(float(value))
                    goodness_values.append(record["goodness_score"])

            correlation = self._pearson(numeric_values, goodness_values)
            parameter_summary[parameter] = {
                "groups": {
                    key: {
                        "value": group["value"],
                        **self._stats(group["scores"]),
                    }
                    for key, group in groups.items()
                },
                "pearson_r": correlation,
            }

        return {
            "reference_path": reference_path,
            "reference_ids": sorted(reference_ids),
            "comparison_count": comparison_count,
            "run_count": len(records),
            "normalized_metrics": normalized,
            "score_basis": (
                "1 - mean normalized metric error"
                if normalized
                else "mean per-metric relative rank"
            ),
            "goodness_score": self._stats(
                [
                    record["goodness_score"]
                    for record in records
                    if record["goodness_score"] is not None
                ]
            ),
            "metrics": metric_summary,
            "parameters": parameter_summary,
            "runs": [
                {
                    "run_id": record["run_id"],
                    "run_name": record["run_name"],
                    "comparison_count": record["comparison_count"],
                    "generated_paths": list(record["generated_paths"]),
                    "comparisons": list(record["comparisons"]),
                    "metrics": {
                        "{}.{}.{}".format(*key): value
                        for key, value in record["metric_values"].items()
                    },
                    "metric_scores": dict(record["metric_scores"]),
                    "goodness_score": record["goodness_score"],
                }
                for record in records
            ],
        }

    @staticmethod
    def _pearson(xs, ys):
        if len(xs) < 2:
            return None
        mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
        covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        variance_x = sum((x - mean_x) ** 2 for x in xs)
        variance_y = sum((y - mean_y) ** 2 for y in ys)
        if variance_x == 0 or variance_y == 0:
            return None
        return covariance / math.sqrt(variance_x * variance_y)

    def to_dict(self):
        """Return JSON-compatible aggregate statistics and per-run insights."""
        return _json_safe(self.summary)

    def _select_reference(self, reference):
        if reference is None:
            if len(self.references) != 1:
                raise ValueError(
                    "Select a reference path or id; analysis contains {} references".format(
                        len(self.references)
                    )
                )
            return next(iter(self.references))
        if reference in self.references:
            return reference
        for key, group in self.references.items():
            if reference in group["reference_ids"]:
                return key
        raise KeyError("Unknown reference {!r}".format(reference))

    def plot_goodness(self, reference=None, ax=None):
        """Plot run scores for one reference dataset (path or reference id)."""
        import matplotlib.pyplot as plt

        reference_key = self._select_reference(reference)
        group = self.references[reference_key]
        records = group["records"]
        if ax is None:
            figure, ax = plt.subplots()
        else:
            figure = ax.figure
        labels = [record["run_name"] for record in records]
        scores = [record["goodness_score"] for record in records]
        ax.bar(labels, scores)
        ax.set_ylabel("Combined goodness (higher is better)")
        ax.set_title(
            "Run goodness vs {}".format(
                group["reference_path"] or reference_key
            )
        )
        if group["normalized_metrics"]:
            ax.set_ylim(0, 1)
        figure.tight_layout()
        return figure, ax

    def plot_parameter(self, parameter, reference=None, ax=None):
        """Plot parameter goodness for one reference dataset (path or id)."""
        import matplotlib.pyplot as plt

        reference_key = self._select_reference(reference)
        group = self.references[reference_key]
        if parameter not in group["summary"]["parameters"]:
            raise KeyError("Unknown parameter {!r}".format(parameter))
        points = []
        for record in group["records"]:
            parameters = dict(record["fit_parameters"])
            parameters.update(record["resample_parameters"])
            score = record["goodness_score"]
            if parameter in parameters and score is not None:
                points.append((parameters[parameter], score))
        if not points:
            raise ValueError("Parameter {!r} has no plottable values".format(parameter))

        if ax is None:
            figure, ax = plt.subplots()
        else:
            figure = ax.figure
        if all(self._is_finite_number(value) for value, _ in points):
            ax.scatter(
                [value for value, _ in points],
                [score for _, score in points],
            )
        else:
            groups = {}
            for value, score in points:
                groups.setdefault(str(value), []).append(score)
            labels = list(groups)
            ax.bar(labels, [sum(groups[label]) / len(groups[label]) for label in labels])
        ax.set_xlabel(parameter)
        ax.set_ylabel("Combined goodness (higher is better)")
        ax.set_title("Goodness by {}".format(parameter))
        figure.tight_layout()
        return figure, ax


class Run:
    """One reproducible fit/resample run and its persisted results.

    ``run_dir`` is dedicated to this run. Its ``run.json`` manifest is updated
    as stages finish; MCPL and XML files remain separate, normal artifacts.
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
        self.name = name or self.id
        self.input_mcpl = Path(input_mcpl).expanduser().resolve()
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.model_path = self.run_dir / "model.xml"
        self.bws_path = self.run_dir / "model.bws"
        self.generated_mcpl_path = self.run_dir / "generated.mcpl.gz"
        self.fit_parameters = dict(fit_parameters or {})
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

    def resample(self, amount, rng=None, overwrite_if_exists=False):
        """Generate an MCPL file from this run's fitted model."""
        if self.result.model_path is None or not self.result.model_path.is_file():
            raise RuntimeError("Fit a model successfully before resampling")
        if self.generated_mcpl_path.exists() and not overwrite_if_exists:
            raise FileExistsError(
                "Generated MCPL file already exists: {}".format(self.generated_mcpl_path)
            )

        self.resample_parameters = {"amount": amount, "rng": _json_safe(rng)}
        started = self._begin_stage("resample")
        try:
            data_augmentation.resample(
                xml_file_path=str(self.result.model_path),
                mcpl_file_path=str(self.generated_mcpl_path),
                amount=amount,
                rng=rng,
                overwrite_if_exists=overwrite_if_exists,
            )
        except Exception as error:
            self._finish_stage("resample", started, error)
            raise
        self.result.generated_mcpl = self.generated_mcpl_path
        self._finish_stage("resample", started)
        return self.result.generated_mcpl

    def compare_to(
        self,
        reference,
        columns=None,
        scaling_factor=1.0,
        normalize_01=True,
        verbose=False,
    ):
        """Compare generated data to another run or an MCPL file.

        For a reference ``Run``, its generated MCPL is preferred, falling back
        to its input MCPL when it has not generated an output.
        """
        generated_path = self.result.generated_mcpl
        if generated_path is None or not generated_path.is_file():
            raise RuntimeError("Resample data successfully before comparing this run")

        if isinstance(reference, Run):
            reference_path = reference.result.generated_mcpl or reference.input_mcpl
            reference_id = reference.id
        else:
            reference_path = Path(reference).expanduser().resolve()
            reference_id = None
        if not Path(reference_path).is_file():
            raise FileNotFoundError("Reference MCPL file not found: {}".format(reference_path))

        selected_columns = tuple(
            DEFAULT_COMPARISON_COLUMNS if columns is None else columns
        )
        stage_name = "compare_{}".format(len(self.result.comparisons) + 1)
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
                reference_id=reference_id or str(reference_path),
                generated_path=generated_path,
                reference_path=reference_path,
                columns=selected_columns,
                scaling_factor=scaling_factor,
                normalize_01=normalize_01,
                metrics=metrics,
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
        """Aggregate every saved comparison across runs into goodness insights.

        Normalized metrics are combined as ``1 - mean(error)`` so zero error
        contributes the best score. Otherwise, metrics are combined using
        per-metric ranks to avoid scale differences dominating the result.
        """
        return RunsAnalysis(runs)


def compare_runs(run, reference, columns=None, scaling_factor=1.0, normalize_01=True, verbose=False):
    """Convenience function equivalent to ``run.compare_to(reference, ...)``."""
    return run.compare_to(
        reference=reference,
        columns=columns,
        scaling_factor=scaling_factor,
        normalize_01=normalize_01,
        verbose=verbose,
    )


__all__ = [
    "ComparisonResult",
    "DEFAULT_COMPARISON_COLUMNS",
    "Run",
    "RunsAnalysis",
    "RunResult",
    "compare_runs",
]
