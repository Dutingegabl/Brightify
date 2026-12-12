"""Manage subsample-fit and resample comparisons against one MCPL reference."""

from pathlib import Path
from collections.abc import Iterable

from brightify import data_augmentation, data_comparison


DEFAULT_COMPARISON_COLUMNS = data_comparison.DEFAULT_COLUMNS
MCPL_DATA_COLUMNS = frozenset(data_augmentation.DEFAULT_COLUMNS_ORDER)
_FIT_OUTPUT_PARAMETERS = {
    "N",
    "mcpl_file_path",
    "xml_file_path",
    "bw_file_path",
    "copy_from_xml_path",
    "copy_fields",
}


class Run:
    """Fit a model for each requested reference subsample and compare resamples.

    ``reference_amount`` optionally limits how much reference data is read for
    comparison. Each fit uses its requested sample size through
    ``data_augmentation.fit(N=...)``. Every fitted model is resampled to the
    number of particles actually read from the reference.
    """

    def __init__(
        self,
        reference_mcpl,
        run_dir,
        sample_sizes,
        reference_amount=None,
        fit_parameters=None,
        name=None,
    ):
        self.reference_mcpl = Path(reference_mcpl).expanduser().resolve()
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.sample_sizes = self._validate_sample_sizes(sample_sizes)
        self.reference_amount = self._validate_optional_amount(
            reference_amount, "reference_amount"
        )
        self.fit_parameters = dict(fit_parameters or {})
        self.name = name or self.run_dir.name or "run"
        self.result = None

        reserved = _FIT_OUTPUT_PARAMETERS.intersection(self.fit_parameters)
        if reserved:
            raise ValueError(
                "fit_parameters cannot set run-controlled parameter(s): {}".format(
                    ", ".join(sorted(reserved))
                )
            )

    @staticmethod
    def _validate_optional_amount(amount, name):
        if amount is None:
            return None
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("{} must be a positive integer or None".format(name))
        return amount

    @classmethod
    def _validate_sample_sizes(cls, sample_sizes):
        if isinstance(sample_sizes, (str, bytes)) or not isinstance(
            sample_sizes, Iterable
        ):
            raise ValueError("sample_sizes must be a non-empty iterable of integers")
        sizes = list(sample_sizes)
        if not sizes:
            raise ValueError("At least one sample size is required")
        for size in sizes:
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError("sample size must be a positive integer")
        if len(set(sizes)) != len(sizes):
            raise ValueError("sample_sizes must not contain duplicates")
        return tuple(sizes)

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
        """Run all fits, resamples, and pivot comparisons.

        ``columns`` is passed directly to ``evaluate_pivots_against_reference``,
        so individual column names, formulas, and combinations are supported.
        The returned metric arrays follow ``sample_sizes`` order.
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
            for sample_size in self.sample_sizes
            for path in (
                fits_dir / "fit-{}.xml".format(sample_size),
                fits_dir / "fit-{}.bws".format(sample_size),
                resamples_dir / "resample-{}.mcpl.gz".format(sample_size),
            )
        ]
        if self.reference_amount is not None:
            output_paths.append(self.run_dir / "reference-limited.mcpl.gz")
        existing_outputs = [path for path in output_paths if path.exists()]
        if existing_outputs:
            raise FileExistsError(
                "Run output already exists: {}".format(existing_outputs[0])
            )

        reference_df = data_augmentation.read_df_from_mcpl(
            self.reference_mcpl,
            n=self.reference_amount if self.reference_amount is not None else -1,
            columns=set(MCPL_DATA_COLUMNS),
        )
        reference_count = len(reference_df)
        if reference_count == 0:
            raise ValueError("The reference MCPL contains no particles")
        too_large = [size for size in self.sample_sizes if size > reference_count]
        if too_large:
            raise ValueError(
                "Sample sizes exceed the {} available reference particles: {}".format(
                    reference_count, too_large
                )
            )

        self.run_dir.mkdir(parents=True, exist_ok=True)
        fits_dir.mkdir(exist_ok=True)
        resamples_dir.mkdir(exist_ok=True)

        fit_input_mcpl = self.reference_mcpl
        if self.reference_amount is not None:
            fit_input_mcpl = self.run_dir / "reference-limited.mcpl.gz"
            data_augmentation.write_df_to_mcpl(
                reference_df, fit_input_mcpl, force=False
            )

        fit_paths = {}
        resampled_paths = {}
        first_model_path = None

        for sample_size in self.sample_sizes:
            model_path = fits_dir / "fit-{}.xml".format(sample_size)
            bandwidth_path = fits_dir / "fit-{}.bws".format(sample_size)

            fit_parameters = dict(self.fit_parameters)
            fit_parameters["N"] = sample_size
            fit_parameters["copy_from_xml_path"] = (
                str(first_model_path) if first_model_path is not None else None
            )
            fit_parameters["copy_fields"] = ("PList", "Geom")
            model_result, _ = data_augmentation.fit(
                mcpl_file_path=str(fit_input_mcpl),
                xml_file_path=str(model_path),
                bw_file_path=str(bandwidth_path),
                **fit_parameters
            )
            model_path = Path(model_result).resolve()
            first_model_path = first_model_path or model_path
            fit_paths[sample_size] = model_path

            resampled_path = resamples_dir / "resample-{}.mcpl.gz".format(
                sample_size
            )
            data_augmentation.resample(
                xml_file_path=str(model_path),
                mcpl_file_path=str(resampled_path),
                amount=reference_count,
                rng=rng,
                overwrite_if_exists=False,
            )
            resampled_paths[sample_size] = resampled_path

        metrics_result = data_comparison.evaluate_pivots_against_reference(
            pivot_dfs=data_augmentation.iter_dfs_from_mcpl(
                resampled_paths.values(), columns=set(MCPL_DATA_COLUMNS)
            ),
            reference_df=reference_df,
            columns=columns,
            metrics=metrics,
            pivot_as_q=pivot_as_q,
            scaling_factor=scaling_factor,
            normalize_01=normalize_01,
            verbose=verbose,
        )
        self.result = {
            "name": self.name,
            "reference_mcpl": self.reference_mcpl,
            "reference_amount": reference_count,
            "fit_input_mcpl": fit_input_mcpl,
            "sample_sizes": self.sample_sizes,
            "fit_paths": fit_paths,
            "resampled_paths": resampled_paths,
            "metrics": metrics_result,
        }
        return self.result


__all__ = [
    "DEFAULT_COMPARISON_COLUMNS",
    "Run",
]
