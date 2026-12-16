import os
from pathlib import Path
import kdsource.api as kds
from brightify.kds_sweep import SweepConfig, run_sweep
import faulthandler
import sys
from brightify.comparison_plotting import plot_comparison_results, plot_raw_and_norm01
import matplotlib.pyplot as plt

# faulthandler.enable(file=sys.stderr, all_threads=True)
# faulthandler.dump_traceback_later(30, repeat=True, file=sys.stderr, exit=False)

def _slurm_workers(default: int = 1) -> int:
    val = os.environ.get("SLURM_CPUS_PER_TASK")
    if val and val.isdigit() and int(val) > 0:
        return int(val)
    return default


if __name__ == "__main__":
    cfg = SweepConfig(
        output_directory=Path("./sweep_attempt_6"),
        input_mcpl_path=Path("./examples/uniform/output.mcpl.gz"),
        input_particle_cap=1000000,
        input_geometry=kds.Geometry(
            metrics=[kds.geom.SurfXY(), kds.geom.Energy()],
            trasl=None,
            rot=None,
        ),
        subsample_sizes = [10000, 50000, 100000, 500000],
        comparison_metrics=["kolmogorov_smirnov_test", "wasserstein_distance", "population_stability_index", "kl_divergence", "js_distance", "energy_distance", "mmd_squared", "c2st"],
        kernels=["box", "epa", "gaussian"],
        bandwidth_methods=["silv", "knn","mlcv"], # 
        max_workers=_slurm_workers(default=4),
    )

    report = run_sweep(cfg)
    print("Results:", report.results_path)
    print("Peak RSS (bytes):", report.peak_memory_bytes)
    print("Peak memory by stage (bytes):", report.peak_memory_by_stage_bytes)
    print("Timings (s):", report.timings_seconds)
    print("Per-fit/resample timings (s):", report.task_timings_seconds)
    print(report.summary_df())
    print(report.to_json())
    
    #faulthandler.cancel_dump_traceback_later()

    plot_comparison_results(csv_path = cfg.output_directory / cfg.results_filename, value_column="norm01", title="BLAH")
    plt.show()
