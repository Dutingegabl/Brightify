import argparse
import os
from pathlib import Path
import kdsource.api as kds
import brightify as bfy
from brightify.kds_sweep import SweepConfig, run_sweep

def _slurm_workers(default: int = 1) -> int:
    val = os.environ.get("SLURM_CPUS_PER_TASK")
    if val and val.isdigit() and int(val) > 0:
        return int(val)
    return default

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-mcpl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--particle-cap", type=int, required=False, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = SweepConfig(
        input_mcpl_path=args.input_mcpl,
        input_particle_cap=args.particle_cap,
        input_geometry=kds.Geometry(
            metrics=[kds.geom.Energy(), kds.geom.SurfXY(z=25), kds.geom.Isotrop()],
            trasl=None,
            rot=None,
        ),
        subsample_sizes=[80,800],
        kernels=["box", "epa"],#, "gaussian"],
        bandwidth_methods=["silv", "knn", "mlcv"],
        comparison_metrics=[
            # "kolmogorov_smirnov_test",
            # "wasserstein_distance",
            # "population_stability_index",
            "kl_divergence",
            "js_distance",
            # "energy_distance",
            # "mmd_squared",
            # "c2st",
        ],
        comparison_columns=["ekin", "x"], #"y", "ux", "uy", "uz"],
    )

    primary_protons = 2.244e08
    pCurrent = 1
    pos_size_x = 1
    pos_size_y = 1
    dir_size = 1
    model_method = "adaptive"

    def calc_brightness_model(
        size: int,
        method: str,
        kernel: str,
        resample_path: Path,
        model_path: Path,
        out_dir: Path,
    ) -> None:
        # Example: run your extra step on `resample_path` before cleanup
        model = bfy.Flat(str(resample_path), primary_protons = primary_protons,
                            pCurrent=pCurrent, pos_size_x=pos_size_x, pos_size_y=pos_size_y, dir_size=dir_size)
        model.calculate(method=model_method)
        save_path = out_dir / f"n{size}_{method}_{kernel}_model.bfy"
        model.save(save_path, method=model_method)
        del model

    # input_model = bfy.Flat(str(args.input_mcpl), primary_protons = primary_protons,
    #                         pCurrent=pCurrent, pos_size_x=pos_size_x, pos_size_y=pos_size_y, dir_size=dir_size)
    # input_model.calculate(method=model_method)
    # input_model.save(Path(args.output_dir) / "input_model.bfy", method = model_method)
    # del input_model

    run_sweep(
        cfg,
        output_directory=args.output_dir,
        n_fit_threads=_slurm_workers(default=4),
        keep_subsample_mcpl_files=False,
        n_resample_datas_simultan=50,
        post_resample_function = calc_brightness_model,
        keep_resample_mcpl_files = False,
        n_comparison_threads = 8,
        memory_poll_interval = 0.05,
        subsample_verbose = True,
        fit_verbose = True,
        resample_verbose = True,
        comparison_verbose = True
    )
