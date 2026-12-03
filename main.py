import yaml
import argparse
import numpy as np
import tensorflow as tf

from src.plots import Plots
from src.conjunction import Conjunction
from src.utils import monte_carlo_integration
from src.gpr.build_al import run_active_learning
from src.ocp.build_ocp import generate_casadi_fn
from src import get_run_directory, initialize_run_directory

from pathlib import Path


# suppress tensorflow warnings
tf.get_logger().setLevel("ERROR")
# set number of decimal places
np.set_printoptions(precision=10, suppress=False)

def ocp_setup(ocp_cfg, conj):

    ocp_name = ocp_cfg.get("name", "instanton")
    if ocp_cfg.get("preload", True):
        import casadi as ca
        print("[OCP] loading previously saved casadi function", flush=True)
        file_name = ocp_name + '.casadi'
        model_dir = get_run_directory() / "models"
        try:
            return ca.Function.load(str(model_dir / file_name))
        except FileNotFoundError:
            print("failed")
            raise FileNotFoundError(f"Casadi function not found in {model_dir}.")
    else:
        print("[OCP] compiling new casadi function", flush=True)
        return generate_casadi_fn(ocp_name, conj, ocp_cfg.get("save_model", True))


def gpr_setup(gpr_cfg, ocp, conj):

    sol = None
    if gpr_cfg.get("preload", False):
        from trieste.bayesian_optimizer import OptimizationResult
        model_dir = get_run_directory() / "models/gpr"
        print(f"[GPR] loading prelearned GPR model FROM {model_dir}", flush=True)
        try:
            sol = OptimizationResult.from_path(model_dir)
        except FileNotFoundError:
            print("failed")
            raise FileNotFoundError(f"Gaussian process model not found in {model_dir}.")

    if gpr_cfg.get("train", False):
        sol = run_active_learning(
            sol=sol,
            ocp=ocp,
            conj=conj,
            acquisition=gpr_cfg.get("acquisition"),
            warmup_iter=gpr_cfg.get("init_iter", 10),
            noise_variance=gpr_cfg.get("noise_variance", 1e-7),
            statistics=gpr_cfg.get("compute_statistics"),
            track_steps=gpr_cfg.get("track_steps", False),
            save=gpr_cfg.get("save_model", True),
        )
    if not sol:
        raise ValueError("[GPR] Must preload or train a gpr model before continue.")
    return sol.try_get_final_model(), sol.try_get_final_dataset()


def load_config(path) -> dict:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")

    return config


def main(config_path):

    config = load_config(config_path)

    name: str = config["name"]
    initialize_run_directory(run_name=name)

    gpr_cfg = config["gpr"]
    ocp_cfg = config["ocp"]
    mci_cfg = config["mci"]
    viz_cfg = config["viz"]
    conj_cfg = config["conjunction"]

    preload_gp  = gpr_cfg.get("preload", False)
    preload_ocp = ocp_cfg.get("preload", False)

    # make sure to retrain GP model when rebuilding the OCP
    if not preload_ocp and preload_gp:
        raise ValueError("[WARNING]: OCP might have changed, consider retraining the GP model.")

    # initial conjunction parameters
    conj = Conjunction(
        epsilon=conj_cfg.get("epsilon", 1e-4),
        sigma_r=conj_cfg.get("sigma_r", 500.0),
        sigma_t=conj_cfg.get("sigma_t", 1500.0),
        sigma_n=conj_cfg.get("sigma_n", 800.0),
    )

    # CASADI
    ocp = ocp_setup(ocp_cfg, conj)

    # GPR ACTIVE LEARNING
    gpr, data = gpr_setup(gpr_cfg, ocp, conj)

    # TOTAL PROBABILITY OF COLLISION
    mci = monte_carlo_integration(
        gpr, conj,
        realizations=mci_cfg.get("realizations", 320),
        evaluations=mci_cfg.get("evaluations", 32000),
        use_variance=mci_cfg.get("use_variance", False),
        show_convergence=mci_cfg.get("show_convergence", False),
    )

    if viz_cfg.get("enabled", False):
        print("[PLT] enabled")
        run_plots(viz_cfg, ocp, gpr, data, conj, mci)


def run_plots(viz_cfg, ocp, gpr, data, conj, mci):

    plotter = Plots(
        gpr, conj, mci,
        save_data=viz_cfg.get("save_tikz_data"),
    )
    plots_dir = get_run_directory() / "plots"
    plot_list = viz_cfg.get("plots", {}).items()

    for plot_name, plot_cfg in plot_list:
        plot_type = plot_cfg.get("type", "scatter3d")
        plot_grid = plot_cfg.get("grid", 200)

        if plot_cfg.get("show", False):
            print("  generating meshgrid")
            plotter.generate_meshgrid(plot_grid)
            if plot_type == "contour2d":
                print("  [2D contour plot]")
                plotter.contour_posterior_density(plot_name)
            if plot_type == "scatter3d":
                print("  [3D scatter plot]")
                plotter.scatter3_posterior_density(plot_name)
                if plot_cfg.get("acq_points", False):
                    print("  overlaying acquisition points")
                    plotter.overlay_acquisition_points(plot_name, data)
                if plot_cfg.get("search_box", False):
                    print("  overlaying sampling domain")
                    plotter.overlay_sampling_box(plot_name)
            if plot_type == "3d":
                print("  [3D surface plot: plotly]")
                plotter.plotly3_posterior_density()

    if viz_cfg.get("show_trajectories", False):
        print("  [Mean trajectory and Instanton]")
        plotter.plot_trajectories(ocp)

    if viz_cfg.get("save_tikz_data", False):
        print("  [Generating tex file for tikz isosurfaces' figures]")
        has_grid = any(item.get('show', False) for _, item in plot_list)
        if not has_grid:
            print("  generating meshgrid")
            plotter.generate_meshgrid(200)
        plotter.generate_tikz_isosurfaces()

    plotter.report_probability()
    plotter.show()
    if viz_cfg.get("save_plots", True):
        plotter.save(plots_dir)


def parse_args():
    parser = argparse.ArgumentParser(
        description="An LDT approach to learn Unsafe Rare Event probabilities using GPs"
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
