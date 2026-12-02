from trieste.models.gpflow.builders import build_gpr
from trieste.models.gpflow.models import GaussianProcessRegression
from trieste.acquisition.rule import AcquisitionRule, EfficientGlobalOptimization
from trieste.acquisition.function.active_learning import PredictiveVariance
from trieste.bayesian_optimizer import BayesianOptimizer

from src import get_run_directory
from src.gpr.sampler import Sampler
from src.gpr.acquisition import ProbabilityVarianceReduction
from src.debug import compute_current_statistics

import numpy as np


ACQUISITION_REGISTRY = {
    "uniform": "predictive variance",
    "custom": "probability variance reduction",
}

def run_active_learning(
    sol,
    ocp,
    conj,
    acquisition,
    warmup_iter,
    noise_variance,
    statistics,
    track_steps=False,
    save=True,
):
    from typing import cast
    if not noise_variance or noise_variance==0: noise_variance = 1e-7

    # enable gp learning statistics
    compute_statistics = statistics.get("enabled", False)
    total_gp_evaluations = statistics.get("evaluations", 3200)
    total_gp_realizations = statistics.get("realizations", 3200)

    # build acquisition functions
    active_iter = 0
    acquisition_rules = []
    for name, fields in acquisition.items():
        acq_name = ACQUISITION_REGISTRY[name]
        acq_iter = fields.get("iter")
        if acq_name == "probability variance reduction":
            quadrature_points = conj.sample_multiple_initial_states(
                N=fields.get("quadrature_points", 3200)
            )
            acq_rule = cast(
                AcquisitionRule,
                EfficientGlobalOptimization(
                    builder=ProbabilityVarianceReduction(
                        quadrature_points=quadrature_points,
                        epsilon=conj.epsilon,
                        include_variance=False
                    )
                )
            )

        else:
            acq_rule = cast(
                AcquisitionRule,
                EfficientGlobalOptimization(builder=PredictiveVariance())
            )

        active_iter += acq_iter
        acquisition_rules.append((acq_name, acq_rule, acq_iter))


    print("[GPR] running active learning for new GPR model")
    print(f"[GPR] warm-up iterations: {warmup_iter}")
    print(f"[GPR] active iterations: {active_iter}")
    print(f"[GPR]   acquisition mode: {acquisition}")

    # build sampler
    x_lim, y_lim, z_lim = conj.compute_search_limits(sig=8)
    sampler = Sampler(
        ocp,
        warmup_iter,
        active_iter,
        x_lim, y_lim, z_lim
    )
    # retrieve or build new active learning setup
    if sol:
        data = sol.try_get_final_dataset()
        gpr  = sol.try_get_final_model()
    else:
        data = sampler.initial_data
        setup = build_gpr(
            sampler.initial_data,
            sampler.search_space,
            likelihood_variance=noise_variance
        )
        gpr = GaussianProcessRegression(setup)

# ------------------------------------------------------

    Pc_list=[]
    lo_list=[]
    hi_list=[]
    # p = lambda N:gaussian3(conj.cov_eci, N)
    # x_mc = p(N=3200)

    # x_mc = sample_pi(N=quadrature_points, mean=None, cov=conj.cov_eci)

    # Bayesian optimization loop
    bo = BayesianOptimizer(sampler.observer, sampler.search_space)
    print("[GPR] warmup done", flush=True)
    print("[GPR] starting active learning loop")
    for acq_name, acq_fn, steps in acquisition_rules:
        print(f"[GPR] stage: {acq_name}")

        if compute_statistics:
            for _ in range(steps):
                try:
                    # solve one iteration at a time to compute statistics
                    sol = bo.optimize(
                        num_steps=1,
                        datasets=data,
                        models=gpr,
                        acquisition_rule=acq_fn,
                        track_state=track_steps
                    )
                    gpr, data = sol.try_get_final_model(), sol.try_get_final_dataset()

                except KeyboardInterrupt:
                    break

                # MC INTEGRATION
                pc, lo, hi = compute_current_statistics(
                    gpr,
                    conj,
                    total_gp_evaluations,
                    total_gp_realizations
                )
                Pc_list.append(pc)
                lo_list.append(lo)
                hi_list.append(hi)
        else:
            try:
                # solve all iterations at once
                sol = bo.optimize(
                    num_steps=steps,
                    datasets=data,
                    models=gpr,
                    acquisition_rule=acq_fn,
                    track_state=track_steps
                )
                gpr, data = sol.try_get_final_model(), sol.try_get_final_dataset()

            except KeyboardInterrupt:
                break

    if not sol:
        raise ValueError("[GPR] Could not solve optimization - returned None")

    if save:
        import dill
        print("[GPR] saving GP model:", end=' ', flush=True)
        save_path = get_run_directory() / "models/gpr"
        save_path.mkdir(parents=True, exist_ok=True)
        dill.HIGHEST_PROTOCOL = 4  # protocol 5 hits a pickle bug in Python 3.11
        sol.save(str(save_path))
        print("done")

    if compute_statistics:
        print("[GPR] saving tikz data:", end=' ', flush=True)
        tikz_path = get_run_directory() / "tikz"
        tikz_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Pc = {10**Pc_list[-1]}")
        iterations = np.arange(1,len(Pc_list)+1).reshape(-1,1)
        data1 = np.column_stack((iterations,np.array(Pc_list)))
        data2 = np.column_stack((iterations,np.array(lo_list)))
        data3 = np.column_stack((iterations,np.array(hi_list)))
        np.savetxt(f"{tikz_path}/tikz_Pc.dat", data1, fmt="%.8f")
        np.savetxt(f"{tikz_path}/tikz_lo.dat", data2, fmt="%.8f")
        np.savetxt(f"{tikz_path}/tikz_hi.dat", data3, fmt="%.8f")
        print("done")


    return sol
