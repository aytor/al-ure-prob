import numpy as np
from scipy.special import logsumexp

def compute_current_statistics(
    gpr,
    conj,
    evaluations=3200,
    realizations=3200
):
    """
    This function computes the statistics of the probability Pc calculated as a
    Monte Carlo integral using the gaussian surrogate in gpr as a replacement for
    the ocp Q(x). Note that Q(x) >= 0, but the gpr can give negative values with
    some probability. We then apply a clipping strategy to force that the gpr is
    positive semidefinite.

    To compute the statistics of the Pc estimation we sample M GPs at each iteration
    and evaluate each GP at N different points sampled from the initial distribution p0.
    We obtain M values for Pc, one per GP, which we use to calculate the mean and
    variance of Pc.

    To that end, the MC integral explicitly computes the covariance K between the
    each sampled point needed for the acquisition function, which is the main difference
    with the src/utils/monte_carlo_integration function.

    Computing K is much increasingly expensive for larger number of evaluation
    points. Thus, we sample M from N=3200 different GP realizations to compute the statistics
    """

    anchor_points = conj.sample_multiple_initial_states(N=evaluations)

    mean, cov = gpr.predict_joint(anchor_points)  # [M, 1], [1, M, M]
    mean = np.asarray(mean)[:, 0]
    cov = np.asarray(cov)[0]

    M = mean.size
    K = 0.5 * (cov + cov.T) # ensure symmetry

    log_e = -np.maximum(mean,0.0) / conj.epsilon                                  # log e_j
    log_pc = logsumexp(log_e) - np.log(M)             # log P̄_c (plug-in)

    D, V = np.linalg.eigh(K)
    L = V * np.sqrt(np.clip(D, 0.0, None)) # we clip negative values in D
    z = np.random.default_rng(300).standard_normal((M, realizations))
    g = mean[:, None] + L @ z                            # [M, S]
    g = np.maximum(g, 0.0)                            # Q >= 0, so P_x <= 1
    log_pc_samples = logsumexp(-g / conj.epsilon, axis=0) - np.log(M)
    q = (1 - 0.95) / 2
    lo, med, hi = np.quantile(log_pc_samples, [q, 0.5, 1 - q])
    ln10 = np.log(10)

    # Pc = mc_integration(gpr, lambda N:gaussian3(conj.cov_eci, N))
    log_pc = log_pc/ln10
    lo = lo / ln10
    hi = hi / ln10

    return log_pc, lo, hi
