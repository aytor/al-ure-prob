import numpy as np
import tensorflow as tf

from scipy.special import log_ndtr
from matplotlib.colors import ListedColormap


def tf_log_ndtr(x):
    """
    Here we compute the Cumulative Distribution Function of a standard normal
    distribution, and then apply the log to it. It returns log CDF(x) where x
    can be an array of points.
    """
    return tf.numpy_function(
        log_ndtr, [x], Tout=tf.float64
    )

def log_integral_plugin_mean(mean, eps):
    M = len(mean)
    # using the plug-in mean of g(x) is simpler, we just clip it the mean
    exponent = -tf.maximum(mean, 0.0) / eps # Q >= 0
    return tf.reduce_logsumexp(exponent, axis=0) - tf.math.log(tf.cast(M, tf.float64))

def log_integral_marginal_expectation(mean, cov, eps):

    M = len(mean)
    # expectation of Px = exp( -max(g(x), 0.0) / eps) wrt g~GP has a closed-form
    sigma = tf.sqrt(tf.maximum(cov, 0.0))
    sigma = tf.maximum(sigma, 1e-12) # to avoid dividing by 0

    # expression in log scale
    term1 = tf_log_ndtr(-mean / sigma)
    term2 = -mean / eps + cov / (2.0 * eps**2)
    term3 = tf_log_ndtr(mean / sigma - sigma / eps)

    exponent = tf.reduce_logsumexp(
        tf.stack([term1, term2 + term3], axis=0),
        axis=0
    )
    return tf.reduce_logsumexp(exponent, axis=0) - tf.math.log(tf.cast(M, tf.float64))

def integrate(gpr, eps, integration_points, use_variance=False, compare=False):
    """
    We use the following idea to compute the integral:
        Pc = int { P_x p0(x) dx } = E_{x~p0}[P_x]
    The expectation is approximated using the sample-mean (M=sampled points):
        Pc = E_{x~p0}[P_x] = (1/M) * sum( P_x ) with x~p0
    Then we take the logarithm on both sides:
        ln Pc = sum( ln Px ) - ln(M) = ln( sum(Px) ) - ln(M)
    Two possible versions for the expectation of exp(-g(x)/epsilon) are considered:
        - including variance of g:
            E[exp(-max(g(x),0.0)/eps)] = CDF[-mean/sigma] + exp(-mean / eps + cov / (2.0 * eps**2)) * CDF[mean/sigma - sigma/eps]
        - not including variance of g (plug-in mean):
            E[exp(-max(g(x),0.0)/eps)] = exp(-max(mean,0.0) / eps)
    """
    # print(integration_points.shape)
    integration_points = np.array(integration_points)
    integration_points = tf.convert_to_tensor(integration_points, dtype=tf.float64)
    mean, cov = gpr.predict(integration_points) # returns [M, 1]

    mean = mean[:,0]
    cov = cov[:,0]

    if compare:
        logP_full = log_integral_marginal_expectation(mean, cov, eps)
        logP_mean = log_integral_plugin_mean(mean, eps)

        return [float(logP_full.numpy()), float(logP_mean.numpy())]

    else:
        if use_variance:
            logP = log_integral_marginal_expectation(mean, cov, eps)
        else:
            logP = log_integral_plugin_mean(mean, eps)
        return logP.numpy()


def monte_carlo_integration(
    gpr,
    conj,
    realizations=320,
    evaluations=32000,
    use_variance=False,
    show_convergence=False,
):
    epsilon = conj.epsilon

    print(f"[MCI] Computing integration | use variance of g(x): {use_variance} | show convergence: {show_convergence}", flush=True)
    if show_convergence:
        from scipy import stats

        n = 100
        initial_samples_per_realization = [
            conj.sample_multiple_initial_states(N=n)
            for _ in range(realizations)
        ]
        values_at_realization = [
            [integrate(gpr, epsilon, sample, use_variance)]
            for sample in initial_samples_per_realization
        ]
        for i, _ in enumerate(range(n, evaluations+1, n)):

            N = n*(i+1)
            print(f"[MCI]    iter: [{i+1}] | total samples used: {N}/{evaluations}", flush=True)

            for j in range(realizations):

                # the integral can be updated recursively due to sample-mean approximation
                new_samples = conj.sample_multiple_initial_states(N=n)
                # samples_at_realization[j] = np.vstack([samples_at_realization[j], new_samples])
                new_value = integrate(gpr, epsilon, new_samples, use_variance, compare=True)

                if isinstance(new_value, list):
                    updated_value = []
                    prev_values = values_at_realization[j][-1].copy()
                    for new, prev in zip(new_value, prev_values):
                        # recursive update in log scale: log( [N * exp(L_N) + n * exp(L_n)] / [N + n])
                        update = np.logaddexp(np.log(N) + prev, np.log(n) + new) - np.log(N+n)
                        updated_value.append(update)
                    values_at_realization[j].append(updated_value)

        values = np.array(values_at_realization)
        # mean
        mean = np.mean(values, axis=0)
        # 95% confidence interval
        std = np.std(values, axis=0, ddof=1)
        ci = stats.t.ppf(0.975, df=realizations - 1) * (std / np.sqrt(realizations))
        # percentiles accounting for 95%
        lp = np.percentile(values, 2.5, axis=0)
        up = np.percentile(values, 97.5, axis=0)

        return (mean, mean-ci, mean+ci, lp, up)

    else:
        integration_points = conj.sample_multiple_initial_states(N=evaluations)
        return integrate(gpr, epsilon, integration_points, use_variance, compare=False)


def contour_color_maps(rgb,levels):
    # Create a red colormap with fading alpha
    n_levels = levels
    rgba = np.ones((n_levels, 4))
    rgba[:, 0] = rgb[0]   # Red
    rgba[:, 1] = rgb[1]   # Green
    rgba[:, 2] = rgb[2]   # Blue
    rgba[:, 3] = np.linspace(0.0, 0.5, n_levels)  # alpha from transparent to solid

    return ListedColormap(rgba)


def gaussian_2d(x, y, cov):
    """
    Compute 2D Gaussian PDF with zero mean and covariance matrix cov.
    x, y: meshgrid arrays
    cov: 2x2 covariance matrix
    """
    p = np.dstack((x, y))  # shape (..., 2)

    cov_inv = np.linalg.inv(cov)
    cov_det = np.linalg.det(cov)

    const = 1.0 / (2 * np.pi * np.sqrt(cov_det))

    # quadratic form: x^T Σ^-1 x
    quad_form = np.einsum('...i,ij,...j->...', p, cov_inv, p)

    # return const * np.exp(-0.5 * quad_form)
    return quad_form


def gaussian_3d(x, y, z, cov):
    """
    Compute 3D Gaussian PDF with zero mean and covariance matrix cov.
    x, y, z: meshgrid arrays
    cov: 3x3 covariance matrix
    """
    p = np.stack((x, y, z), axis=-1)  # shape (..., 2)

    cov_inv = np.linalg.inv(cov)
    # cov_det = np.linalg.det(cov)

    # const = 1.0 / (2 * np.pi * np.sqrt(cov_det))

    # quadratic form: x^T Σ^-1 x
    quad_form = np.einsum('...i,ij,...j->...', p, cov_inv, p)

    # return const * np.exp(-0.5 * quad_form)
    return quad_form
