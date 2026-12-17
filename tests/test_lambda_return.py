import jax.numpy as jnp
import numpy as np

from dynaflow_plus.training.lambda_return import compute_truncated_lambda_return


def test_lambda_return_endpoints():
    costs = jnp.array([[1.0, 2.0, 3.0, 4.0]])
    values = jnp.array([[10.0, 20.0, 30.0, 40.0, 50.0]])  # V_0..V_4
    dones = jnp.zeros((1, 4), dtype=bool)
    gamma = 0.9

    # lam = 0 -> 1-step TD: G_k = c_k + gamma * V_{k+1}
    g0 = compute_truncated_lambda_return(costs, values, dones, gamma=gamma, lam=0.0)
    expected_0 = costs + gamma * values[:, 1:]
    np.testing.assert_allclose(np.asarray(g0), np.asarray(expected_0), atol=1e-5)

    # lam = 1 -> Monte Carlo + terminal bootstrap V_N
    g1 = compute_truncated_lambda_return(costs, values, dones, gamma=gamma, lam=1.0)
    expected_g1_0 = 1.0 + 0.9 * (2.0 + 0.9 * (3.0 + 0.9 * (4.0 + 0.9 * 50.0)))
    assert abs(float(g1[0, 0]) - expected_g1_0) < 1e-4

    # w/o value bootstrap -> V_k = 0
    g_noval = compute_truncated_lambda_return(
        costs, values, dones, gamma=gamma, lam=1.0, use_value_bootstrap=False
    )
    expected_noval_0 = 1.0 + 0.9 * (2.0 + 0.9 * (3.0 + 0.9 * 4.0))
    assert abs(float(g_noval[0, 0]) - expected_noval_0) < 1e-4
