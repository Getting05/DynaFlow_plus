import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from dynaflow_plus.models.policy import DynaFlowPolicy
from dynaflow_plus.models.value import ValueNet


def test_policy_zero_init_and_shapes():
    policy = DynaFlowPolicy(
        flow_state_dim=73, obs_dim=97, cond_dim=42, act_dim=29,
        d_model=128, n_heads=4, depth=2, action_clip=4.0,
        rngs=nnx.Rngs(default=0),
    )
    policy.initialize_weights()
    B, H = 6, 5
    x_t = jax.random.normal(jax.random.PRNGKey(0), (B, H, 73))
    obs = jax.random.normal(jax.random.PRNGKey(1), (B, 97))
    cond = jax.random.normal(jax.random.PRNGKey(2), (B, 42))
    t = jnp.linspace(0.0, 1.0, B)[:, None]

    out = policy(x_t, obs, cond, t)
    assert out.shape == (B, H, 29)
    # Zero-initialized final layer -> output starts at exact 0 (default_joint_pos)
    np.testing.assert_allclose(np.asarray(out), 0.0, atol=1e-6)


def test_value_net_nonnegative():
    vnet = ValueNet(in_dim=97 + 8 * 38, hidden_dims=(128, 64), rngs=nnx.Rngs(default=1))
    obs = jax.random.normal(jax.random.PRNGKey(0), (10, 97))
    ref_win = jax.random.normal(jax.random.PRNGKey(1), (10, 8 * 38))
    v = vnet(obs, ref_win)
    assert v.shape == (10,)
    assert bool(jnp.all(v >= 0.0))
