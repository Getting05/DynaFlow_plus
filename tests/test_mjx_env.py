import jax
import jax.numpy as jnp
import numpy as np

from dynaflow_plus.config import SimConfig
from dynaflow_plus.sim.g1_constants import DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, NUM_JOINTS, get_joint_specs
from dynaflow_plus.sim.mjx_env import G1MJXEnv
from dynaflow_plus.training.lambda_return import make_damp_and_clip_fn


def test_mjx_env_rollout_and_damped_grad():
    env = G1MJXEnv(SimConfig())
    specs = get_joint_specs()
    q0 = jnp.asarray(np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]))
    dq0 = jnp.zeros(env.mj_model.nv, dtype=jnp.float32)

    hook = make_damp_and_clip_fn(decay=0.88, max_norm=40.0)

    def loss_fn(acts):
        d = env.make_data(q0, dq0)
        tot = 0.0
        for i in range(5):
            d = d.replace(qpos=hook(d.qpos), qvel=hook(d.qvel))
            d, tr = env.control_step(d, acts[i])
            tot = tot + jnp.mean((tr.qpos[7:] - env.default_q) ** 2) + (tr.qpos[2] - 0.76) ** 2
        return tot / 5.0

    acts = jnp.zeros((5, NUM_JOINTS), dtype=jnp.float32)
    loss, grad = jax.jit(jax.value_and_grad(loss_fn))(acts)
    assert np.isfinite(float(loss))
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.linalg.norm(grad)) > 1e-6
