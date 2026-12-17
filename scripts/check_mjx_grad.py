"""Phase 0 Pre-Flight Gate: Verify MJX 29-DoF G1 20-step (80-substep) differentiability on RTX 5090."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)


def main() -> None:
    print("JAX version:", jax.__version__)
    print("Devices:", jax.devices())

    scene_path = ROOT / "assets" / "g1" / "scene.xml"
    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)

    specs = get_joint_specs()
    q0 = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]])
    dq0 = np.zeros(mj_model.nv, dtype=np.float32)
    mj_data.qpos[:] = q0
    mj_data.qvel[:] = dq0
    mujoco.mj_forward(mj_model, mj_data)

    # Check foot clearance at default pose
    lf_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "kp_left_foot")
    rf_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "kp_right_foot")
    print(f"Model nq={mj_model.nq}, nv={mj_model.nv}, nu={mj_model.nu}, nbody={mj_model.nbody}")
    print(f"Default foot site z: L={mj_data.site_xpos[lf_id, 2]:.4f} m, R={mj_data.site_xpos[rf_id, 2]:.4f} m")

    mjx_model = mjx.put_model(mj_model)
    default_q = jnp.asarray(specs["default_joint_pos"])
    act_scale = jnp.asarray(specs["action_scale"])
    q0_j = jnp.asarray(q0)
    dq0_j = jnp.asarray(dq0)

    n_substeps = 4
    H = 5
    n_chunks = 4
    N = H * n_chunks  # 20 control steps = 80 physics substeps

    def control_step(data: mjx.Data, action_norm: jnp.ndarray) -> mjx.Data:
        ctrl = default_q + act_scale * action_norm
        data = data.replace(ctrl=ctrl)
        return jax.lax.fori_loop(0, n_substeps, lambda _, d: mjx.step(mjx_model, d), data)

    def single_rollout_loss(action_chunks: jnp.ndarray, init_q: jnp.ndarray, init_dq: jnp.ndarray) -> jnp.ndarray:
        # action_chunks: (n_chunks, H, 29); detach chunks 1..3 exactly like DynaFlow+ Sec IV-C
        init_data = mjx.make_data(mjx_model).replace(qpos=init_q, qvel=init_dq)
        init_data = mjx.forward(mjx_model, init_data)

        def chunk_step(data, chunk_idx_and_acts):
            c_idx, chunk_acts = chunk_idx_and_acts
            chunk_acts = jnp.where(c_idx > 0, jax.lax.stop_gradient(chunk_acts), chunk_acts)

            def step_fn(d, a):
                d_next = control_step(d, a)
                # Track standing height + joint pos + torque reg
                err = (
                    10.0 * (d_next.qpos[2] - 0.76) ** 2
                    + jnp.mean((d_next.qpos[7:] - default_q) ** 2)
                    + 1e-4 * jnp.mean(d_next.actuator_force ** 2)
                )
                return d_next, err

            d_end, errs = jax.lax.scan(step_fn, data, chunk_acts)
            return d_end, errs

        _, all_errs = jax.lax.scan(
            chunk_step,
            init_data,
            (jnp.arange(n_chunks), action_chunks),
        )
        return jnp.mean(all_errs)

    for B in [64, 256, 512]:
        @jax.jit
        def batch_val_and_grad(actions_b, q_b, dq_b):
            def mean_loss(acts):
                losses = jax.vmap(single_rollout_loss)(acts, q_b, dq_b)
                return jnp.mean(losses)
            return jax.value_and_grad(mean_loss)(actions_b)

        rng = jax.random.PRNGKey(0)
        actions_b = 0.05 * jax.random.normal(rng, (B, n_chunks, H, NUM_JOINTS))
        q_b = jnp.broadcast_to(q0_j[None, :], (B, mj_model.nq))
        dq_b = jnp.broadcast_to(dq0_j[None, :], (B, mj_model.nv))

        t0 = time.time()
        loss, grad = batch_val_and_grad(actions_b, q_b, dq_b)
        jax.block_until_ready((loss, grad))
        t_compile = time.time() - t0

        t1 = time.time()
        n_iters = 5
        for _ in range(n_iters):
            loss, grad = batch_val_and_grad(actions_b, q_b, dq_b)
        jax.block_until_ready((loss, grad))
        t_run = (time.time() - t1) / n_iters

        grad_c0 = grad[:, 0]
        grad_c1 = grad[:, 1:]
        finite = bool(jnp.all(jnp.isfinite(grad)))
        print(
            f"[B={B:4d}] compile={t_compile:.2f}s | step={t_run*1000:.1f}ms | "
            f"loss={float(loss):.5f} | finite={finite} | "
            f"|g_c0|={float(jnp.linalg.norm(grad_c0)):.4f} | max|g_c0|={float(jnp.max(jnp.abs(grad_c0))):.4f} | "
            f"max|g_c1..3|={float(jnp.max(jnp.abs(grad_c1))):.6f}"
        )
        assert finite, f"Non-finite gradient at B={B}!"
        assert float(jnp.max(jnp.abs(grad_c1))) == 0.0, "Detached chunks should have zero action gradient!"

    print("PHASE 0 PRE-FLIGHT GATE PASSED!")


if __name__ == "__main__":
    main()
