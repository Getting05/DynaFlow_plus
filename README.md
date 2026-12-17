# DynaFlow+ (Unitree G1 29-DoF Reproduction)

Reproduction of **DynaFlow+**: *Unifying Humanoid Motion Tracking and Generation via Dynamics-Embedded Flow Matching* (Kang et al., arXiv:2612.22298v1) in **JAX + Flax NNX + MuJoCo MJX**, incorporating **Return-Based Adaptive Sampling** ported from SuperMimic (`HybridRobotics/supermimic`).

## Environment

```bash
cd /root/code/dynaflow_plus
source .venv/bin/activate
```

## Directory Layout

- `assets/g1/`: Self-contained Unitree G1 29-DoF meshes and MJX-optimized `g1_29dof_mjx.xml` + `scene.xml` (200 Hz Euler+Newton, `iterations=1`, `eulerdamp=disable`, primitive floor contacts, 6 keypoint sites, implicit PD actuators).
- `src/dynaflow_plus/sim/`: G1 constants, FP32 heading-frame coordinate transforms (`coords.py`), differentiable MJX environment (`mjx_env.py`).
- `src/dynaflow_plus/data/`: 30 Hz (LAFAN1/AMASS) & 120 Hz (BONES-SEED) → 50 Hz FK-cached converters, GPU-resident `MotionLibJAX`, and SuperMimic `ReturnSampler`.
- `src/dynaflow_plus/models/`: Action-chunking `DynaFlowPolicy` (DiT1d, $H=5$) and state-only `ValueNet` $V_\psi(\hat{s}_k, S^{\text{ref}}_k)$.
- `src/dynaflow_plus/training/`: Multi-chunk scan rollout ($n=4, N=20$ with detached chunks 2–4 and per-step state/action gradient damping), truncated $\lambda$-return (Eq. 2), closed-loop window continuation, and `DynaFlowPlusTrainer`.
- `src/dynaflow_plus/inference/`: `UnifiedController` supporting 1-step full-body tracking ($t_0=1, m=\mathbf{1}$), sparse keypoint Euler ODE integration (1/3/5/6-pt, $t_0=0$), and unconditional generation ($t_0=0, m=\mathbf{0}$).
- `src/dynaflow_plus/eval/`: Tracking (SR/MPJPE/G-MPJPE), Sparse (SR/MPKPE/G-MPKPE), Unconditional (Survival + Naeem Coverage & Density, nominal & 3 m/s perturbed), and headless EGL MP4 video rendering.

## Data Preparation

```bash
# LAFAN1 (40 clips) & AMASS (763 train / 219 held-out)
.venv/bin/python scripts/prepare_data.py --dataset lafan1
.venv/bin/python scripts/prepare_data.py --dataset amass_train
.venv/bin/python scripts/prepare_data.py --dataset amass_heldout

# BONES-SEED G1 29-DoF (24,372 clips, 55.8 h)
JAX_PLATFORMS=cpu .venv/bin/python scripts/prepare_bones_seed.py \
  --input-dir data/bones_seed_raw --out data/bones_seed_50hz.npz --workers 32
```

## Training

```bash
# Single-clip smoke test
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -u scripts/train.py --config configs/smoke_single_clip.yaml

# AMASS unified policy (763 clips)
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -u scripts/train.py --config configs/amass_g1.yaml

# BONES-SEED full-scale unified policy (24,372 clips, 55.8 h)
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -u scripts/train.py --config configs/bones_seed_g1.yaml

# Ablations (Table I)
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -u scripts/train.py --config configs/amass_no_value.yaml
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -u scripts/train.py --config configs/amass_no_continuation.yaml
```

## Evaluation & Video Rendering

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl \
  .venv/bin/python -u scripts/evaluate.py \
  --ckpt checkpoints/<run_dir>/ckpts/latest.pkl \
  --eval-cache data/lafan1_50hz.npz \
  --tasks tracking sparse unconditional \
  --uncond-rollouts 1000 --euler-steps 3 \
  --render-dir outputs/eval_videos \
  --out-json outputs/eval_results.json
```

## Unit Tests

```bash
.venv/bin/pytest -v tests/
```
