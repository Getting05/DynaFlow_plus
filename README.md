# DynaFlow+ with SuperMimic Differentiable World Model (Unitree G1 29-DoF)

DynaFlow+ (*Unifying Humanoid Motion Tracking and Generation via Dynamics-Embedded Flow Matching*, Kang et al.) migrated from JAX/MJX to **PyTorch + `mujoco_warp` + SuperMimic-style Differentiable World Model** (`HybridRobotics/supermimic`).

## Architecture Overview

- **Real Physics Simulator (`src/dynaflow_plus/sim/real_env.py`)**: Vectorized `mujoco_warp` GPU simulator (with CPU MuJoCo fallback) executing `assets/g1/scene.xml` at 200 Hz (`n_substeps=4`, 50 Hz control) for on-policy experience collection and ground-truth evaluation.
- **SuperMimic World Model (`src/dynaflow_plus/world_model/`)**:
  - `GenCoordRepresentation`: 68-dim generalized-coordinate state `[z, g_b, v_b, w_b, q_j, qd_j]` with semi-implicit analytical integration (`substep_coeff = 0.625`).
  - `Dynamics` + `G1WorldModel`: `(2048, 2048, 2048)` LN+GELU MLP predicting acceleration-level deltas `[dv_b, dw_b, dv_j]` with running FP32 `EmpiricalNormalization`, pure-PyTorch differentiable `TorchG1FK`, and analytic PD motor torques.
  - `WorldModelLearner`: Supervised autoregressive multi-step MSE weighted by Bryson's Rule (`Muon` + `Adam`).
- **Policy & Value (`src/dynaflow_plus/models/`, `src/dynaflow_plus/training/`)**:
  - Action-chunking DiT1d `DynaFlowPolicy` ($H=5$) trained via $n=4$ ($N=20$) differentiable imagination rollouts through the frozen `G1WorldModel`, truncated $\lambda$-return, and `ValueNet`.
  - `RealSimCollector` + `ReturnSampler` + GPU circular `ReplayBuffer`.
- **Unified Inference (`src/dynaflow_plus/inference/controller.py`)**:
  - 1-step full-body tracking ($t_0=1, m=\mathbf{1}$), sparse keypoint Euler ODE (1/3/5/6-pt, $t_0=0$), and unconditional generation ($t_0=0, m=\mathbf{0}$) using `G1WorldModel` for multi-step Euler integration.

## Training

```bash
# Single-clip smoke test
CUDA_VISIBLE_DEVICES=0 python -u scripts/train.py --config configs/smoke_single_clip.yaml

# AMASS unified policy
CUDA_VISIBLE_DEVICES=0 python -u scripts/train.py --config configs/amass_g1.yaml

# BONES-SEED full-scale unified policy
CUDA_VISIBLE_DEVICES=0 python -u scripts/train.py --config configs/bones_seed_g1.yaml
```

## Evaluation & Video Rendering

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python -u scripts/evaluate.py \
  --ckpt checkpoints/<run_dir>/ckpts/latest.pt \
  --eval-cache data/lafan1_50hz.npz \
  --tasks tracking sparse unconditional \
  --uncond-rollouts 1000 --euler-steps 3 \
  --render-dir outputs/eval_videos \
  --out-json outputs/eval_results.json
```

## Unit Tests & Gradient Sanity

```bash
pytest -v tests/
python scripts/check_wm_grad.py
```
