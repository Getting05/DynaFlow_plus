"""Unitree G1 (29-DoF) constants, motor parameters, keypoint/body specs."""

from __future__ import annotations

import math
import re
import numpy as np

# Exact 29-DoF Unitree SDK / MJCF / LAFAN1 / AMASS / BONES-SEED joint order.
G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

NUM_JOINTS = len(G1_JOINT_NAMES)  # 29
NQ = 7 + NUM_JOINTS               # 36 (pos3 + quat_wxyz4 + q29)
NV = 6 + NUM_JOINTS               # 35 (linvel3 + angvel3 + qd29)

# BeyondMimic / Unitree G1 motor model (10 Hz natural frequency, damping ratio 2.0)
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0

_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS: dict[str, tuple[float, float, float]] = {
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}

DEFAULT_JOINT_POS_PATTERNS: dict[str, float] = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def kp_of(armature: float) -> float:
    return armature * (NATURAL_FREQ ** 2)


def kd_of(armature: float) -> float:
    return 2.0 * DAMPING_RATIO * armature * NATURAL_FREQ


def get_joint_specs() -> dict[str, np.ndarray]:
    effort = np.zeros(NUM_JOINTS, dtype=np.float32)
    vel_lim = np.zeros(NUM_JOINTS, dtype=np.float32)
    armature = np.zeros(NUM_JOINTS, dtype=np.float32)
    kp = np.zeros(NUM_JOINTS, dtype=np.float32)
    kd = np.zeros(NUM_JOINTS, dtype=np.float32)
    action_scale = np.zeros(NUM_JOINTS, dtype=np.float32)
    default_q = np.zeros(NUM_JOINTS, dtype=np.float32)
    for i, name in enumerate(G1_JOINT_NAMES):
        eff, vlim, arm = motor_of(name)
        k_p = kp_of(arm)
        k_d = kd_of(arm)
        effort[i] = eff
        vel_lim[i] = vlim
        armature[i] = arm
        kp[i] = k_p
        kd[i] = k_d
        action_scale[i] = 0.25 * eff / k_p
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS_PATTERNS.items():
            if re.fullmatch(pat, name):
                val = v
        default_q[i] = val
    return {
        "effort_limit": effort,
        "vel_limit": vel_lim,
        "armature": armature,
        "kp": kp,
        "kd": kd,
        "action_scale": action_scale,
        "default_joint_pos": default_q,
    }


# 6 sparse conditioning keypoint sites (Pelvis, Head, Left/Right Hands, Left/Right Feet)
KEYPOINT_SITE_NAMES: tuple[str, ...] = (
    "kp_pelvis",
    "kp_head",
    "kp_left_hand",
    "kp_right_hand",
    "kp_left_foot",
    "kp_right_foot",
)
NUM_KEYPOINTS = len(KEYPOINT_SITE_NAMES)  # 6

KEYPOINT_MASKS: dict[str, tuple[float, ...]] = {
    "unconditional": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "1pt": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "3pt": (1.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "5pt": (1.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    "6pt": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
}

# 14 tracked bodies (BeyondMimic / SuperMimic standard + MPJPE / G-MPJPE)
TRACKED_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
NUM_TRACKED_BODIES = len(TRACKED_BODY_NAMES)

# 12 bodies in heading frame for Coverage-Density evaluation (Sec V-C)
COVERAGE_BODY_NAMES: tuple[str, ...] = (
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link", "head_link",
    "left_elbow_link", "left_wrist_yaw_link",
    "right_elbow_link", "right_wrist_yaw_link",
)

FOOT_SITE_NAMES: tuple[str, ...] = ("kp_left_foot", "kp_right_foot")

# Default standing pose for unconditional generation rollouts
DEFAULT_ROOT_POS = np.array([0.0, 0.0, 0.76], dtype=np.float32)
DEFAULT_ROOT_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
