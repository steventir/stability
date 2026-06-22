"""Biomechanical force and stability calculations from pose landmarks."""

import numpy as np
from dataclasses import dataclass
from typing import Optional


# MediaPipe pose landmark indices relevant to badminton analysis
LANDMARK = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}

# Approximate segment mass fractions (Winter, 2009)
SEGMENT_MASS_FRACTION = {
    "head": 0.081,
    "trunk": 0.497,
    "upper_arm": 0.028,
    "forearm": 0.016,
    "hand": 0.006,
    "thigh": 0.100,
    "shank": 0.0465,
    "foot": 0.0145,
}


@dataclass
class StabilityMetrics:
    com_x: float           # Centre of mass X (normalised 0-1)
    com_y: float           # Centre of mass Y (normalised 0-1)
    base_width: float      # Lateral distance between feet (normalised)
    stability_score: float # 0 (unstable) to 1 (very stable)
    lean_angle_deg: float  # Trunk lean from vertical
    ground_reaction_n: float  # Estimated GRF in Newtons
    left_foot_load_n: float
    right_foot_load_n: float
    knee_flexion_left_deg: float
    knee_flexion_right_deg: float
    is_airborne: bool


def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return angle at vertex b formed by rays b→a and b→c, in degrees."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def _lm(landmarks, name: str) -> np.ndarray:
    lm = landmarks[LANDMARK[name]]
    return np.array([lm.x, lm.y, lm.z])


def _visibility(landmarks, name: str) -> float:
    return landmarks[LANDMARK[name]].visibility


def compute_centre_of_mass(landmarks) -> np.ndarray:
    """Weighted average of major body segments to estimate CoM (x, y)."""
    pairs = [
        ("left_shoulder", "right_shoulder", SEGMENT_MASS_FRACTION["trunk"] * 0.5),
        ("left_shoulder", "right_shoulder", SEGMENT_MASS_FRACTION["head"] * 0.5),
        ("left_hip", "right_hip", SEGMENT_MASS_FRACTION["trunk"] * 0.5),
        ("left_knee", "right_knee", SEGMENT_MASS_FRACTION["thigh"] * 2),
        ("left_ankle", "right_ankle", SEGMENT_MASS_FRACTION["shank"] * 2),
        ("left_foot_index", "right_foot_index", SEGMENT_MASS_FRACTION["foot"] * 2),
    ]
    total_w = 0.0
    com = np.zeros(2)
    for left, right, w in pairs:
        mid = (_lm(landmarks, left)[:2] + _lm(landmarks, right)[:2]) / 2.0
        com += mid * w
        total_w += w
    return com / total_w


def _base_of_support(landmarks):
    """Return (min_x, max_x, centre_x, width) of foot base."""
    lf = _lm(landmarks, "left_foot_index")[0]
    rf = _lm(landmarks, "right_foot_index")[0]
    lh = _lm(landmarks, "left_heel")[0]
    rh = _lm(landmarks, "right_heel")[0]
    all_x = [lf, rf, lh, rh]
    return min(all_x), max(all_x), (min(all_x) + max(all_x)) / 2, max(all_x) - min(all_x)


def _is_airborne(landmarks, threshold: float = 0.85) -> bool:
    """Heuristic: feet are high in the image (small y in normalised coords = top)."""
    left_y = _lm(landmarks, "left_ankle")[1]
    right_y = _lm(landmarks, "right_ankle")[1]
    # In MediaPipe normalised coords, y increases downward; feet typically > 0.7
    return left_y < threshold and right_y < threshold


def analyse_pose(
    landmarks,
    body_mass_kg: float = 70.0,
    prev_com: Optional[np.ndarray] = None,
    dt: float = 1 / 30,
) -> StabilityMetrics:
    """
    Compute full stability and force metrics from MediaPipe pose landmarks.

    Args:
        landmarks: mediapipe NormalizedLandmarkList
        body_mass_kg: athlete body mass for force scaling
        prev_com: previous frame CoM for velocity estimation
        dt: time between frames in seconds
    """
    g = 9.80665
    weight_n = body_mass_kg * g

    com = compute_centre_of_mass(landmarks)
    bos_min, bos_max, bos_centre, base_width = _base_of_support(landmarks)

    airborne = _is_airborne(landmarks)

    # Stability: how centred is CoM within base of support (0=edge, 1=centre)
    if base_width > 0.01 and not airborne:
        margin = 1.0 - abs(com[0] - bos_centre) / (base_width / 2 + 1e-9)
        stability_score = float(np.clip(margin, 0.0, 1.0))
    else:
        stability_score = 0.0

    # Trunk lean (shoulder mid → hip mid angle from vertical)
    shoulder_mid = (_lm(landmarks, "left_shoulder") + _lm(landmarks, "right_shoulder")) / 2
    hip_mid = (_lm(landmarks, "left_hip") + _lm(landmarks, "right_hip")) / 2
    trunk_vec = shoulder_mid[:2] - hip_mid[:2]
    vertical = np.array([0.0, -1.0])
    cos_lean = np.dot(trunk_vec, vertical) / (np.linalg.norm(trunk_vec) + 1e-9)
    lean_angle = float(np.degrees(np.arccos(np.clip(cos_lean, -1.0, 1.0))))

    # Knee flexion angles
    knee_l = _angle_between(
        _lm(landmarks, "left_hip"),
        _lm(landmarks, "left_knee"),
        _lm(landmarks, "left_ankle"),
    )
    knee_r = _angle_between(
        _lm(landmarks, "right_hip"),
        _lm(landmarks, "right_knee"),
        _lm(landmarks, "right_ankle"),
    )
    # Convert to flexion (180° = straight)
    flexion_l = 180.0 - knee_l
    flexion_r = 180.0 - knee_r

    # Ground reaction force estimate
    if airborne:
        grf_n = 0.0
        load_l = 0.0
        load_r = 0.0
    else:
        # Dynamic component from vertical CoM acceleration (if prev_com available)
        if prev_com is not None:
            com_vel = (com[1] - prev_com[1]) / dt  # y-velocity (downward positive)
            # Approximate vertical acceleration term; scale by image height heuristic
            # Using a pixel-to-meter scaling of ~2m frame height
            acc_estimate = com_vel / dt * 2.0
            grf_n = weight_n + body_mass_kg * acc_estimate
            grf_n = float(np.clip(grf_n, 0, weight_n * 3.0))
        else:
            grf_n = weight_n

        # Distribute load by lateral CoM position relative to feet
        left_ankle_x = _lm(landmarks, "left_ankle")[0]
        right_ankle_x = _lm(landmarks, "right_ankle")[0]
        span = abs(right_ankle_x - left_ankle_x) + 1e-9
        # Distance from right foot → right foot gets less when CoM is left
        right_frac = (com[0] - left_ankle_x) / span
        right_frac = float(np.clip(right_frac, 0.0, 1.0))
        load_r = grf_n * right_frac
        load_l = grf_n * (1.0 - right_frac)

    return StabilityMetrics(
        com_x=float(com[0]),
        com_y=float(com[1]),
        base_width=float(base_width),
        stability_score=stability_score,
        lean_angle_deg=lean_angle,
        ground_reaction_n=grf_n,
        left_foot_load_n=load_l,
        right_foot_load_n=load_r,
        knee_flexion_left_deg=flexion_l,
        knee_flexion_right_deg=flexion_r,
        is_airborne=airborne,
    )
