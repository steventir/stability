"""Tests for biomechanical analysis using mock landmarks."""

import pytest
import numpy as np
from unittest.mock import MagicMock

from stability.biomechanics import analyse_pose, compute_centre_of_mass, LANDMARK


def make_landmark(x, y, z=0.0, visibility=1.0):
    lm = MagicMock()
    lm.x = x
    lm.y = y
    lm.z = z
    lm.visibility = visibility
    return lm


def standing_landmarks():
    """Synthetic upright standing pose."""
    lms = [make_landmark(0.5, 0.5) for _ in range(33)]

    def set_lm(name, x, y):
        lms[LANDMARK[name]] = make_landmark(x, y)

    # Symmetric standing
    set_lm("nose", 0.5, 0.1)
    set_lm("left_shoulder", 0.45, 0.3)
    set_lm("right_shoulder", 0.55, 0.3)
    set_lm("left_hip", 0.45, 0.55)
    set_lm("right_hip", 0.55, 0.55)
    set_lm("left_knee", 0.44, 0.72)
    set_lm("right_knee", 0.56, 0.72)
    set_lm("left_ankle", 0.43, 0.88)
    set_lm("right_ankle", 0.57, 0.88)
    set_lm("left_heel", 0.42, 0.90)
    set_lm("right_heel", 0.58, 0.90)
    set_lm("left_foot_index", 0.42, 0.92)
    set_lm("right_foot_index", 0.58, 0.92)
    set_lm("left_elbow", 0.38, 0.48)
    set_lm("right_elbow", 0.62, 0.48)
    set_lm("left_wrist", 0.36, 0.62)
    set_lm("right_wrist", 0.64, 0.62)
    return lms


def test_stable_standing():
    lms = standing_landmarks()
    m = analyse_pose(lms, body_mass_kg=70.0)
    assert m.stability_score > 0.7, "Upright symmetric stance should be stable"
    assert not m.is_airborne
    assert m.ground_reaction_n == pytest.approx(70.0 * 9.80665, rel=0.05)


def test_load_symmetric():
    lms = standing_landmarks()
    m = analyse_pose(lms, body_mass_kg=70.0)
    total = m.left_foot_load_n + m.right_foot_load_n
    assert total == pytest.approx(m.ground_reaction_n, rel=0.01)
    # Symmetric pose → loads roughly equal
    assert abs(m.left_foot_load_n - m.right_foot_load_n) < m.ground_reaction_n * 0.1


def test_airborne_zero_grf():
    lms = standing_landmarks()
    # Move ankles to top of frame to trigger airborne detection
    for name in ("left_ankle", "right_ankle"):
        lms[LANDMARK[name]] = make_landmark(0.5, 0.2)
    m = analyse_pose(lms, body_mass_kg=70.0)
    assert m.is_airborne
    assert m.ground_reaction_n == 0.0


def test_knee_flexion_straight():
    lms = standing_landmarks()
    m = analyse_pose(lms, body_mass_kg=70.0)
    # Nearly straight legs in upright stance
    assert m.knee_flexion_left_deg < 30
    assert m.knee_flexion_right_deg < 30
