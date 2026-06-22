"""OpenCV drawing utilities for stability HUD overlay."""

import cv2
import numpy as np
from typing import Tuple

from .biomechanics import StabilityMetrics
from .units import ForceUnit, format_force


# Colour palette (BGR)
GREEN = (50, 220, 50)
YELLOW = (0, 200, 220)
RED = (50, 50, 220)
CYAN = (220, 200, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (20, 20, 20)
ORANGE = (0, 140, 255)


def _stability_color(score: float) -> Tuple[int, int, int]:
    if score >= 0.7:
        return GREEN
    elif score >= 0.4:
        return YELLOW
    return RED


def _bar(img, x, y, w, h, fraction, color, bg=(60, 60, 60)):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    fill = int(w * np.clip(fraction, 0, 1))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)


def _text(img, text, x, y, scale=0.55, color=WHITE, thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 2)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_hud(
    frame: np.ndarray,
    metrics: StabilityMetrics,
    force_unit: ForceUnit = ForceUnit.NEWTONS,
    body_mass_kg: float = 70.0,
) -> np.ndarray:
    """Draw stability + force HUD onto frame (in-place) and return it."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 300
    px, py = 10, 10

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), CYAN, 1)

    # Title
    _text(frame, "BADMINTON STABILITY TRACKER", px + 8, py + 20, 0.42, CYAN, 1)

    y = py + 42
    lx = px + 8
    bx = px + 145
    bw = 120
    bh = 12

    # Stability score
    score_col = _stability_color(metrics.stability_score)
    _text(frame, "Stability", lx, y, 0.5, WHITE)
    _bar(frame, bx, y - 10, bw, bh, metrics.stability_score, score_col)
    _text(frame, f"{metrics.stability_score * 100:.0f}%", bx + bw + 4, y, 0.45, score_col)
    y += 28

    # Ground reaction force
    grf_str = format_force(metrics.ground_reaction_n, force_unit)
    _text(frame, "GRF (total)", lx, y, 0.5, WHITE)
    _text(frame, grf_str, bx, y, 0.5, YELLOW)
    y += 24

    # Per-foot loads
    _text(frame, "Left foot", lx, y, 0.5, WHITE)
    _text(frame, format_force(metrics.left_foot_load_n, force_unit), bx, y, 0.5, GREEN)
    y += 22
    _text(frame, "Right foot", lx, y, 0.5, WHITE)
    _text(frame, format_force(metrics.right_foot_load_n, force_unit), bx, y, 0.5, GREEN)
    y += 28

    # Knee flexion
    _text(frame, "Knee flex L/R", lx, y, 0.5, WHITE)
    _text(
        frame,
        f"{metrics.knee_flexion_left_deg:.0f}° / {metrics.knee_flexion_right_deg:.0f}°",
        bx,
        y,
        0.5,
        ORANGE,
    )
    y += 24

    # Trunk lean
    _text(frame, "Trunk lean", lx, y, 0.5, WHITE)
    lean_col = GREEN if metrics.lean_angle_deg < 15 else (YELLOW if metrics.lean_angle_deg < 30 else RED)
    _text(frame, f"{metrics.lean_angle_deg:.1f}°", bx, y, 0.5, lean_col)
    y += 24

    # Airborne indicator
    if metrics.is_airborne:
        _text(frame, " AIRBORNE ", lx, y, 0.55, DARK)
        cv2.rectangle(frame, (lx - 2, y - 14), (lx + 90, y + 4), YELLOW, -1)
        _text(frame, " AIRBORNE ", lx, y, 0.55, DARK)
    y += 22

    # Force unit label
    _text(frame, f"Unit: {force_unit.value}", lx, y, 0.42, CYAN)

    # CoM dot on frame
    com_px = int(metrics.com_x * w)
    com_py = int(metrics.com_y * h)
    cv2.circle(frame, (com_px, com_py), 8, score_col, -1)
    cv2.circle(frame, (com_px, com_py), 8, WHITE, 1)
    _text(frame, "CoM", com_px + 10, com_py + 5, 0.4, score_col)

    return frame


def draw_base_of_support(
    frame: np.ndarray,
    landmarks,
    metrics: StabilityMetrics,
) -> np.ndarray:
    """Draw foot base-of-support rectangle on the frame."""
    from .biomechanics import LANDMARK
    h, w = frame.shape[:2]

    def pt(name):
        lm = landmarks[LANDMARK[name]]
        return int(lm.x * w), int(lm.y * h)

    lf = pt("left_foot_index")
    rf = pt("right_foot_index")
    lh = pt("left_heel")
    rh = pt("right_heel")

    col = _stability_color(metrics.stability_score)
    cv2.line(frame, lh, lf, col, 2)
    cv2.line(frame, rh, rf, col, 2)
    cv2.line(frame, lh, rh, col, 2)
    cv2.line(frame, lf, rf, col, 2)

    return frame
