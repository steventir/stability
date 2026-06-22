#!/usr/bin/env python3
"""
Badminton Stability Tracker
Usage:
    python tracker.py                          # webcam
    python tracker.py --source video.mp4      # video file
    python tracker.py --unit kgf              # force in kg-force
    python tracker.py --unit lbf              # force in pounds-force
    python tracker.py --unit N                # force in Newtons (default)
    python tracker.py --mass 75               # athlete body mass in kg
    python tracker.py --output out.mp4        # save annotated video

Keys:
    u   cycle force unit (N → kgf → lbf → N)
    q   quit
"""

import argparse
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

from stability import ForceUnit, analyse_pose, draw_hud, draw_base_of_support
from stability.biomechanics import StabilityMetrics


_UNIT_CYCLE = [ForceUnit.NEWTONS, ForceUnit.KG_FORCE, ForceUnit.LBS_FORCE]


def parse_args():
    p = argparse.ArgumentParser(description="Badminton stability tracker")
    p.add_argument("--source", default=0, help="Camera index or video file path")
    p.add_argument("--unit", default="N", choices=["N", "kgf", "lbf"], help="Force unit")
    p.add_argument("--mass", type=float, default=70.0, help="Athlete body mass in kg")
    p.add_argument("--output", default=None, help="Output video file path")
    p.add_argument("--min-detection", type=float, default=0.5)
    p.add_argument("--min-tracking", type=float, default=0.5)
    return p.parse_args()


def _unit_from_str(s: str) -> ForceUnit:
    return {"N": ForceUnit.NEWTONS, "kgf": ForceUnit.KG_FORCE, "lbf": ForceUnit.LBS_FORCE}[s]


def _draw_fps(frame, fps: float):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (frame.shape[1] - 100, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 220, 220),
        1,
        cv2.LINE_AA,
    )


def _null_metrics() -> StabilityMetrics:
    return StabilityMetrics(
        com_x=0.5, com_y=0.5, base_width=0.0,
        stability_score=0.0, lean_angle_deg=0.0,
        ground_reaction_n=0.0, left_foot_load_n=0.0, right_foot_load_n=0.0,
        knee_flexion_left_deg=0.0, knee_flexion_right_deg=0.0,
        is_airborne=False,
    )


def run(args):
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles

    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source!r}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (w, h))

    force_unit = _unit_from_str(args.unit)
    unit_idx = _UNIT_CYCLE.index(force_unit)

    prev_com = None
    prev_time = time.perf_counter()
    fps_buf = deque(maxlen=30)

    with mp_pose.Pose(
        min_detection_confidence=args.min_detection,
        min_tracking_confidence=args.min_tracking,
        model_complexity=1,
    ) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-4)
            prev_time = now
            fps_buf.append(1.0 / dt)
            fps = float(np.mean(fps_buf))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                metrics = analyse_pose(lms, body_mass_kg=args.mass, prev_com=prev_com, dt=dt)
                prev_com = np.array([metrics.com_x, metrics.com_y])

                mp_draw.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_style.get_default_pose_landmarks_style(),
                )
                draw_base_of_support(frame, lms, metrics)
                draw_hud(frame, metrics, force_unit=force_unit, body_mass_kg=args.mass)
            else:
                prev_com = None
                draw_hud(frame, _null_metrics(), force_unit=force_unit, body_mass_kg=args.mass)

            _draw_fps(frame, fps)

            if writer:
                writer.write(frame)

            cv2.imshow("Badminton Stability Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("u"):
                unit_idx = (unit_idx + 1) % len(_UNIT_CYCLE)
                force_unit = _UNIT_CYCLE[unit_idx]

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run(parse_args())
