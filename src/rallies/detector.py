from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.geometry.court_model import CourtDimensions
from src.geometry.homography import project_points
from src.rallies.schema import RallyWindow, reindex_rallies


def build_court_roi_mask(
    frame_shape: Tuple[int, int],
    calib: Optional[Dict[str, Any]],
    margin_m: float = 1.5,
) -> np.ndarray:
    h, w = frame_shape[:2]
    if not calib or not calib.get("homography_m_to_px"):
        return np.full((h, w), 255, dtype=np.uint8)

    court = CourtDimensions()
    x_min, x_max = -margin_m, court.length_m + margin_m
    y_min, y_max = -margin_m, court.doubles_width_m + margin_m
    court_box = [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]
    img_pts = project_points(court_box, calib["homography_m_to_px"])
    poly = np.array(
        [[int(round(px)), int(round(py))] for px, py in img_pts],
        dtype=np.int32,
    ).reshape((-1, 1, 2))

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask


def detect_candidate_rallies(
    video_path: Path,
    calib: Optional[Dict[str, Any]] = None,
    frame_step: int = 2,
    min_rally_duration_s: float = 1.5,
    max_gap_duration_s: float = 1.2,
    activity_percentile: float = 55.0,
) -> Tuple[List[RallyWindow], Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    roi_mask = build_court_roi_mask((height, width), calib, margin_m=1.5)
    step = max(1, int(frame_step))

    prev_gray: Optional[np.ndarray] = None
    sampled_frames: List[int] = []
    motion_scores: List[float] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
                masked = cv2.bitwise_and(thresh, roi_mask)
                active_pixels = float(np.count_nonzero(masked))
                roi_area = max(1.0, float(np.count_nonzero(roi_mask)))
                score = (active_pixels / roi_area) * 100.0
                sampled_frames.append(frame_idx)
                motion_scores.append(score)
            prev_gray = gray
        frame_idx += 1

    cap.release()

    meta = {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "frame_step": step,
    }

    if not motion_scores:
        return [], meta

    scores_arr = np.asarray(motion_scores, dtype=np.float32)
    threshold = float(np.percentile(scores_arr, activity_percentile))
    active_flags = scores_arr >= threshold

    # Group active samples into raw intervals
    raw_intervals: List[Tuple[int, int]] = []
    start_f: Optional[int] = None
    last_active_f: Optional[int] = None

    for f_idx, is_act in zip(sampled_frames, active_flags):
        if is_act:
            if start_f is None:
                start_f = f_idx
            last_active_f = f_idx
        elif start_f is not None and last_active_f is not None:
            gap_s = (f_idx - last_active_f) / fps
            if gap_s > max_gap_duration_s:
                raw_intervals.append((start_f, last_active_f))
                start_f = None
                last_active_f = None

    if start_f is not None and last_active_f is not None:
        raw_intervals.append((start_f, last_active_f))

    windows: List[RallyWindow] = []
    for idx, (s_f, e_f) in enumerate(raw_intervals, start=1):
        dur_s = (e_f - s_f) / fps
        if dur_s >= min_rally_duration_s:
            windows.append(
                RallyWindow(
                    rally_id=idx,
                    game_id=1,
                    start_frame=s_f,
                    end_frame=e_f,
                    start_s=round(s_f / fps, 3),
                    end_s=round(e_f / fps, 3),
                    duration_s=round(dur_s, 3),
                    game_reset=(idx == 1),
                    notes="auto-detected",
                )
            )

    return reindex_rallies(windows, fps), meta