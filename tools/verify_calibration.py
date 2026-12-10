import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2

from src.geometry.court_model import CourtDimensions
from src.geometry.homography import project_points


def build_court_segments(court: CourtDimensions, mode: str) -> List[Tuple[Tuple[float, float], Tuple[float, float], str]]:
    length = court.length_m
    dbl_w = court.doubles_width_m
    s_min = court.singles_y_min_m
    s_max = court.singles_y_max_m
    net_x = court.net_x_m
    short_svc_offset = court.short_service_line_from_net_m
    back_alley = court.back_alley_depth_m

    x_left_short = net_x - short_svc_offset
    x_right_short = net_x + short_svc_offset
    x_left_long_dbl = back_alley
    x_right_long_dbl = length - back_alley

    segments: List[Tuple[Tuple[float, float], Tuple[float, float], str]] = [
        # Outer doubles boundary
        ((0.0, 0.0), (length, 0.0), "boundary"),
        ((length, 0.0), (length, dbl_w), "boundary"),
        ((length, dbl_w), (0.0, dbl_w), "boundary"),
        ((0.0, dbl_w), (0.0, 0.0), "boundary"),
        # Singles sidelines
        ((0.0, s_min), (length, s_min), "singles"),
        ((0.0, s_max), (length, s_max), "singles"),
        # Short service lines
        ((x_left_short, 0.0), (x_left_short, dbl_w), "service"),
        ((x_right_short, 0.0), (x_right_short, dbl_w), "service"),
        # Doubles long service lines (back alleys)
        ((x_left_long_dbl, 0.0), (x_left_long_dbl, dbl_w), "service"),
        ((x_right_long_dbl, 0.0), (x_right_long_dbl, dbl_w), "service"),
        # Center service lines (from baseline to short service line on each side)
        ((0.0, dbl_w / 2.0), (x_left_short, dbl_w / 2.0), "service"),
        ((x_right_short, dbl_w / 2.0), (length, dbl_w / 2.0), "service"),
        # Net line
        ((net_x, 0.0), (net_x, dbl_w), "net"),
    ]

    if mode.strip().upper() == "SINGLES":
        # Highlight active singles side limits
        segments.append(((0.0, s_min), (length, s_min), "active_mode"))
        segments.append(((0.0, s_max), (length, s_max), "active_mode"))

    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify court homography on a video frame.")
    parser.add_argument(
        "--calib",
        default="data/calibrations/dataset_1_calib.json",
        help="Path to calibration JSON",
    )
    parser.add_argument("--video", default=None, help="Optional override video path")
    parser.add_argument("--frame", type=int, default=None, help="Optional frame index override")
    parser.add_argument(
        "--out",
        default="data/outputs/phase1_calib_check.png",
        help="Output preview image path",
    )
    args = parser.parse_args()

    calib_path = Path(args.calib)
    with calib_path.open("r", encoding="utf-8") as f:
        calib = json.load(f)

    video_path = Path(args.video) if args.video else Path("data/raw") / calib["video_name"]
    frame_idx = args.frame if args.frame is not None else int(calib.get("calibration_frame", 0))
    mode = calib.get("mode", "DOUBLES")
    h_m_to_px = calib["homography_m_to_px"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clamped_idx = max(0, min(frame_idx, max(0, total_frames - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, clamped_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {clamped_idx} from {video_path}")

    court = CourtDimensions()
    segments = build_court_segments(court, mode)

    color_map = {
        "boundary": (0, 255, 0),
        "singles": (255, 200, 0),
        "service": (255, 140, 0),
        "net": (0, 100, 255),
        "active_mode": (0, 255, 255),
    }

    for p_start, p_end, kind in segments:
        proj = project_points([p_start, p_end], h_m_to_px)
        pt1 = (int(round(proj[0][0])), int(round(proj[0][1])))
        pt2 = (int(round(proj[1][0])), int(round(proj[1][1])))
        thickness = 3 if kind in ("boundary", "net", "active_mode") else 2
        cv2.line(frame, pt1, pt2, color_map.get(kind, (255, 255, 255)), thickness)

    cv2.putText(
        frame,
        f"Mode: {mode} | Players: {calib.get('player_count')} | Frame: {clamped_idx}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    print(f"Saved calibration check image to {out_path}")


if __name__ == "__main__":
    main()