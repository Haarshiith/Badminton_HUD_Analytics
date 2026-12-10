import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2

from src.geometry.court_model import CourtDimensions
from src.geometry.homography import compute_homography, invert_homography


def extract_frame(video_path: Path, frame_idx: int) -> Tuple:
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
    return frame, clamped_idx


def collect_clicked_points(frame) -> List[Tuple[float, float]]:
    clicked: List[Tuple[float, float]] = []
    canvas = frame.copy()
    window_name = "Click >=4 Court Intersections (Press 's' to save, 'r' to reset, 'q' to quit)"

    def on_mouse(event, x, y, flags, param):
        nonlocal canvas
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((float(x), float(y)))
            canvas = frame.copy()
            for idx, (px, py) in enumerate(clicked, start=1):
                ix, iy = int(round(px)), int(round(py))
                cv2.circle(canvas, (ix, iy), 6, (0, 255, 255), -1)
                cv2.putText(
                    canvas,
                    str(idx),
                    (ix + 8, iy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Instructions:")
    print("  1. Left-click at least 4 distinct court intersections on the frame.")
    print("  2. Press 'r' to clear points and re-click.")
    print("  3. Press 's' once you have >= 4 points to enter their court (x_m, y_m) coordinates.")
    print("  4. Press 'q' to cancel.")

    while True:
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            clicked.clear()
            canvas = frame.copy()
            print("Cleared points.")
        elif key == ord("s"):
            if len(clicked) < 4:
                print(f"Need at least 4 points; currently have {len(clicked)}.")
            else:
                break
        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled by user.")

    cv2.destroyAllWindows()
    return clicked


def prompt_court_points(num_points: int) -> List[Tuple[float, float]]:
    court_pts: List[Tuple[float, float]] = []
    print("\nEnter real-world court coordinates in meters as 'x y' for each clicked point:")
    print("  Example corners: '0 0', '13.4 0', '13.4 6.1', '0 6.1' (net line is x=6.7)")
    for i in range(num_points):
        while True:
            raw = input(f"  Point {i + 1} (x_m y_m): ").strip()
            parts = raw.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    x_val, y_val = float(parts[0]), float(parts[1])
                    court_pts.append((x_val, y_val))
                    break
                except ValueError:
                    pass
            print("    Invalid input. Enter two numbers, e.g. '0 0' or '6.7 3.05'.")
    return court_pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate court homography and match mode.")
    parser.add_argument("--video", default="data/raw/dataset_1.mp4", help="Path to input video")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to calibrate on")
    parser.add_argument(
        "--mode",
        choices=["SINGLES", "DOUBLES", "singles", "doubles"],
        default="DOUBLES",
        help="Match mode (SINGLES or DOUBLES)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output calibration JSON path (defaults to data/calibrations/<video_stem>_calib.json)",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    mode = args.mode.strip().upper()
    court = CourtDimensions()
    player_count = court.expected_player_count(mode)

    frame, used_frame = extract_frame(video_path, args.frame)
    img_pts = collect_clicked_points(frame)
    court_pts = prompt_court_points(len(img_pts))

    # Map court meters -> image pixels, and invert for image pixels -> court meters
    h_m_to_px = compute_homography(court_pts, img_pts)
    h_px_to_m = invert_homography(h_m_to_px)

    out_path = (
        Path(args.out)
        if args.out
        else Path("data/calibrations") / f"{video_path.stem}_calib.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "video_name": video_path.name,
        "calibration_frame": used_frame,
        "mode": mode,
        "allowed_modes": ["SINGLES", "DOUBLES"],
        "player_count": player_count,
        "court_dims_m": {
            "length": court.length_m,
            "width": court.doubles_width_m,
            "singles_width": court.singles_width_m,
            "short_service_line_from_net": court.short_service_line_from_net_m,
            "back_alley_depth": court.back_alley_depth_m,
        },
        "image_points_px": img_pts,
        "court_points_m": court_pts,
        "homography_px_to_m": h_px_to_m.tolist(),
        "homography_m_to_px": h_m_to_px.tolist(),
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved calibration to {out_path} (mode={mode}, players={player_count}).")


if __name__ == "__main__":
    main()