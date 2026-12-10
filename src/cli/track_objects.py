import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import torch
from ultralytics import YOLO

from src.rallies.schema import load_rally_plan
from src.tracking.player_tracker import (
    assign_stable_player_ids,
    compute_rally_distances,
    project_boxes_to_court_m,
)


def extract_shuttle_candidates_in_rally(
    frames_bgr: List[Any],
    h_px_to_m: List[List[float]],
    court_length_m: float = 13.4,
    court_width_m: float = 6.1,
) -> List[Optional[List[float]]]:
    """Lightweight motion-blob candidate finder for shuttlecock across rally frames."""
    if len(frames_bgr) < 2:
        return [None for _ in frames_bgr]

    trajectory: List[Optional[List[float]]] = [None]
    prev_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)

    for idx in range(1, len(frames_bgr)):
        gray = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        diff = cv2.absdiff(gray, prev_gray)
        _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_pt: Optional[List[float]] = None
        best_area = 999999.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 2.0 <= area <= 140.0 and area < best_area:
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w * 0.5, y + h * 0.5
                from src.geometry.homography import project_points

                proj = project_points([(cx, cy)], h_px_to_m)[0]
                if -1.0 <= proj[0] <= court_length_m + 1.0 and -1.0 <= proj[1] <= court_width_m + 1.0:
                    best_area = area
                    best_pt = [round(proj[0], 3), round(proj[1], 3)]

        trajectory.append(best_pt)
        prev_gray = gray

    return trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Track players & shuttle across planned rallies.")
    parser.add_argument("--video", default="data/raw/dataset_1.mp4", help="Source video path")
    parser.add_argument(
        "--calib",
        default="data/calibrations/dataset_1_calib.json",
        help="Calibration JSON path",
    )
    parser.add_argument(
        "--plan",
        default="data/rally_plans/dataset_1_rallies.json",
        help="Rally plan JSON path",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Ultralytics person detection model weights",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output telemetry JSON path (defaults to data/telemetry/<stem>_telemetry.json)",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    with Path(args.calib).open("r", encoding="utf-8") as f:
        calib = json.load(f)
    plan = load_rally_plan(Path(args.plan))

    mode = str(calib.get("mode", plan.get("mode", "DOUBLES"))).upper()
    expected_players = 2 if mode == "SINGLES" else 4
    player_ids = [f"P{i}" for i in range(1, expected_players + 1)]

    h_px_to_m = calib["homography_px_to_m"]
    court_dims = calib.get("court_dims_m", {})
    court_len = float(court_dims.get("length", 13.4))
    court_wid = float(court_dims.get("singles_width", 5.18) if mode == "SINGLES" else court_dims.get("width", 6.1))

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or plan.get("fps", 30.0))

    rallies_out: List[Dict[str, Any]] = []
    game_cumulative_m: Dict[str, float] = {pid: 0.0 for pid in player_ids}
    active_game_id: Optional[int] = None

    for rally in plan.get("rallies", []):
        r_id = int(rally["rally_id"])
        g_id = int(rally["game_id"])
        is_reset = bool(rally.get("game_reset", False))
        start_f = int(rally["start_frame"])
        end_f = int(rally["end_frame"])

        # Reset cumulative distance per game/set when requested or when game_id changes
        if is_reset or (active_game_id is not None and g_id != active_game_id):
            game_cumulative_m = {pid: 0.0 for pid in player_ids}
        active_game_id = g_id

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        rally_frames_bgr = []
        frame_positions_m: List[Dict[str, Optional[Tuple[float, float]]]] = []
        prev_pos: Dict[str, Tuple[float, float]] = {}

        for _ in range(start_f, end_f + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rally_frames_bgr.append(frame)

            results = model.predict(frame, classes=[0], conf=0.35, verbose=False, device=device)
            boxes: List[Tuple[float, float, float, float]] = []
            if results and results[0].boxes is not None and len(results[0].boxes.xyxy) > 0:
                for row in results[0].boxes.xyxy.cpu().numpy():
                    boxes.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))

            court_pts = project_boxes_to_court_m(
                boxes,
                h_px_to_m,
                court_length_m=court_len,
                court_width_m=float(court_dims.get("width", 6.1)),
            )
            assigned = assign_stable_player_ids(court_pts, prev_pos, expected_players)
            frame_positions_m.append(assigned)
            prev_pos = {pid: pt for pid, pt in assigned.items() if pt is not None}

        dist_summary = compute_rally_distances(frame_positions_m, expected_players)
        active_rally_m = dist_summary["active_rally_distance_m"]

        for pid in player_ids:
            game_cumulative_m[pid] = round(game_cumulative_m[pid] + float(active_rally_m[pid]), 2)

        shuttle_traj = extract_shuttle_candidates_in_rally(
            rally_frames_bgr,
            h_px_to_m,
            court_length_m=court_len,
            court_width_m=float(court_dims.get("width", 6.1)),
        )

        rallies_out.append(
            {
                "rally_id": r_id,
                "game_id": g_id,
                "game_reset": is_reset,
                "start_frame": start_f,
                "end_frame": end_f,
                "duration_s": round(max(0.0, (end_f - start_f) / fps), 3),
                "active_rally_distance_m": active_rally_m,
                "game_cumulative_distance_m": dict(game_cumulative_m),
                "players_court_m": dist_summary["positions_court_m"],
                "shuttle_court_m": shuttle_traj,
            }
        )

    cap.release()

    out_path = (
        Path(args.out)
        if args.out
        else Path("data/telemetry") / f"{video_path.stem}_telemetry.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "video_name": video_path.name,
        "mode": mode,
        "player_count": expected_players,
        "fps": fps,
        "court_dims_m": {
            "length": court_len,
            "active_width": court_wid,
            "full_doubles_width": float(court_dims.get("width", 6.1)),
        },
        "rallies": rallies_out,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved Phase 2 telemetry for {len(rallies_out)} rallies to {out_path}")


if __name__ == "__main__":
    main()