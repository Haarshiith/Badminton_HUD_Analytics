import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from src.rendering.hud_renderer import render_hud_frame


def _find_active_rally(rallies: List[Dict[str, Any]], frame_idx: int) -> Optional[Dict[str, Any]]:
    for r in rallies:
        if int(r["start_frame"]) <= frame_idx <= int(r["end_frame"]):
            return r
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Render broadcast HUD & 2D court map onto video.")
    parser.add_argument("--video", default="data/raw/dataset_1.mp4", help="Source video path")
    parser.add_argument(
        "--events",
        default="data/telemetry/dataset_1_events.json",
        help="Phase 3 events JSON path",
    )
    parser.add_argument(
        "--out",
        default="data/outputs/final_hud_output.mp4",
        help="Output rendered video path",
    )
    parser.add_argument("--trail-len", type=int, default=18, help="Shuttle trail length in frames")
    args = parser.parse_args()

    video_path = Path(args.video)
    with Path(args.events).open("r", encoding="utf-8") as f:
        events_data = json.load(f)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or events_data.get("fps", 30.0))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    mode = str(events_data.get("mode", "DOUBLES")).upper()
    court_dims = events_data.get("court_dims_m", {})
    court_len = float(court_dims.get("length", 13.4))
    full_dbl_w = float(court_dims.get("full_doubles_width", 6.1))
    singles_w = float(court_dims.get("active_width", 5.18))

    rallies = events_data.get("rallies", [])
    last_game_id = int(rallies[0]["game_id"]) if rallies else 1
    last_game_cum_dist: Dict[str, float] = {}

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        rally = _find_active_rally(rallies, frame_idx)
        if rally is not None:
            start_f = int(rally["start_frame"])
            local_i = max(0, frame_idx - start_f)
            game_id = int(rally.get("game_id", last_game_id))
            last_game_id = game_id

            point_dur_s = round(local_i / fps, 1) if fps > 0 else 0.0
            game_cum_dist = dict(rally.get("game_cumulative_distance_m", {}))
            last_game_cum_dist = dict(game_cum_dist)

            # Accumulate active rally distance up to current local frame
            active_dist: Dict[str, float] = {}
            players_series = rally.get("players_court_m", {})
            for pid, series in players_series.items():
                d_acc = 0.0
                prev_pt = None
                for k in range(0, min(local_i + 1, len(series))):
                    pt = series[k]
                    if pt is not None and len(pt) == 2:
                        if prev_pt is not None:
                            step = float(((pt[0] - prev_pt[0]) ** 2 + (pt[1] - prev_pt[1]) ** 2) ** 0.5)
                            if 0.03 <= step <= 1.5:
                                d_acc += step
                        prev_pt = (float(pt[0]), float(pt[1]))
                active_dist[pid] = round(d_acc, 2)

            player_pos: Dict[str, Optional[List[float]]] = {}
            for pid, series in players_series.items():
                player_pos[pid] = series[local_i] if local_i < len(series) else None

            # Latest shot up to current frame
            shots_up_to_now = [s for s in rally.get("shots", []) if int(s.get("frame", 0)) <= frame_idx]
            if shots_up_to_now:
                latest_shot = shots_up_to_now[-1]
                latest_speed = float(latest_shot.get("speed_kmh", 0.0))
                latest_type = str(latest_shot.get("shot_type", "None"))
                shot_cnt = len(shots_up_to_now)
            else:
                latest_speed = 0.0
                latest_type = "None"
                shot_cnt = 0

            speed_series = rally.get("shuttle_speed_kmh_series", [])
            peak_speed = max(
                [latest_speed] + [float(x) for x in speed_series[: min(local_i + 1, len(speed_series))]],
                default=0.0,
            )

            shuttle_series = rally.get("shuttle_interpolated_court_m") or rally.get("shuttle_court_m", [])
            shuttle_curr: Optional[Tuple[float, float]] = None
            if local_i < len(shuttle_series) and shuttle_series[local_i] is not None:
                shuttle_curr = (float(shuttle_series[local_i][0]), float(shuttle_series[local_i][1]))

            trail: List[Tuple[float, float]] = []
            t_start = max(0, local_i - args.trail_len + 1)
            for k in range(t_start, min(local_i + 1, len(shuttle_series))):
                pt = shuttle_series[k]
                if pt is not None and len(pt) == 2:
                    trail.append((float(pt[0]), float(pt[1])))

            rendered = render_hud_frame(
                frame=frame,
                mode=mode,
                game_id=game_id,
                in_rally=True,
                point_duration_s=point_dur_s,
                latest_shot_speed_kmh=latest_speed,
                peak_rally_speed_kmh=round(float(peak_speed), 1),
                shot_count=shot_cnt,
                latest_shot_type=latest_type,
                active_rally_dist_m=active_dist,
                game_cumulative_dist_m=game_cum_dist,
                player_positions_m=player_pos,
                shuttle_trail_m=trail,
                shuttle_curr_m=shuttle_curr,
                court_length_m=court_len,
                full_doubles_width_m=full_dbl_w,
                singles_width_m=singles_w,
            )
        else:
            # Outside active rally: active rally distance resets to 0.0, game cumulative persists
            rendered = render_hud_frame(
                frame=frame,
                mode=mode,
                game_id=last_game_id,
                in_rally=False,
                point_duration_s=0.0,
                latest_shot_speed_kmh=0.0,
                peak_rally_speed_kmh=0.0,
                shot_count=0,
                latest_shot_type="None",
                active_rally_dist_m={},
                game_cumulative_dist_m=last_game_cum_dist,
                player_positions_m={},
                shuttle_trail_m=[],
                shuttle_curr_m=None,
                court_length_m=court_len,
                full_doubles_width_m=full_dbl_w,
                singles_width_m=singles_w,
            )

        writer.write(rendered)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Rendered HUD video ({frame_idx}/{total_frames} frames) to {out_path}")


if __name__ == "__main__":
    main()