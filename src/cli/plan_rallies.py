import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.rallies.detector import detect_candidate_rallies
from src.rallies.schema import reindex_rallies, save_rally_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate initial rally & game/set plan.")
    parser.add_argument("--video", default="data/raw/dataset_1.mp4", help="Path to source video")
    parser.add_argument(
        "--calib",
        default="data/calibrations/dataset_1_calib.json",
        help="Optional calibration JSON path",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output rally plan JSON path (defaults to data/rally_plans/<stem>_rallies.json)",
    )
    parser.add_argument("--frame-step", type=int, default=2, help="Frame sampling stride")
    parser.add_argument("--min-duration", type=float, default=1.5, help="Min rally duration (sec)")
    parser.add_argument("--max-gap", type=float, default=1.2, help="Max dead-ball gap inside rally (sec)")
    parser.add_argument(
        "--percentile",
        type=float,
        default=55.0,
        help="Court motion percentile threshold for active play",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    calib_data: Optional[Dict[str, Any]] = None
    calib_path = Path(args.calib) if args.calib else None
    if calib_path and calib_path.exists():
        with calib_path.open("r", encoding="utf-8") as f:
            calib_data = json.load(f)

    rallies, meta = detect_candidate_rallies(
        video_path=video_path,
        calib=calib_data,
        frame_step=args.frame_step,
        min_rally_duration_s=args.min_duration,
        max_gap_duration_s=args.max_gap,
        activity_percentile=args.percentile,
    )
    rallies = reindex_rallies(rallies, meta["fps"])

    out_path = (
        Path(args.out)
        if args.out
        else Path("data/rally_plans") / f"{video_path.stem}_rallies.json"
    )

    plan = {
        "video_name": video_path.name,
        "mode": calib_data.get("mode", "DOUBLES") if calib_data else "DOUBLES",
        "fps": meta["fps"],
        "total_frames": meta["total_frames"],
        "distance_reset_policy": "per_game_set",
        "rallies": [r.to_dict() for r in rallies],
    }

    save_rally_plan(out_path, plan)
    print(f"Saved {len(rallies)} candidate rallies to {out_path}")


if __name__ == "__main__":
    main()