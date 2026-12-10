import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.analytics.shot_engine import analyze_rally_events


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute shot count, shot types, and shuttle speed (km/h) per rally."
    )
    parser.add_argument(
        "--telemetry",
        default="data/telemetry/dataset_1_telemetry.json",
        help="Input Phase 2 telemetry JSON",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output events JSON path (defaults to data/telemetry/<stem>_events.json)",
    )
    parser.add_argument("--net-x", type=float, default=6.7, help="Net X position in meters")
    parser.add_argument(
        "--min-shot-gap",
        type=int,
        default=5,
        help="Minimum frames between consecutive detected shots",
    )
    args = parser.parse_args()

    telem_path = Path(args.telemetry)
    with telem_path.open("r", encoding="utf-8") as f:
        telem = json.load(f)

    fps = float(telem.get("fps", 30.0))
    analyzed_rallies: List[Dict[str, Any]] = []

    for rally in telem.get("rallies", []):
        analyzed_rallies.append(
            analyze_rally_events(
                rally=rally,
                fps=fps,
                net_x_m=args.net_x,
                min_shot_gap_frames=args.min_shot_gap,
            )
        )

    out_path = (
        Path(args.out)
        if args.out
        else Path("data/telemetry") / f"{telem_path.stem.replace('_telemetry', '')}_events.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "video_name": telem.get("video_name"),
        "mode": telem.get("mode", "DOUBLES"),
        "player_count": telem.get("player_count", 4),
        "fps": fps,
        "court_dims_m": telem.get("court_dims_m", {}),
        "rallies": analyzed_rallies,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved Phase 3 rally events for {len(analyzed_rallies)} rallies to {out_path}")


if __name__ == "__main__":
    main()