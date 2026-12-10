import argparse
import subprocess
import sys
from pathlib import Path


def clear_src_pycache(project_root: Path) -> None:
    src_dir = project_root / "src"
    if not src_dir.exists():
        return
    for cache_dir in src_dir.rglob("__pycache__"):
        for child in cache_dir.iterdir():
            child.unlink(missing_ok=True)
        cache_dir.rmdir()


def run_step(cmd: list[str], cwd: Path, label: str) -> None:
    print(f"\n=== {label} ===")
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        print(f"[{label}] Failed with exit code {res.returncode}")
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Badminton HUD pipeline.")
    parser.add_argument("--name", default="dataset_1", help="Dataset stem name (default: dataset_1)")
    parser.add_argument("--video", default=None, help="Override path to input video")
    parser.add_argument("--weights", default="models/detectors/yolov8n.pt", help="YOLO detector weights path")
    parser.add_argument("--min-shot-gap", default="16", help="Minimum frames between shots")
    parser.add_argument("--skip-calibrate", action="store_true", help="Skip court calibration step")
    parser.add_argument("--out", default=None, help="Override path to output HUD video")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    clear_src_pycache(root)

    stem = args.name
    video_path = args.video or f"data/raw/{stem}.mp4"
    telemetry_path = f"data/telemetry/{stem}_telemetry.json"
    events_path = f"data/telemetry/{stem}_events.json"
    out_path = args.out or f"data/outputs/{stem}_hud.mp4"

    if not args.skip_calibrate:
        run_step(
            [sys.executable, "-m", "src.cli.calibrate_court", "--video", video_path],
            root,
            "Step 1/4: Court Calibration",
        )

    run_step(
        [
            sys.executable,
            "-m",
            "src.cli.track_objects",
            "--video",
            video_path,
            "--weights",
            args.weights,
            "--out",
            telemetry_path,
        ],
        root,
        "Step 2/4: Player & Shuttle Tracking",
    )

    run_step(
        [
            sys.executable,
            "-m",
            "src.cli.analyze_events",
            "--telemetry",
            telemetry_path,
            "--min-shot-gap",
            str(args.min_shot_gap),
        ],
        root,
        "Step 3/4: Shot & Speed Analytics",
    )

    run_step(
        [
            sys.executable,
            "-m",
            "src.cli.render_hud",
            "--video",
            video_path,
            "--events",
            events_path,
            "--out",
            out_path,
        ],
        root,
        "Step 4/4: Render Final HUD Video",
    )

    print(f"\n[Pipeline Complete] Final HUD saved to: {out_path}")


if __name__ == "__main__":
    main()