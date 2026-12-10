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


def build_track_args(raw_args: list[str]) -> list[str]:
    if not raw_args:
        return [
            "--video",
            "data/raw/dataset_1.mp4",
            "--weights",
            "models/detectors/yolov8n.pt",
            "--out",
            "data/telemetry/dataset_1_telemetry.json",
        ]

    # Support shorthand `--name dataset_2` alongside standard CLI flags
    if len(raw_args) == 2 and raw_args[0] == "--name":
        stem = raw_args[1]
        return [
            "--video",
            f"data/raw/{stem}.mp4",
            "--weights",
            "models/detectors/yolov8n.pt",
            "--out",
            f"data/telemetry/{stem}_telemetry.json",
        ]

    return raw_args


def main() -> None:
    root = Path(__file__).resolve().parent
    clear_src_pycache(root)

    args = build_track_args(sys.argv[1:])
    cmd = [sys.executable, "-m", "src.cli.track_objects"] + args

    print("[Track] Tracking players and shuttle trajectory...")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        sys.exit(result.returncode)
    print("[Track] Completed.")


if __name__ == "__main__":
    main()