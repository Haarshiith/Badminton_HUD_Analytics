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


def main() -> None:
    root = Path(__file__).resolve().parent
    clear_src_pycache(root)

    # Default calibration command; forwards custom CLI arguments when supplied
    extra_args = sys.argv[1:]
    cmd = [sys.executable, "-m", "src.cli.calibrate_court"] + (
        ["--video", "data/raw/dataset_1.mp4"] if not extra_args else extra_args
    )

    print("[Calibrate] Starting court calibration...")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        sys.exit(result.returncode)
    print("[Calibrate] Completed.")


if __name__ == "__main__":
    main()