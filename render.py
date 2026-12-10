import sys
from pathlib import Path

from src.cli.render_hud import main as render_hud_main


DEFAULT_ARGS = [
    "--video",
    "data/raw/dataset_1.mp4",
    "--events",
    "data/telemetry/dataset_1_events.json",
    "--out",
    "data/outputs/final_hud.mp4",
]


def clear_src_pycache(root: Path) -> None:
    src_dir = root / "src"
    if not src_dir.exists():
        return
    for cache_dir in src_dir.rglob("__pycache__"):
        for child in cache_dir.iterdir():
            child.unlink(missing_ok=True)
        cache_dir.rmdir()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    clear_src_pycache(project_root)

    # Use default dataset_1 arguments when run with no flags; forward custom args otherwise
    sys.argv = [sys.argv[0]] + (DEFAULT_ARGS if len(sys.argv) == 1 else sys.argv[1:])
    print("[Badminton HUD] Starting render pipeline...")
    render_hud_main()
    print("[Badminton HUD] Done.")


if __name__ == "__main__":
    main()