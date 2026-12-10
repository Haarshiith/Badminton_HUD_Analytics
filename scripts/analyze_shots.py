import os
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


def build_analyze_args(raw_args: list[str]) -> list[str]:
    if not raw_args:
        return [
            "--telemetry",
            "data/telemetry/dataset_1_telemetry.json",
            "--min-shot-gap",
            "16",
        ]

    if len(raw_args) == 2 and raw_args[0] == "--name":
        stem = raw_args[1]
        return [
            "--telemetry",
            f"data/telemetry/{stem}_telemetry.json",
            "--min-shot-gap",
            "16",
        ]

    return raw_args


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    clear_src_pycache(project_root)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(project_root) if not existing_pp else f"{project_root}{os.pathsep}{existing_pp}"

    args = build_analyze_args(sys.argv[1:])
    cmd = [sys.executable, "-m", "src.cli.analyze_events"] + args

    print("[Analyze Shots] Detecting shots, speeds, distances, and shot types...")
    result = subprocess.run(cmd, cwd=project_root, env=env)
    if result.returncode != 0:
        sys.exit(result.returncode)
    print("[Analyze Shots] Completed.")


if __name__ == "__main__":
    main()