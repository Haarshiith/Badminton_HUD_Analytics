import argparse
from pathlib import Path
from typing import List

from src.rallies.schema import RallyWindow, load_rally_plan, reindex_rallies, save_rally_plan


def print_rallies(plan: dict) -> None:
    fps = float(plan.get("fps", 30.0))
    rallies = plan.get("rallies", [])
    print(f"\nVideo: {plan.get('video_name')} | Mode: {plan.get('mode')} | FPS: {fps}")
    print("ID | Game | Reset | Start Frame (s)   | End Frame (s)     | Dur (s) | Notes")
    print("-" * 82)
    for r in rallies:
        print(
            f"{r['rally_id']:2d} | {r['game_id']:4d} | {str(r['game_reset']):5s} | "
            f"{r['start_frame']:6d} ({r['start_s']:6.2f}s) | "
            f"{r['end_frame']:6d} ({r['end_s']:6.2f}s) | "
            f"{r['duration_s']:7.2f} | {r.get('notes', '')}"
        )
    print()


def interactive_loop(plan: dict, plan_path: Path) -> None:
    fps = float(plan.get("fps", 30.0))
    windows: List[RallyWindow] = [RallyWindow.from_dict(x) for x in plan.get("rallies", [])]

    while True:
        plan["rallies"] = [w.to_dict() for w in windows]
        print_rallies(plan)
        print("Commands:")
        print("  edit <id> <start_frame> <end_frame>   -> update rally frame range")
        print("  add <start_frame> <end_frame> [reset] -> add rally (reset: true/false)")
        print("  reset <id> <true|false>               -> set game/set distance reset on rally <id>")
        print("  del <id>                              -> delete rally <id>")
        print("  save                                  -> save plan and exit")
        print("  quit                                  -> exit without saving")

        raw = input("> ").strip()
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()

        try:
            if cmd == "quit":
                print("Exited without saving.")
                return
            elif cmd == "save":
                windows = reindex_rallies(windows, fps)
                plan["rallies"] = [w.to_dict() for w in windows]
                save_rally_plan(plan_path, plan)
                print(f"Saved updated rally plan to {plan_path}.")
                return
            elif cmd == "edit" and len(parts) == 4:
                rid, s_f, e_f = int(parts[1]), int(parts[2]), int(parts[3])
                for w in windows:
                    if w.rally_id == rid:
                        w.start_frame = s_f
                        w.end_frame = e_f
                        w.notes = "manually edited"
                windows = reindex_rallies(windows, fps)
            elif cmd == "add" and len(parts) in (3, 4):
                s_f, e_f = int(parts[1]), int(parts[2])
                is_reset = (len(parts) == 4 and parts[3].lower() == "true")
                new_id = max([w.rally_id for w in windows], default=0) + 1
                windows.append(
                    RallyWindow(
                        rally_id=new_id,
                        game_id=1,
                        start_frame=s_f,
                        end_frame=e_f,
                        start_s=round(s_f / fps, 3),
                        end_s=round(e_f / fps, 3),
                        duration_s=round(max(0.0, (e_f - s_f) / fps), 3),
                        game_reset=is_reset,
                        notes="manually added",
                    )
                )
                windows = reindex_rallies(windows, fps)
            elif cmd == "reset" and len(parts) == 3:
                rid = int(parts[1])
                flag = parts[2].lower() == "true"
                for w in windows:
                    if w.rally_id == rid:
                        w.game_reset = flag
                windows = reindex_rallies(windows, fps)
            elif cmd == "del" and len(parts) == 2:
                rid = int(parts[1])
                windows = [w for w in windows if w.rally_id != rid]
                windows = reindex_rallies(windows, fps)
            else:
                print("Unrecognized command or arguments.")
        except Exception as exc:
            print(f"Error: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review and edit rally & game/set plan.")
    parser.add_argument(
        "--plan",
        default="data/rally_plans/dataset_1_rallies.json",
        help="Path to rally plan JSON",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Print current rally plan and exit without editing",
    )
    args = parser.parse_args()

    plan_path = Path(args.plan)
    plan = load_rally_plan(plan_path)
    if args.non_interactive:
        print_rallies(plan)
    else:
        interactive_loop(plan, plan_path)


if __name__ == "__main__":
    main()