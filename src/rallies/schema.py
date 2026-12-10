from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RallyWindow:
    rally_id: int
    game_id: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    duration_s: float
    game_reset: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RallyWindow":
        start_frame = int(data["start_frame"])
        end_frame = int(data["end_frame"])
        start_s = float(data["start_s"])
        end_s = float(data["end_s"])
        duration_s = float(data.get("duration_s", max(0.0, end_s - start_s)))
        return cls(
            rally_id=int(data["rally_id"]),
            game_id=int(data.get("game_id", 1)),
            start_frame=start_frame,
            end_frame=end_frame,
            start_s=start_s,
            end_s=end_s,
            duration_s=duration_s,
            game_reset=bool(data.get("game_reset", False)),
            notes=str(data.get("notes", "")),
        )


def reindex_rallies(rallies: List[RallyWindow], fps: float) -> List[RallyWindow]:
    safe_fps = fps if fps > 0 else 30.0
    sorted_rallies = sorted(rallies, key=lambda r: (r.start_frame, r.end_frame))
    normalized: List[RallyWindow] = []
    current_game = 1

    for idx, item in enumerate(sorted_rallies, start=1):
        start_f = max(0, int(item.start_frame))
        end_f = max(start_f, int(item.end_frame))
        start_t = round(start_f / safe_fps, 3)
        end_t = round(end_f / safe_fps, 3)
        dur_t = round(max(0.0, end_t - start_t), 3)

        is_reset = bool(item.game_reset) if idx > 1 else True
        if idx > 1 and is_reset:
            current_game = max(current_game + 1, int(item.game_id))
        else:
            current_game = int(item.game_id) if int(item.game_id) >= 1 else current_game

        normalized.append(
            RallyWindow(
                rally_id=idx,
                game_id=current_game,
                start_frame=start_f,
                end_frame=end_f,
                start_s=start_t,
                end_s=end_t,
                duration_s=dur_t,
                game_reset=is_reset,
                notes=item.notes,
            )
        )
    return normalized


def validate_rally_plan(plan: Dict[str, Any]) -> None:
    rallies = plan.get("rallies", [])
    prev_end = -1
    for r in rallies:
        s_f = int(r["start_frame"])
        e_f = int(r["end_frame"])
        if s_f < 0 or e_f < s_f:
            raise ValueError(f"Invalid frame bounds in rally {r.get('rally_id')}: {s_f}..{e_f}")
        if s_f <= prev_end:
            raise ValueError(
                f"Overlapping or unsorted rally {r.get('rally_id')} starting at frame {s_f} "
                f"(previous ended at {prev_end})."
            )
        prev_end = e_f


def save_rally_plan(path: Path, plan: Dict[str, Any]) -> None:
    validate_rally_plan(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def load_rally_plan(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    validate_rally_plan(plan)
    return plan