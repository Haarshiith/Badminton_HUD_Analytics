from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.geometry.homography import project_points


def foot_point_from_box(xyxy: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) * 0.5, float(y2))


def assign_stable_player_ids(
    detections_m: List[Tuple[float, float]],
    prev_positions_m: Dict[str, Tuple[float, float]],
    expected_count: int,
) -> Dict[str, Optional[Tuple[float, float]]]:
    player_ids = [f"P{i}" for i in range(1, expected_count + 1)]
    assigned: Dict[str, Optional[Tuple[float, float]]] = {pid: None for pid in player_ids}

    if not detections_m:
        for pid in player_ids:
            if pid in prev_positions_m:
                assigned[pid] = prev_positions_m[pid]
        return assigned

    # First frame or no previous tracks: sort left-to-right / top-to-bottom deterministically
    if not prev_positions_m:
        ordered = sorted(detections_m, key=lambda pt: (round(pt[1], 1), pt[0]))
        for idx, pt in enumerate(ordered[:expected_count]):
            assigned[player_ids[idx]] = pt
        return assigned

    # Greedy nearest-neighbor assignment against previous court positions
    remaining_pts = list(detections_m)
    for pid in player_ids:
        prev = prev_positions_m.get(pid)
        if prev is None or not remaining_pts:
            continue
        best_idx = min(
            range(len(remaining_pts)),
            key=lambda i: float(np.hypot(remaining_pts[i][0] - prev[0], remaining_pts[i][1] - prev[1])),
        )
        dist_m = float(np.hypot(remaining_pts[best_idx][0] - prev[0], remaining_pts[best_idx][1] - prev[1]))
        if dist_m <= 3.5:
            assigned[pid] = remaining_pts.pop(best_idx)
        else:
            assigned[pid] = prev

    # Fill any unassigned slots with leftover detections
    for pid in player_ids:
        if assigned[pid] is None and remaining_pts:
            assigned[pid] = remaining_pts.pop(0)
        elif assigned[pid] is None and pid in prev_positions_m:
            assigned[pid] = prev_positions_m[pid]

    return assigned


def compute_rally_distances(
    frames_xy_m: List[Dict[str, Optional[Tuple[float, float]]]],
    expected_count: int,
    min_step_m: float = 0.03,
    max_step_m: float = 1.5,
) -> Dict[str, Any]:
    player_ids = [f"P{i}" for i in range(1, expected_count + 1)]
    rally_dist = {pid: 0.0 for pid in player_ids}
    last_valid: Dict[str, Optional[Tuple[float, float]]] = {pid: None for pid in player_ids}
    series: Dict[str, List[Optional[List[float]]]] = {pid: [] for pid in player_ids}

    for frame_map in frames_xy_m:
        for pid in player_ids:
            pt = frame_map.get(pid)
            if pt is None:
                series[pid].append(None)
                continue
            prev = last_valid[pid]
            if prev is not None:
                step = float(np.hypot(pt[0] - prev[0], pt[1] - prev[1]))
                if min_step_m <= step <= max_step_m:
                    rally_dist[pid] += step
            last_valid[pid] = pt
            series[pid].append([round(pt[0], 3), round(pt[1], 3)])

    return {
        "active_rally_distance_m": {pid: round(rally_dist[pid], 2) for pid in player_ids},
        "positions_court_m": series,
    }


def project_boxes_to_court_m(
    boxes_xyxy: List[Tuple[float, float, float, float]],
    h_px_to_m: List[List[float]],
    court_length_m: float = 13.4,
    court_width_m: float = 6.1,
    margin_m: float = 1.2,
) -> List[Tuple[float, float]]:
    if not boxes_xyxy:
        return []
    feet_px = [foot_point_from_box(box) for box in boxes_xyxy]
    projected = project_points(feet_px, h_px_to_m)
    in_bounds: List[Tuple[float, float]] = []
    for x_m, y_m in projected:
        if (-margin_m <= x_m <= court_length_m + margin_m) and (
            -margin_m <= y_m <= court_width_m + margin_m
        ):
            in_bounds.append((float(x_m), float(y_m)))
    return in_bounds