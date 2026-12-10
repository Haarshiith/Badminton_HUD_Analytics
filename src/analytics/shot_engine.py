from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def interpolate_shuttle_track(
    shuttle_court_m: List[Optional[List[float]]],
) -> Tuple[List[Optional[Tuple[float, float]]], List[bool]]:
    """Linearly interpolate missing shuttle positions across short gaps."""
    n = len(shuttle_court_m)
    pts: List[Optional[Tuple[float, float]]] = [
        (float(p[0]), float(p[1])) if p is not None and len(p) == 2 else None
        for p in shuttle_court_m
    ]
    interpolated = [False] * n

    valid_indices = [i for i, p in enumerate(pts) if p is not None]
    if len(valid_indices) < 2:
        return pts, interpolated

    for idx in range(len(valid_indices) - 1):
        i0 = valid_indices[idx]
        i1 = valid_indices[idx + 1]
        gap = i1 - i0
        if 1 < gap <= 12:
            p0 = np.asarray(pts[i0], dtype=np.float64)
            p1 = np.asarray(pts[i1], dtype=np.float64)
            for k in range(1, gap):
                alpha = k / gap
                interp = p0 + (p1 - p0) * alpha
                pts[i0 + k] = (float(interp[0]), float(interp[1]))
                interpolated[i0 + k] = True

    return pts, interpolated


def compute_shuttle_speeds_kmh(
    track_m: List[Optional[Tuple[float, float]]],
    fps: float,
    max_plausible_kmh: float = 420.0,
) -> List[float]:
    """Compute smoothed horizontal/court-projected shuttle speeds in km/h per frame."""
    n = len(track_m)
    if n == 0:
        return []
    dt = 1.0 / fps if fps > 0 else (1.0 / 30.0)
    raw_speeds = [0.0] * n

    for i in range(1, n):
        p_prev = track_m[i - 1]
        p_curr = track_m[i]
        if p_prev is None or p_curr is None:
            continue
        dist_m = float(np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]))
        speed_kmh = (dist_m / dt) * 3.6
        if 0.0 <= speed_kmh <= max_plausible_kmh:
            raw_speeds[i] = speed_kmh

    # 3-frame moving average to smooth tracking jitter
    arr = np.asarray(raw_speeds, dtype=np.float64)
    kernel = np.ones(3, dtype=np.float64) / 3.0
    smoothed = np.convolve(arr, kernel, mode="same")
    return [round(float(v), 1) for v in smoothed]


def _nearest_player(
    shuttle_pt: Optional[Tuple[float, float]],
    frame_idx: int,
    players_court_m: Dict[str, List[Optional[List[float]]]],
) -> Optional[str]:
    if shuttle_pt is None:
        return None
    best_pid: Optional[str] = None
    best_dist = 999999.0
    for pid, series in players_court_m.items():
        if frame_idx < len(series) and series[frame_idx] is not None:
            px, py = float(series[frame_idx][0]), float(series[frame_idx][1])
            d = float(np.hypot(shuttle_pt[0] - px, shuttle_pt[1] - py))
            if d < best_dist:
                best_dist = d
                best_pid = pid
    return best_pid if best_dist <= 3.0 else None


def _classify_shot(
    shot_index: int,
    speed_kmh: float,
    shuttle_pt: Optional[Tuple[float, float]],
    prev_pt: Optional[Tuple[float, float]],
    next_pt: Optional[Tuple[float, float]],
    net_x_m: float,
) -> Tuple[str, float]:
    """Always assign a concrete badminton shot label without 'Unclear'."""
    if shot_index == 0:
        return "Serve", 0.85

    if shuttle_pt is None:
        return ("Clear" if speed_kmh >= 75.0 else "Drop"), 0.60

    dist_to_net = abs(shuttle_pt[0] - net_x_m)
    dx_in = (shuttle_pt[0] - prev_pt[0]) if prev_pt is not None else 0.0
    dy_in = (shuttle_pt[1] - prev_pt[1]) if prev_pt is not None else 0.0
    dx_out = (next_pt[0] - shuttle_pt[0]) if next_pt is not None else dx_in
    dy_out = (next_pt[1] - shuttle_pt[1]) if next_pt is not None else dy_in

    travel_out = float(np.hypot(dx_out, dy_out))
    x_reversed = (dx_in * dx_out) < 0.0

    # Net cord / tight net play
    if dist_to_net <= 1.4 and speed_kmh < 70.0:
        return "Net Shot", 0.80

    # Fast downward/attacking hit away from net
    if speed_kmh >= 120.0 and dist_to_net > 1.4:
        return "Smash", 0.85

    # Crisp mid-court / flat exchange
    if 75.0 <= speed_kmh < 120.0 and abs(dx_out) >= abs(dy_out) * 0.8:
        return "Drive", 0.76

    # Short placement near front/mid court
    if speed_kmh < 75.0 and travel_out < 3.5:
        return "Drop", 0.75

    # Deep high trajectory or reversal back deep
    if x_reversed and speed_kmh >= 65.0:
        return "Clear", 0.76

    return ("Clear" if speed_kmh >= 60.0 else "Lift"), 0.72


def _closest_player_distance_m(
    shuttle_pt: Optional[Tuple[float, float]],
    frame_idx: int,
    players_court_m: Dict[str, List[Optional[List[float]]]],
) -> Tuple[Optional[str], float]:
    if shuttle_pt is None:
        return None, 999999.0
    best_pid: Optional[str] = None
    best_dist = 999999.0
    for pid, series in players_court_m.items():
        if frame_idx < len(series) and series[frame_idx] is not None:
            px, py = float(series[frame_idx][0]), float(series[frame_idx][1])
            d = float(np.hypot(shuttle_pt[0] - px, shuttle_pt[1] - py))
            if d < best_dist:
                best_dist = d
                best_pid = pid
    return best_pid, best_dist

def _find_contact_frame_near(
    track_m: List[Optional[Tuple[float, float]]],
    raw_pts: List[Optional[Tuple[float, float]]],
    center_idx: int,
    players_m: Dict[str, List[Optional[List[float]]]],
    max_contact_dist_m: float = 1.45,
    search_radius: int = 3,
) -> int:
    """Snap a candidate hit to the closest frame within +/- search_radius with real shuttle + player proximity."""
    n = len(track_m)
    lo = max(1, center_idx - search_radius)
    hi = min(n - 2, center_idx + search_radius)

    best_idx = center_idx
    best_score = -1e9

    for k in range(lo, hi + 1):
        if track_m[k] is None:
            continue
        _, p_dist = _closest_player_distance_m(track_m[k], k, players_m)
        if p_dist > max_contact_dist_m:
            continue

        # Bonus for real (non-interpolated) shuttle detection
        obs_bonus = 25.0 if (k < len(raw_pts) and raw_pts[k] is not None) else 0.0

        # Bonus for trajectory direction reversal right at frame k
        rev_bonus = 0.0
        p_prev, p_curr, p_next = track_m[k - 1], track_m[k], track_m[k + 1]
        if p_prev is not None and p_curr is not None and p_next is not None:
            vx1, vy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            vx2, vy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            if (vx1 * vx2 < 0.0) or (vy1 * vy2 < 0.0):
                rev_bonus = 40.0

        proximity_bonus = max(0.0, (max_contact_dist_m - p_dist) * 20.0)
        score = obs_bonus + rev_bonus + proximity_bonus
        if score > best_score:
            best_score = score
            best_idx = k

    return best_idx

def _stabilize_players_by_side(
    players_court_m: Dict[str, List[Optional[List[float]]]],
    net_x_m: float = 6.7,
    mode: str = "DOUBLES",
) -> Dict[str, List[Optional[List[float]]]]:
    """
    Keep P1 & P3 on the bottom/near half and P2 & P4 on the top/far half in DOUBLES,
    or P1 on the bottom/near half and P2 on the top/far half in SINGLES, while
    interpolating short missing gaps without dropping players.
    """
    if not players_court_m:
        return players_court_m

    is_singles = str(mode or "DOUBLES").strip().upper() == "SINGLES"
    active_pids = ["P1", "P2"] if is_singles else ["P1", "P2", "P3", "P4"]
    all_pids = ["P1", "P2", "P3", "P4"]

    max_len = max((len(v) for v in players_court_m.values() if isinstance(v, list)), default=0)
    if max_len == 0:
        return players_court_m

    near_ids = ("P1",) if is_singles else ("P1", "P3")
    far_ids = ("P2",) if is_singles else ("P2", "P4")

    near_xs: List[float] = []
    far_xs: List[float] = []
    for k in range(max_len):
        for nid in near_ids:
            s = players_court_m.get(nid)
            if isinstance(s, list) and k < len(s) and s[k] is not None and len(s[k]) >= 2:
                near_xs.append(float(s[k][0]))
        for fid in far_ids:
            s = players_court_m.get(fid)
            if isinstance(s, list) and k < len(s) and s[k] is not None and len(s[k]) >= 2:
                far_xs.append(float(s[k][0]))

    near_is_ge_net = (
        (float(np.mean(near_xs)) >= float(np.mean(far_xs)))
        if (near_xs and far_xs)
        else True
    )

    def _side_penalty(pid: str, x_val: float) -> float:
        on_near = (x_val >= net_x_m) if near_is_ge_net else (x_val < net_x_m)
        expects_near = pid in near_ids
        return 0.0 if on_near == expects_near else 6.0

    raw_series: Dict[str, List[Optional[Tuple[float, float]]]] = {}
    for pid in active_pids:
        src = players_court_m.get(pid, [])
        arr: List[Optional[Tuple[float, float]]] = []
        for i in range(max_len):
            if isinstance(src, list) and i < len(src) and src[i] is not None and len(src[i]) >= 2:
                arr.append((float(src[i][0]), float(src[i][1])))
            else:
                arr.append(None)
        raw_series[pid] = arr

    assigned: Dict[str, List[Optional[Tuple[float, float]]]] = {
        pid: [None] * max_len for pid in active_pids
    }
    last_known: Dict[str, Optional[Tuple[float, float]]] = {pid: None for pid in active_pids}

    for i in range(max_len):
        detections: List[Tuple[float, float]] = []
        for pid in active_pids:
            pt = raw_series[pid][i]
            if pt is not None:
                detections.append(pt)

        if not detections:
            continue

        used_det = set()
        ordered_pids = sorted(
            active_pids,
            key=lambda p: (
                0
                if (raw_series[p][i] is not None and _side_penalty(p, raw_series[p][i][0]) == 0.0)
                else 1
            ),
        )

        for pid in ordered_pids:
            best_d_idx: Optional[int] = None
            best_cost = 1e9
            for d_idx, (dx, dy) in enumerate(detections):
                if d_idx in used_det:
                    continue
                dist_cost = (
                    float(np.hypot(dx - last_known[pid][0], dy - last_known[pid][1]))
                    if last_known[pid] is not None
                    else 0.0
                )
                cost = dist_cost + _side_penalty(pid, dx)
                if cost < best_cost:
                    best_cost = cost
                    best_d_idx = d_idx

            if best_d_idx is not None:
                chosen = detections[best_d_idx]
                assigned[pid][i] = chosen
                last_known[pid] = chosen
                used_det.add(best_d_idx)

    stabilized: Dict[str, List[Optional[List[float]]]] = {}
    for pid in all_pids:
        if pid not in active_pids:
            stabilized[pid] = [None] * max_len
            continue

        series = assigned[pid]
        valid_indices = [idx for idx, val in enumerate(series) if val is not None]
        out_series: List[Optional[List[float]]] = [None] * max_len

        if not valid_indices:
            stabilized[pid] = out_series
            continue

        for i in range(max_len):
            if series[i] is not None:
                out_series[i] = [round(series[i][0], 3), round(series[i][1], 3)]
            elif i < valid_indices[0]:
                first_pt = series[valid_indices[0]]
                out_series[i] = [round(first_pt[0], 3), round(first_pt[1], 3)]
            elif i > valid_indices[-1]:
                last_pt = series[valid_indices[-1]]
                out_series[i] = [round(last_pt[0], 3), round(last_pt[1], 3)]
            else:
                prev_i = max(idx for idx in valid_indices if idx < i)
                next_i = min(idx for idx in valid_indices if idx > i)
                p_a = series[prev_i]
                p_b = series[next_i]
                alpha = (i - prev_i) / float(max(1, next_i - prev_i))
                ix = p_a[0] + alpha * (p_b[0] - p_a[0])
                iy = p_a[1] + alpha * (p_b[1] - p_a[1])
                out_series[i] = [round(ix, 3), round(iy, 3)]

        stabilized[pid] = out_series

    return stabilized

def analyze_rally_events(
    rally: Dict[str, Any],
    fps: float,
    net_x_m: float = 6.7,
    min_shot_gap_frames: int = 16,
    max_contact_dist_m: float = 1.35,
) -> Dict[str, Any]:
    start_f = int(rally["start_frame"])
    shuttle_raw = rally.get("shuttle_court_m", [])
    players_m = rally.get("players_court_m", {})
    rally_mode = str(rally.get("mode", "DOUBLES"))
    players_m = _stabilize_players_by_side(players_m, net_x_m=net_x_m, mode=rally_mode)

    raw_pts: List[Optional[Tuple[float, float]]] = [
        (float(p[0]), float(p[1])) if p is not None and len(p) == 2 else None
        for p in shuttle_raw
    ]
    track_m, interp_flags = interpolate_shuttle_track(shuttle_raw)
    speeds_kmh = compute_shuttle_speeds_kmh(track_m, fps=fps)

    candidate_indices: List[int] = []
    n = len(speeds_kmh)

    for i in range(2, max(2, n - 3)):
        # Must have a real shuttle observation at frame i and non-zero shuttle speed
        if i >= len(raw_pts) or raw_pts[i] is None or track_m[i] is None:
            continue

        curr_speed = speeds_kmh[i]
        if curr_speed < 20.0:
            continue

        nearest_pid, p_dist = _closest_player_distance_m(track_m[i], i, players_m)
        if nearest_pid is None or p_dist > max_contact_dist_m:
            continue

        pre_vals = [speeds_kmh[k] for k in (i - 2, i - 1) if k >= 0]
        post_vals = [speeds_kmh[k] for k in (i + 1, i + 2, i + 3) if k < n]
        pre_speed = max(pre_vals, default=0.0)
        post_speed = max(post_vals, default=0.0)

        accel_launch = (post_speed - pre_speed >= 15.0) and (post_speed >= 30.0)
        peak_strike = (
            curr_speed >= 35.0
            and curr_speed >= speeds_kmh[i - 1]
            and (i + 1 < n and curr_speed >= speeds_kmh[i + 1])
        )

        p_curr = track_m[i]
        p_ahead = track_m[min(n - 1, i + 3)]
        outward_travel = 0.0
        if p_curr is not None and p_ahead is not None:
            outward_travel = float(np.hypot(p_ahead[0] - p_curr[0], p_ahead[1] - p_curr[1]))

        if (accel_launch or peak_strike) and (outward_travel >= 0.25 or post_speed >= 35.0):
            if not candidate_indices or (i - candidate_indices[-1]) >= min_shot_gap_frames:
                candidate_indices.append(i)

    snapped_indices: List[int] = []
    for raw_i in candidate_indices:
        snapped_i = _find_contact_frame_near(
            track_m=track_m,
            raw_pts=raw_pts,
            center_idx=raw_i,
            players_m=players_m,
            max_contact_dist_m=max_contact_dist_m,
            search_radius=3,
        )
        if not snapped_indices or (snapped_i - snapped_indices[-1]) >= max(6, min_shot_gap_frames - 4):
            snapped_indices.append(snapped_i)

    candidate_indices = sorted(set(snapped_indices))
    
    shots: List[Dict[str, Any]] = []
    for shot_idx, local_i in enumerate(candidate_indices):
        pt = track_m[local_i]
        prev_pt = track_m[local_i - 1] if local_i > 0 else None
        next_pt = track_m[local_i + 1] if local_i + 1 < len(track_m) else None
        spd = speeds_kmh[local_i] if local_i < len(speeds_kmh) else 0.0
        shot_type, conf = _classify_shot(
            shot_index=shot_idx,
            speed_kmh=spd,
            shuttle_pt=pt,
            prev_pt=prev_pt,
            next_pt=next_pt,
            net_x_m=net_x_m,
        )
        player_id, _ = _closest_player_distance_m(pt, local_i, players_m)
        abs_frame = start_f + local_i
        time_s = round(abs_frame / fps, 3) if fps > 0 else 0.0

        shots.append(
            {
                "shot_number": shot_idx + 1,
                "frame": abs_frame,
                "local_frame": local_i,
                "time_s": time_s,
                "player_id": player_id,
                "shot_type": shot_type,
                "speed_kmh": round(float(spd), 1),
                "confidence": round(float(conf), 2),
                "shuttle_court_m": [round(pt[0], 3), round(pt[1], 3)] if pt else None,
            }
        )

    shot_speeds = [float(s["speed_kmh"]) for s in shots]
    peak_speed = round(max([max(speeds_kmh, default=0.0)] + shot_speeds), 1)
    latest_speed = round(shot_speeds[-1], 1) if shot_speeds else 0.0
    latest_type = shots[-1]["shot_type"] if shots else "Clear"

    enriched = dict(rally)
    enriched["shuttle_interpolated_court_m"] = [
        [round(p[0], 3), round(p[1], 3)] if p is not None else None for p in track_m
    ]
    enriched["shuttle_is_interpolated"] = interp_flags
    enriched["shuttle_speed_kmh_series"] = speeds_kmh
    enriched["shots"] = shots
    enriched["shot_count"] = len(shots)
    enriched["latest_shot_type"] = latest_type
    enriched["latest_shot_speed_kmh"] = latest_speed
    enriched["peak_rally_speed_kmh"] = peak_speed
    enriched["players_court_m"] = players_m
    return enriched