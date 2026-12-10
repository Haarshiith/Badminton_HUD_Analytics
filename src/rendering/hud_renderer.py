from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.rendering.court_map import render_2d_court_map


PLAYER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "P1": (80, 220, 255),
    "P2": (255, 160, 70),
    "P3": (120, 255, 120),
    "P4": (255, 110, 190),
}


def _normalize_point(val: Any) -> Optional[List[float]]:
    if val is None:
        return None
    if isinstance(val, dict):
        if "x" in val and "y" in val and val["x"] is not None and val["y"] is not None:
            return [float(val["x"]), float(val["y"])]
        return None
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        if val[0] is not None and val[1] is not None:
            return [float(val[0]), float(val[1])]
    return None


def _normalize_points_map(raw: Optional[Dict[str, Any]]) -> Dict[str, Optional[List[float]]]:
    out: Dict[str, Optional[List[float]]] = {"P1": None, "P2": None, "P3": None, "P4": None}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        key = str(k).strip().upper()
        if key in out:
            out[key] = _normalize_point(v)
    return out


def _normalize_dist_map(raw: Optional[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        key = str(k).strip().upper()
        if key in out and v is not None:
            try:
                out[key] = float(v)
            except (TypeError, ValueError):
                pass
    return out


def _draw_translucent_card(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    bg_color: Tuple[int, int, int] = (18, 22, 27),
    alpha: float = 0.78,
    border_color: Tuple[int, int, int] = (75, 86, 98),
    thickness: int = 1,
) -> None:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, pt1[0]))
    y1 = max(0, min(h - 1, pt1[1]))
    x2 = max(0, min(w, pt2[0]))
    y2 = max(0, min(h, pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)
    if thickness > 0:
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border_color, thickness, cv2.LINE_AA)


def _draw_player_markers(
    frame: np.ndarray,
    players_px: Dict[str, Optional[List[float]]],
    is_singles: bool,
) -> None:
    active_ids = ["P1", "P2"] if is_singles else ["P1", "P2", "P3", "P4"]
    for pid in active_ids:
        pt = players_px.get(pid)
        if pt is None or len(pt) != 2:
            continue
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        color = PLAYER_COLORS.get(pid, (255, 255, 255))

        cv2.ellipse(frame, (px, py), (18, 8), 0.0, 0.0, 360.0, (12, 14, 16), 3, cv2.LINE_AA)
        cv2.ellipse(frame, (px, py), (18, 8), 0.0, 0.0, 360.0, color, 2, cv2.LINE_AA)

        bx1, by1 = px - 18, py - 34
        bx2, by2 = px + 22, py - 14
        _draw_translucent_card(
            frame,
            (bx1, by1),
            (bx2, by2),
            bg_color=(16, 20, 24),
            alpha=0.82,
            border_color=color,
            thickness=1,
        )
        cv2.putText(
            frame,
            pid,
            (bx1 + 6, by1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (245, 248, 250),
            1,
            cv2.LINE_AA,
        )


def render_hud_frame(
    frame: np.ndarray,
    mode: str,
    game_id: int = 1,
    in_rally: bool = True,
    point_duration_s: float = 0.0,
    latest_shot_speed_kmh: float = 0.0,
    peak_rally_speed_kmh: float = 0.0,
    shot_count: int = 0,
    latest_shot_type: str = "Clear",
    active_rally_dist_m: Optional[Dict[str, Any]] = None,
    game_cumulative_dist_m: Optional[Dict[str, Any]] = None,
    player_positions_m: Optional[Dict[str, Any]] = None,
    shuttle_trail_m: Optional[List[Tuple[float, float]]] = None,
    shuttle_curr_m: Optional[Tuple[float, float]] = None,
    court_length_m: float = 13.4,
    full_doubles_width_m: float = 6.1,
    singles_width_m: float = 5.18,
    players_px: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    resolved_game_id = int(kwargs.get("game_num", game_id) if game_id is None else game_id)

    raw_court = player_positions_m if player_positions_m is not None else kwargs.get("players_court_m")
    norm_court = _normalize_points_map(raw_court)

    raw_px = players_px if players_px is not None else kwargs.get("player_positions_px")
    norm_px = _normalize_points_map(raw_px)

    raw_active = active_rally_dist_m if active_rally_dist_m is not None else kwargs.get("active_dist_m")
    raw_game = game_cumulative_dist_m if game_cumulative_dist_m is not None else kwargs.get("game_total_dist_m")
    norm_active_dist = _normalize_dist_map(raw_active)
    norm_game_dist = _normalize_dist_map(raw_game)

    raw_latest = latest_shot_speed_kmh if latest_shot_speed_kmh else kwargs.get("latest_speed_kmh", 0.0)
    raw_peak = peak_rally_speed_kmh if peak_rally_speed_kmh else kwargs.get("peak_speed_kmh", 0.0)
    cur_latest_spd = float(raw_latest or 0.0)
    cur_peak_spd = float(raw_peak or 0.0)

    is_singles = mode.strip().upper() == "SINGLES"
    active_ids = ["P1", "P2"] if is_singles else ["P1", "P2", "P3", "P4"]

    # On-court player rings & badges when pixel coordinates are provided
    if any(v is not None for v in norm_px.values()):
        _draw_player_markers(out, norm_px, is_singles=is_singles)

    margin = max(14, int(round(min(w, h) * 0.018)))

    # 1. TOP-LEFT CARD: Narrower width + one item per line + larger readable text
    tl_w = max(285, min(355, int(round(w * 0.24))))
    tl_h = max(128, int(round(h * 0.175)))
    _draw_translucent_card(out, (margin, margin), (margin + tl_w, margin + tl_h), alpha=0.80)

    state_str = "IN RALLY" if in_rally else "BETWEEN RALLIES"
    header_txt = f"{mode.upper()} | G{resolved_game_id} | {state_str}"
    cv2.putText(
        out,
        header_txt,
        (margin + 12, margin + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (170, 215, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.line(
        out,
        (margin + 12, margin + 30),
        (margin + tl_w - 12, margin + 30),
        (65, 75, 86),
        1,
        cv2.LINE_AA,
    )

    line_y1 = margin + 56
    line_y2 = margin + 84
    line_y3 = margin + 112

    cv2.putText(
        out,
        f"PT: {point_duration_s:.1f}s",
        (margin + 12, line_y1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"No of Shots: {shot_count}",
        (margin + 12, line_y2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Type of Shot: {latest_shot_type}",
        (margin + 12, line_y3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (110, 235, 255),
        2,
        cv2.LINE_AA,
    )

    # 2. TOP-RIGHT SPLIT CARDS: LATEST SPEED & PEAK SPEED side by side
    speed_card_w = max(165, min(220, int(round(w * 0.145))))
    speed_card_h = max(84, int(round(h * 0.115)))
    gap = 10
    right_edge = w - margin
    peak_x1 = right_edge - speed_card_w
    latest_x1 = peak_x1 - gap - speed_card_w

    _draw_translucent_card(
        out,
        (latest_x1, margin),
        (latest_x1 + speed_card_w, margin + speed_card_h),
        alpha=0.82,
    )
    cv2.putText(
        out,
        "LATEST SPEED",
        (latest_x1 + 11, margin + 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (175, 185, 196),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"{cur_latest_spd:.1f}",
        (latest_x1 + 11, margin + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (80, 225, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "km/h",
        (latest_x1 + speed_card_w - 46, margin + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (175, 185, 196),
        1,
        cv2.LINE_AA,
    )

    _draw_translucent_card(
        out,
        (peak_x1, margin),
        (right_edge, margin + speed_card_h),
        alpha=0.82,
    )
    cv2.putText(
        out,
        "PEAK SPEED",
        (peak_x1 + 11, margin + 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (175, 185, 196),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"{cur_peak_spd:.1f}",
        (peak_x1 + 11, margin + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (110, 255, 160),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "km/h",
        (peak_x1 + speed_card_w - 46, margin + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (175, 185, 196),
        1,
        cv2.LINE_AA,
    )

    # 3. BOTTOM-LEFT CARD: Compact width so it stays off the court + clear distance rows
    row_h = max(25, int(round(h * 0.034)))
    bl_w = max(310, min(375, int(round(w * 0.255))))
    bl_h = 50 + len(active_ids) * row_h + 12
    bl_y1 = h - margin - bl_h
    bl_y2 = h - margin

    _draw_translucent_card(out, (margin, bl_y1), (margin + bl_w, bl_y2), alpha=0.82)

    cv2.putText(
        out,
        "DISTANCE COVERED",
        (margin + 12, bl_y1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"RALLY | G{resolved_game_id} TOTAL",
        (margin + 12, bl_y1 + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (155, 168, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        out,
        (margin + 12, bl_y1 + 42),
        (margin + bl_w - 12, bl_y1 + 42),
        (65, 75, 86),
        1,
        cv2.LINE_AA,
    )

    col2_x = margin + int(bl_w * 0.45)
    for idx, pid in enumerate(active_ids):
        ry = bl_y1 + 42 + (idx + 1) * row_h - 6
        dot_color = PLAYER_COLORS.get(pid, (255, 255, 255))
        cv2.circle(out, (margin + 19, ry - 4), 5, dot_color, -1, cv2.LINE_AA)
        cv2.circle(out, (margin + 19, ry - 4), 6, (15, 15, 15), 1, cv2.LINE_AA)

        r_dist = norm_active_dist.get(pid, 0.0)
        g_dist = norm_game_dist.get(pid, 0.0)

        cv2.putText(
            out,
            f"{pid}: {r_dist:4.1f}m",
            (margin + 30, ry),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (242, 246, 250),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"| G{resolved_game_id}: {g_dist:5.1f}m",
            (col2_x, ry),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (195, 210, 225),
            1,
            cv2.LINE_AA,
        )

    # 4. BOTTOM-RIGHT COURT MAP inside a clean translucent frame
    map_h = max(210, min(int(round(h * 0.34)), h - 2 * margin - speed_card_h - 24))
    map_w = max(135, int(round(map_h * 0.60)))
    map_x1 = w - margin - map_w
    map_y1 = h - margin - map_h

    _draw_translucent_card(
        out,
        (map_x1 - 4, map_y1 - 4),
        (w - margin + 4, h - margin + 4),
        alpha=0.72,
    )
    court_img = render_2d_court_map(
        mode=mode,
        court_length_m=court_length_m,
        full_doubles_width_m=full_doubles_width_m,
        singles_width_m=singles_width_m,
        player_positions_m=norm_court,
        shuttle_trail_m=shuttle_trail_m,
        shuttle_curr_m=shuttle_curr_m,
        width_px=map_w,
        height_px=map_h,
    )
    out[map_y1 : map_y1 + map_h, map_x1 : map_x1 + map_w] = court_img

    return out