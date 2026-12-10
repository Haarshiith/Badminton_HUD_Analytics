from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def _draw_dashed_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 7,
    gap_len: int = 5,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    step = dash_len + gap_len
    while pos < dist:
        s = pos
        e = min(dist, pos + dash_len)
        p_a = (int(round(x1 + ux * s)), int(round(y1 + uy * s)))
        p_b = (int(round(x1 + ux * e)), int(round(y1 + uy * e)))
        cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)
        pos += step


def render_2d_court_map(
    mode: str,
    court_length_m: float,
    full_doubles_width_m: float,
    singles_width_m: float,
    player_positions_m: Dict[str, Optional[List[float]]],
    shuttle_trail_m: Optional[List[Tuple[float, float]]] = None,
    shuttle_curr_m: Optional[Tuple[float, float]] = None,
    width_px: int = 260,
    height_px: int = 440,
) -> np.ndarray:
    """Render a full-line 2D BWF badminton court map with player markers only."""
    canvas = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    canvas[:] = (22, 26, 30)

    pad_x = 24
    pad_y = 28
    draw_w = max(40, width_px - 2 * pad_x)
    draw_h = max(60, height_px - 2 * pad_y)

    def to_px(x_m: float, y_m: float) -> Tuple[int, int]:
        u = pad_x + (y_m / max(0.1, full_doubles_width_m)) * draw_w
        v = pad_y + (x_m / max(0.1, court_length_m)) * draw_h
        return int(round(u)), int(round(v))

    court_green = (85, 165, 25)
    line_color = (210, 226, 216)

    # 1. Court surface & outer boundary lines
    tl = to_px(0.0, 0.0)
    br = to_px(court_length_m, full_doubles_width_m)
    cv2.rectangle(canvas, tl, br, court_green, -1)
    cv2.rectangle(canvas, tl, br, line_color, 2)

    # 2. Left & right inner vertical lines (placed further inward from outer border like img 2)
    s_margin = max(0.0, (full_doubles_width_m - singles_width_m) * 0.5)
    left_x = to_px(0.0, s_margin)[0]
    right_x = to_px(0.0, full_doubles_width_m - s_margin)[0]

    min_side_gap_px = 14
    if left_x - tl[0] < min_side_gap_px:
        left_x = min(br[0] - min_side_gap_px, tl[0] + min_side_gap_px)
    if br[0] - right_x < min_side_gap_px:
        right_x = max(tl[0] + min_side_gap_px, br[0] - min_side_gap_px)

    is_singles = mode.strip().upper() == "SINGLES"
    side_thick = 2
    cv2.line(canvas, (left_x, tl[1]), (left_x, br[1]), line_color, side_thick, cv2.LINE_AA)
    cv2.line(canvas, (right_x, tl[1]), (right_x, br[1]), line_color, side_thick, cv2.LINE_AA)

    # 3. Net line at half length (white dashed line matching img 2)
    net_x = court_length_m * 0.5
    net_y = to_px(net_x, 0.0)[1]
    _draw_dashed_line(
        canvas,
        (tl[0], net_y),
        (br[0], net_y),
        line_color,
        thickness=2,
        dash_len=7,
        gap_len=5,
    )

    # 4. Short service lines (1.98m from net on each side)
    short_svc_offset = 1.98
    near_svc_x = min(court_length_m, net_x + short_svc_offset)
    far_svc_x = max(0.0, net_x - short_svc_offset)
    far_svc_y = to_px(far_svc_x, 0.0)[1]
    near_svc_y = to_px(near_svc_x, 0.0)[1]

    cv2.line(canvas, (tl[0], far_svc_y), (br[0], far_svc_y), line_color, 2, cv2.LINE_AA)
    cv2.line(canvas, (tl[0], near_svc_y), (br[0], near_svc_y), line_color, 2, cv2.LINE_AA)

    # 5. Long service lines for doubles (0.76m inside each baseline)
    long_svc_offset = 0.76
    far_long_x = min(far_svc_x, long_svc_offset)
    near_long_x = max(near_svc_x, court_length_m - long_svc_offset)
    far_long_y = to_px(far_long_x, 0.0)[1]
    near_long_y = to_px(near_long_x, 0.0)[1]

    cv2.line(canvas, (tl[0], far_long_y), (br[0], far_long_y), line_color, 2, cv2.LINE_AA)
    cv2.line(canvas, (tl[0], near_long_y), (br[0], near_long_y), line_color, 2, cv2.LINE_AA)

    # 6. Center service lines (from short service line to baseline on both halves)
    mid_x = to_px(0.0, full_doubles_width_m * 0.5)[0]
    cv2.line(canvas, (mid_x, tl[1]), (mid_x, far_svc_y), line_color, 2, cv2.LINE_AA)
    cv2.line(canvas, (mid_x, near_svc_y), (mid_x, br[1]), line_color, 2, cv2.LINE_AA)

    # 7. Player markers only (2 in SINGLES, 4 in DOUBLES — no shuttle marker/trail)
    palette = {
        "P1": (80, 220, 255),
        "P2": (255, 160, 70),
        "P3": (120, 255, 120),
        "P4": (255, 110, 190),
    }
    active_ids = ["P1", "P2"] if is_singles else ["P1", "P2", "P3", "P4"]

    for pid in active_ids:
        pos = player_positions_m.get(pid)
        if pos is None or len(pos) != 2:
            continue
        p_pt = to_px(float(pos[0]), float(pos[1]))
        dot_color = palette.get(pid, (255, 255, 255))
        cv2.circle(canvas, p_pt, 9, dot_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p_pt, 10, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            pid,
            (p_pt[0] + 11, p_pt[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"COURT MAP ({mode.upper()})",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )
    return canvas