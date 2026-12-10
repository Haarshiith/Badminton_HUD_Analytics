# Technical & Mathematical Guide: Badminton Match Analytics Pipeline

This guide documents the end-to-end methodology, computer vision algorithms, geometric transformations, and mathematical formulas implemented across the 4-phase badminton analytics system.

---

## 1. BWF Court Geometry & Coordinate System

All spatial telemetry is mapped onto a standardized 2D ground plane ($z = 0$) defined by Badminton World Federation (BWF) court dimensions:

* **Total Court Length ($L$):** $13.40\text{ m}$ ($x \in [0.0, 13.40]$)
* **Net Position ($x_{\text{net}}$):** $6.70\text{ m}$ (exact midpoint along $x$)
* **Doubles Court Width ($W_{\text{doubles}}$):** $6.10\text{ m}$ ($y \in [0.0, 6.10]$)
* **Singles Court Width ($W_{\text{singles}}$):** $5.18\text{ m}$ (inset by $0.46\text{ m}$ on each sideline: $y \in [0.46, 5.64]$)
* **Short Service Lines:** $1.98\text{ m}$ from the net ($x = 4.72\text{ m}$ and $x = 8.68\text{ m}$)
* **Doubles Long Service Line:** $0.76\text{ m}$ inside each baseline ($x = 0.76\text{ m}$ and $x = 12.64\text{ m}$)

### Reference Calibration Points (6-Point Layout)

| Point Index | Physical Court Intersection | World Coordinates $(x_m, y_m)$ |
| :---: | :--- | :---: |
| **1** | Far-left outer doubles corner | $(0.0,\ 0.0)$ |
| **2** | Far-right outer doubles corner | $(0.0,\ 6.1)$ |
| **3** | Near-right outer doubles corner | $(13.4,\ 6.1)$ |
| **4** | Near-left outer doubles corner | $(13.4,\ 0.0)$ |
| **5** | Left outer sideline at net line | $(6.7,\ 0.0)$ |
| **6** | Right outer sideline at net line | $(6.7,\ 6.1)$ |

---

## 2. Phase 1A: Planar Homography Transformation

Because broadcast spider-cam footage views the court from an elevated perspective angle, pixel distances are non-uniform across the frame. We relate image coordinates $(u, v)$ to real-world court coordinates $(x_m, y_m)$ via a $3 \times 3$ planar homography matrix $\mathbf{H}$:

$$
\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix}
=
\mathbf{H}_{\text{px}\to\text{m}}
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\qquad
\mathbf{H}_{\text{px}\to\text{m}} =
\begin{bmatrix}
h_{11} & h_{12} & h_{13} \\
h_{21} & h_{22} & h_{23} \\
h_{31} & h_{32} & h_{33}
\end{bmatrix}
$$

After homogeneous normalization, the real-world court position in meters is:

$$
x_m = \frac{x'}{w'}, \qquad y_m = \frac{y'}{w'}
$$

* **Estimation Method:** Given $N \ge 4$ point correspondences ($N = 6$ points spanning the far baseline, net line, and near baseline), OpenCV computes $\mathbf{H}_{\text{px}\to\text{m}}$ via Direct Linear Transformation (DLT) / least-squares optimization (`cv2.findHomography`), and stores its inverse $\mathbf{H}_{\text{m}\to\text{px}} = \mathbf{H}_{\text{px}\to\text{m}}^{-1}$ to project court lines back onto the video for visual verification.

---

## 3. Phase 1B: Court-Masked Rally Segmentation

To separate active rallies from dead-ball pauses without triggering on crowd movement or broadcast banners:

1. **Court Region-of-Interest (ROI) Mask:** The court boundary expanded by a $1.5\text{ m}$ margin ($x \in [-1.5, 14.9]$, $y \in [-1.5, 7.6]$) is projected into image space via $\mathbf{H}_{\text{m}\to\text{px}}$ to create a binary polygon mask $M_{\text{court}}(u, v) \in \{0, 255\}$.
2. **Frame-Difference Motion Energy:** On grayscale Gaussian-blurred frames $I_t$ sampled every $s$ frames, absolute frame difference is thresholded ($\tau = 18$) and masked:
   $$
   D_t(u, v) = \mathbb{I}\big(|I_t(u, v) - I_{t-s}(u, v)| > 18\big) \cdot \mathbb{I}\big(M_{\text{court}}(u, v) > 0\big)
   $$
   $$
   E_t = \frac{\sum_{u,v} D_t(u,v)}{\sum_{u,v} \mathbb{I}(M_{\text{court}}(u,v) > 0)} \times 100\%
   $$
3. **Interval Grouping & Merging:** Frames exceeding the activity percentile threshold are grouped into continuous intervals, bridging brief low-motion moments using `max_gap_duration_s`. Each rally window stores `game_id` and `game_reset` flags to govern cumulative distance resets.

---

## 4. Phase 2: Player Tracking, Side Stabilization & Distance Calculations

### 4.1 Model & Foot-Point Ground Projection

1. **Object Detection Model:** We use `ultralytics` **YOLOv8n** (`models/detectors/yolov8n.pt`, filtering `class 0: person`) with CUDA acceleration to detect player bounding boxes $(u_1, v_1, u_2, v_2)$.
2. **Ground Contact Anchor:** Because the homography maps the ground plane ($z = 0$), each player's location is anchored at the bottom-center of their bounding box (between their feet):
   $$
   (u_{\text{foot}}, v_{\text{foot}}) = \left(\frac{u_1 + u_2}{2},\ v_2\right)
   $$
3. **Court Filtering & Initial ID Assignment:** Projected points $(x_m, y_m)$ within $1.2\text{ m}$ of the court perimeter are retained (top $K=2$ for `SINGLES`, $K=4$ for `DOUBLES`). Consecutive frames match positions in court meters via greedy Euclidean nearest-neighbor assignment gated by a maximum single-frame jump of $3.5\text{ m}$.

### 4.2 Half-Court Side Stabilization & Gap Interpolation

During fast net exchanges, players moving close to the net can temporarily swap IDs or experience brief detection dropouts. In `shot_engine.py`, `_stabilize_players_by_side` refines tracks per rally in a mode-aware way (`DOUBLES` uses `P1`, `P3` on the bottom/near half and `P2`, `P4` on the top/far half; `SINGLES` restricts active IDs to `P1` on the bottom/near half and `P2` on the top/far half, zeroing `P3` and `P4`):

* **Side-Aware Cost Assignment:** Each detection at frame $i$ is assigned to a player ID minimizing Euclidean distance from the last known position plus a half-court side penalty when a candidate falls on the opposite side of $x_{\text{net}} = 6.70\text{ m}$.
* **Linear Gap Interpolation:** Unobserved frames between valid detections for a player ID are linearly interpolated across time so players do not disappear from the 2D court map during short occlusions.

### 4.3 Active Rally vs. Game/Set Cumulative Distance

For player $p$ with court coordinates $\mathbf{r}_{p,t} = (x_{p,t}, y_{p,t})$ at frame $t$, the single-frame displacement is:

$$
\Delta d_{p,t} = \|\mathbf{r}_{p,t} - \mathbf{r}_{p,t-1}\|_2 = \sqrt{(x_{p,t} - x_{p,t-1})^2 + (y_{p,t} - y_{p,t-1})^2}
$$

To filter standing jitter and tracking glitches, step displacement is gated by $\Delta d_{\min} = 0.03\text{ m}$ and $\Delta d_{\max} = 1.50\text{ m}$:

$$
\delta_{p,t} =
\begin{cases}
\Delta d_{p,t}, & \text{if } 0.03 \le \Delta d_{p,t} \le 1.50 \\
0, & \text{otherwise}
\end{cases}
$$

* **Active Rally Distance ($D^{\text{rally}}_{p}(t)$):** Accumulated from rally start frame $t_0$ to current frame $t$, and reset between rallies:
  $$
  D^{\text{rally}}_{p}(t) = \sum_{k = t_0 + 1}^{t} \delta_{p,k}
  $$
* **Game/Set Cumulative Distance ($D^{\text{game}}_{p}$):** Sums rally distances across rallies $r \in \text{Game } g$, resetting only when `game_reset = True`:
  $$
  D^{\text{game}}_{p} = \sum_{r \in \text{Game } g} D^{\text{rally}}_{p, r}
  $$

---

## 5. Phase 3: Shuttle Speed, Contact-Based Shot Counting & Classification

### 5.1 Shuttle Trajectory & Instantaneous Speed ($\text{km/h}$)

1. **Candidate Extraction & Gap Interpolation:** High-contrast small motion contours ($2 \le \text{area} \le 140\text{ px}^2$) inside the court region are projected to $(x_{s,t}, y_{s,t})$. Short missing spans ($\le 12$ frames) are linearly interpolated while recording `interp_flags[t]` so non-observed frames are distinguished from raw detections.
2. **Speed Conversion & Smoothing:** Given video frame rate $f_{\text{fps}}$ ($\Delta t = 1 / f_{\text{fps}}$), raw frame-to-frame speed in $\text{km/h}$ is:
   $$
   v_{\text{raw}, t} = \frac{\sqrt{(x_{s,t} - x_{s,t-1})^2 + (y_{s,t} - y_{s,t-1})^2}}{\Delta t} \times 3.6
   $$
   Values above $420.0\text{ km/h}$ are rejected, and a 3-frame moving average smooths frame noise:
   $$
   v_t = \frac{1}{3}\left(v_{\text{raw}, t-1} + v_{\text{raw}, t} + v_{\text{raw}, t+1}\right)
   $$
3. **HUD Speed Metrics:**
   * **Latest Shot Speed:** $v_{t_{\text{last}}}$, the shuttle speed at the most recent detected contact frame $t_{\text{last}}$.
   * **Peak Rally Speed:** $\max_{t_0 \le k \le t} v_k$, the maximum smoothed speed reached up to frame $t$ in the rally.

### 5.2 Contact-Gated Shot Detection

A shot is registered at frame $i$ only when:
1. **Raw Shuttle Observation:** `raw_pts[i] is not None` (not an interpolated point).
2. **Active Motion:** $v_i \ge 20.0\text{ km/h}$.
3. **Player Proximity:** At least one tracked player is within $1.35\text{ m}$ of the shuttle:
   $$
   \min_{p} \|\mathbf{r}_{s,i} - \mathbf{r}_{p,i}\|_2 \le 1.35\text{ m}
   $$
4. **Post-Contact Surge / Rebound & Refractory Gap:** Either post-contact speed increases ($\max(v_{i+1..i+3}) - \max(v_{i-2..i-1}) \ge 15.0\text{ km/h}$ with post-speed $\ge 30.0\text{ km/h}$) or $v_i$ is a local speed peak ($\ge 35.0\text{ km/h}$) with outward displacement $\ge 0.25\text{ m}$, separated from the prior shot by at least `min_shot_gap_frames` ($16$ frames).

### 5.3 Heuristic Shot Classification

Each detected hit is classified from shot index, distance from net $d_{\text{net}} = |x_{s,i} - 6.70|$, speed $v_i$, and post-contact displacement $(\Delta x_{\text{out}}, \Delta y_{\text{out}})$:

| Shot Type | Kinematic & Spatial Rule |
| :--- | :--- |
| **Serve** | First shot of the rally (`shot_index == 0`) |
| **Net Shot** | Close to net ($d_{\text{net}} \le 1.40\text{ m}$) with controlled pace ($v_i < 70.0\text{ km/h}$) |
| **Smash** | High-velocity attack ($v_i \ge 120.0\text{ km/h}$) struck away from the net ($d_{\text{net}} > 1.40\text{ m}$) |
| **Drive** | Fast, flat mid-court exchange ($75.0 \le v_i < 120.0\text{ km/h}$ and $|\Delta x_{\text{out}}| \ge 0.8 |\Delta y_{\text{out}}|$) |
| **Drop** | Soft placement ($v_i < 75.0\text{ km/h}$) with short forward travel ($\|\Delta \mathbf{r}_{\text{out}}\|_2 < 3.50\text{ m}$) |
| **Clear** | Deep back-court trajectory or direction reversal ($\Delta x_{\text{in}} \cdot \Delta x_{\text{out}} < 0$) with $v_i \ge 60.0\text{ km/h}$ |
| **Lift** | Defensive upward/deep recovery stroke with $v_i < 60.0\text{ km/h}$ |

---

## 6. Phase 4: 2D Court Map & Broadcast HUD Compositing

### 6.1 2D Court Map Coordinate Mapping

The 2D court map renders a top-down view of dimensions $(W_{\text{px}}, H_{\text{px}})$ with padding $(p_x, p_y)$. Real-world coordinates $(x_m, y_m)$ map to canvas pixels $(u_{\text{map}}, v_{\text{map}})$ via:

$$
u_{\text{map}} = p_x + \left(\frac{y_m}{6.10}\right)(W_{\text{px}} - 2p_x),
\qquad
v_{\text{map}} = p_y + \left(\frac{x_m}{13.40}\right)(H_{\text{px}} - 2p_y)
$$

* In `SINGLES` mode, singles sidelines ($y = 0.46\text{ m}$ and $y = 5.64\text{ m}$) are highlighted and 2 player markers (`P1`–`P2`) are drawn.
* In `DOUBLES` mode, outer doubles boundaries ($y = 0.0\text{ m}$ and $y = 6.10\text{ m}$) are active and 4 player markers (`P1`–`P4`) are drawn.

### 6.2 HUD Overlay Composition

Each frame is composited with translucent dark cards (`hud_renderer.py`):
* **Top-Left Card:** Mode, game index, rally state (`IN RALLY` / `BETWEEN RALLIES`), and stacked lines for `PT`, `No of Shots`, and `Type of Shot`.
* **Top-Right Split Cards:** Separate side-by-side cards for `LATEST SPEED` (`km/h`) and `PEAK SPEED` (`km/h`).
* **Bottom-Left Card:** `DISTANCE COVERED` per player with color-coded dots (`P1`–`P4` or `P1`–`P2`) showing rally distance and game total distance (`m`).
* **Bottom-Right Card:** Live 2D BWF `COURT MAP` displaying player positions on the court.