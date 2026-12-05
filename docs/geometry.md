# Geometry and calibration

Everything that turns a pixel into a place on the map. Code: `geometry/` (library), `geo.py`
(the interface everyone calls), `scripts/trace_lines.py`, `lens_fit.py`, `fit_pose.py`,
`deer_ruler.py`, `accuracy.py`. Results: `calib/` (committed) and `results/accuracy.json`.
Tests: `tests/test_geometry.py`.

## The problem

Flox gives each camera's phone-GPS position and a hand-set compass heading, and nothing else:
- the lens is a fisheye, so straight lines bend;
- mounting height, tilt and roll are unknown;
- the position is a few metres off, and the heading about 10°;
- there is no ground truth for where the animals were.

## The method, step by step

1. **Lens (shared by all three cameras).** Equidistant fisheye, `r = f·θ`, centred at
   (960, 540) as Flox confirmed. `f` is fitted with the *plumb-line* method. Pine trunks are
   straight and vertical, and the base of the far tree line is almost on the horizon. With the
   right `f` their pixels map to straight lines (great circles). All the vertical trunks in one
   camera must also point at the same vertical.

   ![fisheye vs straightened](img/undistort_field.jpg)

2. **Tilt and roll against gravity.** These come free with step 1: the common direction of
   the trunks, or the horizon, is "up" in camera coordinates.
3. **Deer as the ruler.** A deer is about the same size wherever it stands. For every box,
   the foot point gives a distance, and the box height then implies an animal height. With the
   right camera height and tilt, every box implies the same animal height. This gives the
   camera height and the tilt *against the ground the deer stand on*. The flat-ground mapping
   needs that ground tilt, and its difference from the gravity tilt is the ground slope.

   ![deer as ruler](img/deer_ruler_field.png)

4. **Landmarks (when B has clicked them).** Points seen both in the frame and on the aerial
   photo fix the heading and the GPS error. They also give the leave-one-out accuracy.
5. **Pixel → map.** The foot pixel becomes a viewing ray, the pose rotates it, and it hits the
   flat ground at the camera's height. The result is metres east/north of the camera in SWEREF
   99 TM, then lat/lon. Rays at or above the horizon return `nan`.

   ![distance rings in the frame](img/rings_field.jpg)

## Interface: `geo.py`

```python
import geo
geo.pixel_to_latlon(cam, u, v)        # -> (lat, lon); nan at/above the horizon or outside the lens circle
geo.camera_latlon(cam)                # fitted camera position
geo.pixel_to_ground(cam, u, v)        # -> (east_m, north_m) from the camera
geo.distance_m(cam, u, v); geo.bearing_deg(cam, u, v)
geo.latlon_to_pixel(cam, lat, lon)    # map -> frame (draw landmarks, roads, rings into the video)
geo.ground_to_pixel(cam, east_m, north_m)
geo.animal_height_m(cam, u, v_top, v_foot)   # size check for one box
geo.horizon_pixels(cam)               # the horizon line in the frame
geo.camera_pose(cam)                  # height, tilt, roll, heading, f, method, 1-sigma, fitted?
geo.is_fitted(cam)
```
- **Inputs:** `cam` is the device serial, e.g. `"EDGE-001-000068"`. Pixels are in the
  1920×1080 frame. Scalars or numpy arrays both work.
- **Where the calibration comes from:** `geo.py` reads `calib/`, or the folder in the
  `GEO_CALIB_DIR` environment variable. It re-reads the files when they change.
- **No calibration file:** a camera without `calib/<camera>.json` falls back to its recorded
  position and heading, with a height of 2 m and a tilt of 10°. `geo.is_fitted(cam)` is then
  `False`.
- **Loading it from other code:** B's scripts and C's app load it by path (`--geo geo.py`).

## Commands

| Step | Command | Writes |
|---|---|---|
| 1. Trace lines: `vertical` trunks and the `horizon` (base of the far tree line). Rough clicks snap onto the trunk centre or the tree-line edge | `uv run python scripts/trace_lines.py --camera <cam>` (interactive window) or `--rough calib/rough_lines.json` | `calib/lines.json`, `results/geometry/lines_<cam>.jpg` |
| 2. Lens: scans f, fits f, drops bad lines, also reports f + k1 | `uv run python scripts/lens_fit.py` | `calib/lens.json`, `results/geometry/lens_report.json`, `lens_fscan.png`, `undistort_<cam>.jpg` |
| 3. Pose: with ≥ 4 landmarks the full pose plus leave-one-out; without them, tilt and roll from the lines | `uv run python scripts/fit_pose.py --camera <cam> [--landmarks calib/<cam>_landmarks.csv] [--refine_lens]` | `calib/<cam>.json`, `results/geometry/<cam>_pose.json`, `<cam>_overlay.jpg` |
| 4. Deer as the ruler. `--apply` writes the chosen fit: B (height and tilt from the deer) when its tilt is well determined, else C (height held at 2 m) | `uv run python scripts/deer_ruler.py --camera <cam> --apply` | `calib/<cam>.json`, `results/geometry/<cam>_ruler.json/png` |
| 5. Accuracy: flat numbers for the app and the video, plus an error budget by distance band | `uv run python scripts/accuracy.py` | `results/accuracy.json`, `results/geometry/error_budget.json` |

`scripts/pipeline.py --stages calibrate report` runs steps 1–5 for all three cameras.

Useful options:
- `trace_lines.py`: keys in the interactive window are `v` (trunk), `b` (snowy, bright trunk),
  `h` (horizon), `s` (straight line), `r` (no snapping), `u` (undo), `q` (save).
- `lens_fit.py`:
  - `--free f k1` fits the distortion term as well;
  - `--fixed_fov 110` is the fallback, with no fit;
  - `--max_snap_rms 2` sets how noisy a traced line may be.
- `fit_pose.py`:
  - `--fix height=2.1` holds a value;
  - `--free heading tilt roll ...` chooses what to fit;
  - `--pos_bound 15` allows more GPS correction (e.g. under the forest canopy);
  - `--refine_lens` also fits f and saves it to `lens.json`. Then refit the other cameras.
- `deer_ruler.py`:
  - `--animal_height 0.9` is the typical box height in metres. Camera height scales with it;
  - `--use A|B|C` forces a fit.

## Adding landmarks

Landmarks CSV (made by B with `tools/landmark_map.html` + `scripts/landmarks.py`):
`calib/<camera>_landmarks.csv` with columns `name,u,v,lat,lon`.
- **Optional `kind` column:** `ground` (the default), or `far` for a distant point where only
  the bearing counts, such as a gap in the far tree line.
- **Optional `z` column:** height above the ground in metres.
- **Where to click:** the ground contact (trunk base, post base, field corner).

```bash
uv run python scripts/fit_pose.py --camera EDGE-001-000068 --landmarks calib/EDGE-001-000068_landmarks.csv
uv run python scripts/deer_ruler.py --camera EDGE-001-000068      # no --apply: compare deer vs landmarks
uv run python scripts/accuracy.py                                 # now includes leave-one-out by band
```
The pipeline picks up `calib/<camera>_landmarks.csv` automatically. With landmarks, the deer
ruler only reports and no longer overwrites the pose.

## Current calibration (5 Dec 2026, before landmarks)

| | Field 068 | Forest 013 | Forest 067 |
|---|---|---|---|
| Lens (shared) | f = 822 ± 11 px from 8 lines, 1.8 px RMS: 112° across the visible circle (Flox: 110°), 134° across the frame width | | |
| Tilt from horizon / trunks (gravity) | 14.3° | 6.7° | 5.7° (2 trunks) |
| Tilt from the deer (ground) | **12.2° ± 0.1** | **19.6° ± 0.5** | **18.8° ± 3.0** |
| Height from the deer | **2.11 m ± 0.07** | **1.41 m ± 0.09** | 2.0 m (held: too few deer) |
| Deer-size spread | 5% (194 boxes) | 13% (90) | 18% (29) |
| Heading, position | recorded (90°, phone GPS) | recorded | recorded |

What the numbers say:
- **The lens.** Flox's 110° fits the visible circle, not the frame width. With f = 1000 px
  (110° across the width) the far tree line fits 2.4× worse (1.9 vs 0.8 px RMS); the tree line
  alone gives f = 818 ± 5. f + k1 fits slightly better (f 1073, k1 −0.17). It agrees at the
  edges but differs by up to ~5° near the centre, so let landmarks decide
  (`fit_pose.py --refine_lens`).

  ![which f](img/lens_fscan.png)

- **The field camera** is 2.1 m high, inside Flox's 1.8–2.4 m, from the deer alone. The deer
  put the ground plane 2.0° below the far tree-line base, so the field rises slightly towards
  the trees (or the tree-line base is not exactly the field edge). We map on the deer's plane,
  because that is where the deer are.
- **The forest cameras** both sit on a slope. The trunks (gravity) and the deer (ground)
  differ by 12.9° (013) and 13.1° (067). The two cameras are 36 m apart and both face south.
- **The scale assumption.** The deer give the camera height relative to the animal height,
  `h ∝ H_animal`. We use 0.9 m (the box includes the head; a mix of head-up and grazing). At
  0.75 m the field camera would be 1.76 m high; at 1.05 m it would be 2.47 m.

Predicted 90% error, field camera (`results/accuracy.json`). This is a Monte Carlo over
what is still unknown; there is no ground truth:

| distance | 0–10 m | 10–25 m | 25–50 m | 50–100 m |
|---|---|---|---|---|
| range (how far from the camera) | 1.0 m | 4.0 m | 13 m | 65 m |
| map position (+ heading ±10°, GPS ±3 m) | 6.8 m | 8.3 m | 17 m | 77 m |

- **Range error:** mostly the animal-height assumption (±15%).
- **Map error:** mostly the hand-set heading and the phone GPS.
- **Next step:** landmarks remove both.

## Checks (there is no ground truth)

1. **Two independent tilts:** the horizon and trunks against the deer (with landmarks: the
   landmarks against the deer). The two forest cameras do not overlap (Flox), so there is no
   shared-tree check.
2. **Size vs. distance:** with the fitted pose, every deer box implies the same animal height
   (spread in %). A trend with distance means the tilt is wrong.
3. **Leave-one-out** landmark error by distance band (once landmarks exist).
4. **Horizon check:** the traced tree line against the computed horizon
   (`068_treeline_vs_horizon_deg` in `accuracy.json`).
5. **Plausible motion:** deer speeds in the tracks (checked in `tests/test_pipeline.py`).

## Known limits

- **Flat ground.** This is wrong on the forest slopes: the ground-relative tilt from the deer
  absorbs the slope near the deer, not further away. Optional next step: Lantmäteriet's 1 m
  elevation model.
- **Heading and position are the recorded values** until landmarks are fitted.
- **One distortion term** (`k1 = 0`) is assumed. f + k1 is reported in
  `results/geometry/lens_report.json`.
- **The lines were traced by eye** on the median day frames. Anyone can re-trace them
  (`trace_lines.py`), and the lens fit drops noisy lines.
