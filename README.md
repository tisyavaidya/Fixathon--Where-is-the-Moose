# Fixathon: Where Exactly Is That Moose?

Track 1 (Flox), Alternative A. We turn an ordinary trail camera into a measuring
instrument. From one photo we put the animal on an aerial map and report its distance,
size and direction of travel. No model training: a pretrained detector plus geometry.

**Data:** the Flox edge-camera challenge clips (main), with the Amsterdam Water Supply Dunes camera-trap pilots as backup (Camtrap DP, Zenodo
[10671148](https://zenodo.org/records/10671148), CC BY 4.0), with free Dutch aerial photos
from PDOK Luchtfoto (CC BY 4.0).

## Main dataset: Flox edge cameras (Sättra Gård)

This is the organisers' own challenge data (`flox_challenge_a_pixel_to_gps`, 5 MB, kept out of
git; put it in `data/`): 20 clips from 3 cameras, each with the camera's GPS position and
compass heading, plus per-frame boxes from the Flox edge model.

**What makes it hard:**
- The lens is a fisheye.
- Mounting height, tilt and field of view are unknown.
- Position and heading were set by hand (a few metres and about 10° off).
- There is no animal ground truth.

**Our approach:** a lens model first, then the camera pose, then every box onto the map.
- **Lens:** equidistant fisheye, r = f·θ. Its focal length comes from lines that are straight
  in reality (trunks, the far tree line) - the plumb-line method. One lens serves all three
  cameras. Fallback: a fixed field of view (`scripts/lens_fit.py --fixed_fov 110`).
- **Pose:** tilt and roll from vertical trunks / the horizon, height (and the tilt against the
  ground) from the deer themselves, and - once landmarks exist - heading and a few metres of
  position correction from 6–10 ground landmarks. Recorded heading and GPS are soft limits.
  See [Geometry and calibration](#geometry-and-calibration).
- **Contract:**
  - pixels are in the 1920×1080 frame;
  - the foot point is the bottom-centre of the box;
  - time = frame_index / 2 s;
  - ground coordinates are metres east/north of the camera in SWEREF 99 TM (EPSG:3006);
  - rows are keyed by `event_id` + `frame_index`.

**Setup** with [uv](https://docs.astral.sh/uv/) (dependencies in `pyproject.toml`, pinned in `uv.lock`):
```
uv sync                      # creates .venv with everything (python 3.11+; .python-version asks for 3.14)
uv run pytest                # synthetic geometry checks
uv run python geo.py         # current calibration of the three cameras
```
Prefix the commands below with `uv run` (e.g. `uv run python scripts/lens_fit.py`), or
`source .venv/bin/activate` once. Without uv: `pip install -r requirements.txt`.

**Run everything, test everything:**
```
uv run python scripts/pipeline.py                        # frames -> calibration -> tracks -> uncertainty -> accuracy (~20 s)
uv run python scripts/pipeline.py --stages track report  # keep the committed calibration, redo tracks onwards
uv run pytest                                            # unit tests + end-to-end pipeline test (~20 s)
```
`scripts/pipeline.py` calls each team member's script in turn and checks every handoff file. It
stops at the first stage that breaks, and writes `results/pipeline_run.json`. Use `--calib DIR
--results DIR` for a run that leaves the committed files alone. `tests/test_pipeline.py` does
exactly that in a temp folder, then checks the contracts between stages: lens/camera JSON →
`geo.py` → tracks (mapped with the same geometry, time = frame/2, pixels in frame) →
uncertainty regions → `accuracy.json`. It also checks that a missing handoff fails loudly. It
is skipped when the Flox data is not in `data/`.
```
# 1. clean day frame per camera (median over day clips removes the animals)
python scripts/flox_frames.py --data data/flox_challenge_a_pixel_to_gps --out data/flox_frames

# 2-4. geometry: lens, pose, deer ruler, accuracy (details in "Geometry and calibration" below)
python scripts/trace_lines.py --rough calib/rough_lines.json --out calib/lines.json
python scripts/lens_fit.py
for c in EDGE-001-000068 EDGE-001-000013 EDGE-001-000067; do
  python scripts/fit_pose.py --camera $c          # add --landmarks calib/$c_landmarks.csv when B has them
  python scripts/deer_ruler.py --camera $c --apply
done
python scripts/accuracy.py

# 5. app
uv run streamlit run app/app.py -- --results results
```
In code: `from geo import pixel_to_latlon; pixel_to_latlon("EDGE-001-000068", u, v)`.

**Box cleaning** in `flox_measure.py` drops:
- scores under 0.5;
- foot points outside the lens circle;
- above-horizon feet;
- small boxes that never move in night clips (lens glare).

Boxes are linked into tracks with optimal matching and a 3 m gate per 0.5 s. Short tracks are dropped.

**Checks** (there is no ground truth; every check is reported by distance band, <10, 10–25, 25–50 and >50 m):
1. **Two independent tilts:** the horizon / trunks against the deer (and, with landmarks,
   landmarks against the deer). The two forest cameras do not overlap (Flox), so there is no
   shared-tree check.
2. **Size vs. distance:** with the fitted pose every deer box implies the same animal height
   (spread in %). A trend with distance means the tilt is wrong.
3. **Leave-one-out** landmark error (once landmarks exist).
4. **Plausible motion:** the share of tracks with median speed between 0 and 2.5 m/s.

`tests/stand_in_geo.py` (B's branch) is a stand-in `pixel_to_latlon` so the chain ran before
the geometry existed; `geo.py` replaces it. Its numbers are not results.

**What to expect, from a simulated fisheye camera at about 1.1 m with 8 landmarks and 3 px noise:**
- Points 3–40 m away land within about 1.5 m (median).
- Deer about 60 m out in the field carry roughly ±13 m.
- The plumb-line fit recovered the focal length within 6–9%.
- So report by band, show σ on the map, and use the forest clips for the precise examples.

## Landmarks and tracks

Day frames and aerial views, landmark pairs, cleaning the edge-model boxes, linking them into
tracks, and uncertainty regions. Hands `calib/<camera>_landmarks.csv` to the geometry work and
`results/tracks.csv` to the app. Uses the contract above.

```
uv sync      # or: pip install -r requirements.txt
# put flox_challenge_a_pixel_to_gps/ in data/ (kept out of git)

# 1. day frames: median over each camera's day clips (removes the animals)
python scripts/flox_frames.py --data data/flox_challenge_a_pixel_to_gps --out data/flox_frames

# 2. aerial views (needs internet; check Esri licence before using it in the video)
python scripts/fetch_esri.py --lat 59.412076 --lon 17.466778 --half 120 --out data/ortho_068

# 3. landmarks: pick ground points on the satellite map, download the CSV,
#    then click the same points in the frame
open tools/landmark_map.html
python scripts/landmarks.py --frame data/flox_frames/EDGE-001-000068_background.jpg \
    --map_points EDGE-001-000068_map_points.csv --out calib/EDGE-001-000068_landmarks.csv

# 4. clean boxes -> results/boxes_clean.csv (+ boxes_dropped.csv with the reason)
python scripts/clean_boxes.py --data data/flox_challenge_a_pixel_to_gps --out results

# 5. tracks -> results/tracks.csv (pixels; add --geo for metres, speed and heading)
python scripts/build_tracks.py --boxes results/boxes_clean.csv --out results/tracks.csv
python scripts/build_tracks.py --boxes results/boxes_clean.csv --data data/flox_challenge_a_pixel_to_gps \
    --geo geo.py --out results/tracks.csv

# 6. uncertainty regions, 200 noisy runs per foot point -> results/uncertainty/ellipses.geojson
python scripts/uncertainty.py --tracks results/tracks.csv --data data/flox_challenge_a_pixel_to_gps \
    --geo geo.py --lens calib/lens.json --out results/uncertainty
```
`--geo` is the geometry team's `geo.py`. It must define `pixel_to_latlon(camera, u, v) -> (lat, lon)`
and may define `camera_latlon(camera)` for the fitted camera position. Until it exists,
`tests/stand_in_geo.py` let steps 5 and 6 run for testing; `geo.py` now exists, so use it. It uses Flox's lens and height answers
below; tilt is still a guess. Never report numbers made with it.

### Camera facts from Flox
- **Field of view:** 110°. The lens fit shows it spans the visible circle, not the 1920 px width:
  f = 822 px, not 1000 (see [Geometry and calibration](#geometry-and-calibration)).
- **Mounting height:** 6–8 ft, about 1.8–2.4 m.
- **Position:** set with a phone / Google Maps, so expect a few metres of error.
- **Black border:** the camera's shell, not the lens circle.
- **Boxes:** drawn on the device, so not every frame has one, but they cover the animals precisely.
  That makes the bottom edge a good foot point.
- **No overlap between cameras.** No two cameras see the same ground, so no cross-camera check is possible.

### How it works
- **Cleaning:** boxes are dropped for a score under 0.5, for a foot point outside the fisheye image
  circle, or as night glare. Night clips are detected from the sun's height at the camera
  (below −6°), because the infrared frames are tinted and colour saturation misses them.
- **Glare:** a still box at night is only flagged (`static`) unless it is tiny (under 30 px).
  We checked by eye: still night boxes 40–70 px tall are real deer standing still, one with eyeshine.
- **Tracking:**
  - optimal one-to-one matching (Hungarian) per clip, on the predicted foot point;
  - gates of max(60 px, 2.5 × box height) per 0.5 s, plus 3 m per 0.5 s on the ground when `--geo` is given;
  - boxes arrive only every 3–4 frames, so the gates scale with the time gap;
  - tracks shorter than 3 boxes are dropped;
  - speed and heading come from positions smoothed over 3 boxes.
- **Uncertainty:** errors of ±3 px on the foot, ±5° heading, ±10% height (6–8 ft) and ±2° tilt are
  added around any `pixel_to_latlon`. All are adjustable. The 90% region uses percentiles along and across the viewing ray,
  not a covariance ellipse, because near the horizon the spread along the ray is heavy-tailed.

### Results on the real clips
- 517 of 534 boxes are kept. 17 are dropped for scores under 0.5, all from camera 067.
- Night clips: 4 of 8 for 013 and 4 of 6 for 067, matching Flox's README.
- 37 tracks in pixels. The six-deer clip gives 7: 4 full-length, and one deer split by a gap.
- **Tilt decides the far-field error.** These numbers use the stand-in camera (Flox's lens and
  height, guessed tilt), with the 90% region half-width along the viewing ray:

  | tilt uncertainty | 0–10 m | 10–25 m | 25–50 m |
  |---|---|---|---|
  | ±2° | ±2.3 m | ±6.0 m | ±48 m (78% open-ended) |
  | ±1° | ±1.6 m | ±3.3 m | ±16 m |
  | ±0.5° | ±1.4 m | ±2.5 m | ±8.5 m |

  Across the ray it is about ±1–4 m. The field deer stand about 20–46 m away, so the camera fit has
  to pin tilt to about 1° or better. The tree line works as a horizon reference.

### Credits
Clips, camera positions and boxes: Flox. Satellite imagery for picking landmarks: Esri World Imagery.

## Geometry and calibration

Everything that turns a pixel into a place: `geometry/` (library), `geo.py` (the interface),
`scripts/` (fits), `calib/` (results, committed), `tests/test_geometry.py` (synthetic checks).

### Interface (`geo.py`, loaded by B's scripts and C's app)
```python
import geo
geo.pixel_to_latlon(cam, u, v)        # -> (lat, lon); nan at/above the horizon or outside the lens circle
geo.camera_latlon(cam)                # fitted camera position
geo.pixel_to_ground(cam, u, v)        # -> (east_m, north_m) from the camera; also distance_m, bearing_deg
geo.latlon_to_pixel(cam, lat, lon)    # map -> frame (draw landmarks, roads, rings into the video)
geo.animal_height_m(cam, u, v_top, v_foot)   # size check for one box
geo.camera_pose(cam)                  # height, tilt, roll, heading, f, method, 1-sigma, fitted?
```
Scalars or numpy arrays. Re-reads `calib/` when the files change. A camera without
`calib/<camera>.json` falls back to the recorded position/heading, 2 m, 10° (`geo.is_fitted`).

### Steps
| Step | Command | Writes |
|---|---|---|
| 1. Trace lines (trunks = `vertical`, far tree-line base = `horizon`). Rough clicks snap onto the dark trunk centre / tree-line edge | `python scripts/trace_lines.py --camera <cam>` (interactive) or `--rough calib/rough_lines.json` | `calib/lines.json` |
| 2. Lens (plumb line): scans f, fits f, drops bad lines, also reports f + k1 | `python scripts/lens_fit.py` | `calib/lens.json`, `results/geometry/lens_fscan.png`, `undistort_<cam>.jpg` |
| 3. Pose: with ≥ 4 landmarks the full pose (height, tilt, roll, heading, position) + leave-one-out; without, tilt + roll from the lines | `python scripts/fit_pose.py --camera <cam> [--landmarks calib/<cam>_landmarks.csv] [--refine_lens]` | `calib/<cam>.json`, `results/geometry/<cam>_pose.json`, `<cam>_overlay.jpg` |
| 4. Deer as the ruler: height (and tilt against the ground) from the boxes | `python scripts/deer_ruler.py --camera <cam> --apply` | `calib/<cam>.json`, `<cam>_ruler.json/png` |
| 5. Accuracy: flat numbers for the app and the video, error budget by distance band | `python scripts/accuracy.py` | `results/accuracy.json`, `results/geometry/error_budget.json` |
| Tests | `uv run pytest` (or `python tests/test_geometry.py`) | |

Landmarks CSV (B): `name,u,v,lat,lon` plus optional `kind` (`ground`, or `far` for a distant
point whose bearing only counts, e.g. a gap in the far tree line) and `z` (m above ground).
Click the ground contact. After adding landmarks: `fit_pose.py --landmarks ...` first, then
`deer_ruler.py` (no `--apply`) to compare the two methods, then `accuracy.py`.

### Current calibration (5 Dec, before landmarks)
| | Field 068 | Forest 013 | Forest 067 |
|---|---|---|---|
| Lens (shared) | f = 822 ± 11 px, 8 lines, 1.8 px RMS: 112° across the visible circle (Flox: 110°), 134° across the frame width | | |
| Tilt from horizon / trunks (gravity) | 14.3° | 6.7° | 5.7° (2 trunks) |
| Tilt from the deer (ground) | **12.2° ± 0.1** | **19.6° ± 0.5** | **18.8° ± 3.0** |
| Height from the deer | **2.11 m ± 0.07** | **1.41 m ± 0.09** | 2.0 m (held: too few deer) |
| Deer-size spread | 5% (194 boxes) | 13% (90) | 18% (29) |
| Heading, position | recorded (90°, phone GPS) | recorded | recorded |

What the numbers say:
- **The lens:** Flox's 110° fits the visible circle, not the frame width. With f = 1000 px
  (110° across the width) the far tree line fits 2.4× worse (1.9 vs 0.8 px RMS); the tree
  line alone gives f = 818 ± 5. f + k1 fits slightly better (f 1073, k1 −0.17). It agrees at the edges but
  differs by up to ~5° near the centre: refit with landmarks (`fit_pose.py --refine_lens`).
- **The field camera:** 2.1 m high, inside Flox's 1.8–2.4 m, from the deer alone. The deer put
  the ground plane 2.0° below the far tree-line base (28 px at the centre): the field rises
  slightly towards the trees, or the tree-line base is not exactly the field edge. We map on
  the deer's plane, because that is where the deer are.
- **The forest cameras:** both sit on a slope. The trunks (gravity) and the deer (ground)
  differ by 12.9° (013) and 13.1° (067). The two cameras are 36 m apart and both face south.
  The flat-ground map uses the ground-relative tilt.
- **The scale assumption:** the deer give height relative to the animal: h ∝ H_animal. We use
  0.9 m (box incl. head, mixed head-up/grazing). At 0.75 m the field camera is 1.76 m; at
  1.05 m it is 2.47 m.

Predicted 90% error, field camera (`results/accuracy.json`, Monte Carlo over the remaining
uncertainty; no ground truth):

| distance | 0–10 m | 10–25 m | 25–50 m | 50–100 m |
|---|---|---|---|---|
| range (how far from the camera) | 1.0 m | 4.0 m | 13 m | 65 m |
| map position (+ heading ±10°, GPS ±3 m) | 6.8 m | 8.3 m | 17 m | 77 m |

The animal-height assumption (±15%) dominates the range error. The hand-set heading and phone
GPS dominate the map error. Landmarks remove both: that is the next step (B's
`calib/<cam>_landmarks.csv` → `fit_pose.py --landmarks`).

## App (Flox clips)
```
uv sync                                # or: pip install -r requirements.txt
# put flox_challenge_a_pixel_to_gps/ in data/ (kept out of git)
uv run python scripts/fetch_roads.py         # optional: data/roads.geojson is in the repo (© OpenStreetMap contributors, ODbL); this refreshes it
uv run python app/app.py               # opens the Streamlit app in the browser
```
Pick the camera and clip at the top. The player below runs in the browser (`app/player.html`), so playback is smooth:
- **Left:** the clip frame with the edge-model boxes, foot points, short foot trails and labels with the distance.
  Between the edge model's boxes (it boxes about every 4th frame) the box is drawn dashed, interpolated.
- **Right:** the aerial map (Dusk, Aerial or Streets), with
  - the camera pin;
  - the viewshed: the image circle projected onto the ground, shaded by range (10, 25 and 50 m);
  - deer gliding along their tracks, with heading arrows, trails and their 90 % regions;
  - roads, and a road alert when a deer is within 50 m of a road and heading towards it.
- **Timeline:** play, step, speed (0.5–4×) and one lane per deer track; drag to scrub. Keys: space, ← and →.
- **Road alert and deterrent:** for every deer the app finds the nearest OpenStreetMap road (metres, in SWEREF 99 TM)
  and the part of the deer's speed that points at it. **Alert** (red): within 50 m and approaching at ≥ 0.2 m/s.
  **Deterrent** (amber, simulated): walking towards a road (≥ 0.1 m/s) within 75 m, the camera plays a synthesised
  deer alarm bark (at most every 4 s per deer), with sound waves from the camera; mute with "Alarm sound".
- **Below:** deer in view, nearest, fastest, road alerts, and a card per deer (distance, band, speed, heading,
  90 % range, road). Hover a card to highlight that deer in the frame and on the map. Then the accuracy panel.

**Guess the deer** (switch at the top, `app/game.html`): a spinning globe flies down to Sättra Gård. Each of 5 rounds
shows a real frame with one deer spotlighted; click the aerial map where you think it stands, then see where the
model puts it, how far off you were and your points (1000 × e^(−error / 12 m)). The answers are the model's
positions, not surveyed ground truth. Needs internet (MapLibre GL, Esri imagery, fonts).
To judge distance: rings every 10 m labelled along the camera's view line, a scale bar, and a measuring tape from the
camera to the mouse. Each deer has a name and teases you in a speech bubble; a hint (−150) tells its distance band;
close guesses in a row earn a streak bonus; spot-on guesses get confetti. Sounds can be muted (🔊).

**Deer life** (`app/deerlife.html`, data from `FloxApp.deer_profiles()`): every tracked deer, with real numbers from
its track (distance walked, speed, closest approach to the camera and to a road, time standing still) and a made-up
personality to go with them.
- **Deer Dating:** swipe through profile cards. A match shows a chat and the deer's route on the aerial map.
- **Deer Strava:** each track as an activity, with a route map, pace, kudos and leaderboards. Speeds over 50 km/h are
  flagged automatically as geometry errors (stand-in lens model near the horizon), not deer.
- **The Sättra Times:** a spinning tabloid front page for any deer, with its last known GPS position. Can be downloaded
  as a PNG for slides.

The app reads the other tracks' files when they exist and says what is still missing:

| From | File |
|---|---|
| Geometry | `geo.py` with `pixel_to_latlon(camera, u, v)` (optional `camera_latlon`), and `calib/lens.json` (`cx`, `cy`, `R`, `f`) |
| Geometry | `results/accuracy.json` |
| Tracks | `results/boxes_clean.csv`, `results/tracks.csv` |
| Tracks | `results/uncertainty/ellipses.geojson` and `results/uncertainty/summary.json` |

The app loads the real `geo.py` and `calib/` (see Geometry and calibration). Without them it falls back to
`tests/stand_in_geo.py` and shows a STAND-IN banner; numbers from the stand-in are not results.
Press **Reload teammates' files** in the sidebar after a push.
The video plan and slides are in [docs/storyboard.md](docs/storyboard.md).
The old dunes app is `app/app_dunes.py`.

**Credits:** clips, camera positions and boxes: Flox. Aerial imagery: Esri World Imagery. Roads: © OpenStreetMap contributors (ODbL).

## Backup dataset: Amsterdam dunes. Facts from the data paper that shape the method
- **Camera height is known:** 30 cm (pilots 1–2); 30, 40 or 50 cm (pilot 3). Use it.
  It enables the 2-landmark calibration.
- **Cameras this low look along the ground.** Position error grows fast with distance, so
  trust the near field (roughly < 15 m) and show the uncertainty circle (σ) on the map.
- **Lens:** Snyper Commander regular is 52°, Wilsus Tradenda wide is 100°. **Use the 52° cameras.**
  The wide lens has strong distortion, which breaks the flat-ground projection.
- **The deployment GPS is only good to a few metres.** The calibration therefore solves for
  the camera position and reports how far it is from the GPS record. That's a useful sanity
  number for the video.
- **There is no ground truth for animal positions.** Accuracy is measured on clicked
  landmarks left out of the calibration (leave-one-out), plus a size check against known
  species heights.

## Backup pipeline (Amsterdam dunes)
```
uv sync      # or: pip install -r requirements.txt

# 1. Pick cameras (B)
python scripts/camera_summary.py --package data/pilot2

# 2. Aerial photo around each camera (You), from PDOK, about 8 cm/px, UTM 31N
python scripts/fetch_pdok.py --package data/pilot2 --deployment <deploymentID> --half 40 --out data/ortho_<cam>

# 3. Detect (B): expert boxes from observations.csv if the package has them, else MegaDetector
python -m megadetector.detection.run_detector_batch MDV5A data/pilot2/media data/detections.json

# 4. Calibrate (You): click 6–8 GROUND landmarks in both views (path edges, post bases, bush bases)
python scripts/click_calib.py --frame <one image of the camera> --ortho data/ortho_<cam>.png \
    --world data/ortho_<cam>.pgw --hfov 52 --out calib/<cam>.json

# 5. Measure + validate (B + You): writes results/<cam>/animals.csv, accuracy.csv, summary.json
python scripts/dunes_measure.py --package data/pilot2 --deployment <deploymentID> \
    --calib calib/<cam>.json --ortho data/ortho_<cam> --boxes expert   # or: --boxes md --md_json data/detections.json

# 6. App (C)
streamlit run app/app_dunes.py -- --results results
```

**Shared contract:** `image_id` = `mediaID` from media.csv. Pixels are in the original image
size. Ground coordinates are `east_m` / `north_m` in metres from the camera in UTM 31N
(`lat` / `lon` also included).

### Validation (team plan step 5, strongest first)
1. **Paired cameras:** each site has a 52° and a 100° camera side by side. Measure both, then
   ```
   python scripts/tune_k1.py --image <a 100° frame> --hfov 100      # pick the k1 where edges look straight
   python scripts/dunes_measure.py ... --deployment <cam100> --hfov 100 --k1 <k1> --out results/<cam100>
   python scripts/paired_check.py --a results/<cam52> --b results/<cam100> --max_dt 2
   ```
   This matches sightings by species and a timestamp within 2 s, using only images with one
   animal each (ambiguous images are skipped, never matched by distance). It reports the gap
   between the two dots by distance band. The gap combines both cameras' errors.
2. **Leave-one-out** landmark error, by distance band (0–5, 5–10, 10–15, >15 m). Written automatically to `summary.json`.
3. **Size check** against HEAD-UP heights (a box includes the head), plus a sanity check that dots land on the ground.

### Calibration models (`--model`, compared automatically in accuracy.csv)
| model | needs | idea |
|---|---|---|
| `known` (default) | camera height + lens angle, ≥2 landmarks | Fits heading, tilt and roll, plus a small correction to the camera position. **2 landmarks** answer the brief's "limited manual calibration". |
| `known_fixedpos` | same | The plan's stretch version, which trusts the GPS position exactly. It's reported alongside for comparison. On the mock, with GPS 1.4 m off, the 2-landmark error was 1.78 m against 0.66 m for `known`. |
| `pnp` | lens angle, ≥4 landmarks | Full camera pose. Also estimates camera height and position, which we check against the deployment record. |
| `homography` | ≥4 landmarks | The plan's baseline, with no camera model. |

### Outputs
- `animals.csv`: per box: species, foot point, `east_m` / `north_m`, lat/lon, distance,
  height, `sigma_m` (1σ position uncertainty from ±3 px foot-point error), `size_check`,
  and `reliable` (below the horizon and σ < 2 m). It also has burst `heading_deg` and
  `speed_mps`, taken from the first to the last frame of a burst.
- `accuracy.csv`: leave-one-out error per landmark and method, plus errors for every
  2-landmark calibration.
- `summary.json`: the headline numbers for the video.

## Tested how
`tests/make_mock_camtrap.py` builds a **mock** package (a camera at 30 cm with a 52° lens,
a walking fox, a fake aerial photo, the GPS record 1.4 m off, plus a paired 100° camera with k1 = −0.25). On that mock:
- leave-one-out error was 0.24 m, and 2-landmark error 0.45 m;
- the GPS offset was recovered to within about 0.1 m;
- burst headings were within 6°;
- the paired-camera gap was 0.69 m over 8 sightings.

These are code checks, not results. Only real-data numbers go in the video.

Not yet run on the real dataset: `fetch_pdok.py` (it needs internet) and the Streamlit UI
(the data helpers in `geocam/appdata.py` were tested, the UI itself was not).

## Other material
- `docs/geocam-design-notes.md`: original design notes, the simulation study and reliability notes
- `docs/sim/`: SIMULATED error-vs-distance plots (expectations only)
- `docs/WILDTRACK.md`: a backup evaluation with real ground truth (ETH Zürich pedestrians + SWISSIMAGE)

## Credits
Data: Evans, Zilber & Kissling (2024), *Data in Brief* 54:110544, CC BY 4.0 ·
Aerial photos: Beeldmateriaal Nederland / PDOK, CC BY 4.0 · Detector: MegaDetector (Microsoft / Dan Morris et al.)
