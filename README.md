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
- **Lens:** equidistant fisheye, r = f·θ. Its focal length comes from points clicked along
  things that are straight in reality (trunks, tree line, field edges) - the plumb-line
  method. One lens serves all three cameras. If the fit fails, fall back to a fixed
  field of view (`--fixed_fov 150` or `180`).
- **Pose:** height, tilt, roll, heading, plus a few metres of position correction, fitted
  from 6–10 ground landmarks. The recorded heading and GPS position are only soft limits.
- **Contract:**
  - pixels are in the 1920×1080 frame;
  - the foot point is the bottom-centre of the box;
  - time = frame_index / 2 s;
  - ground coordinates are metres east/north of the camera in SWEREF 99 TM (EPSG:3006);
  - rows are keyed by `event_id` + `frame_index`.
```
# 1. clean day frame per camera (median over day clips removes the animals)
python scripts/flox_frames.py --data data/flox_challenge_a_pixel_to_gps --out data/flox_frames

# 2. lens: click straight lines, fit, and save a fisheye-vs-undistorted image for the video
python scripts/click_lines.py --frames data/flox_frames/*_background.jpg --out calib/lines.json
python scripts/lens_fit.py --lines calib/lines.json --out calib/lens.json --preview data/flox_frames/EDGE-001-000068_background.jpg

# 3. landmarks: calib/<camera>_landmarks.csv with columns name,u,v,lat,lon
#    (pixel from the day frame, lat/lon from the aerial photo; or click_calib.py --fisheye on an ortho)

# 4. pose + every box on the map + tracks + checks
python scripts/flox_measure.py --data data/flox_challenge_a_pixel_to_gps --camera EDGE-001-000068 \
    --landmarks calib/EDGE-001-000068_landmarks.csv --lens calib/lens.json --out results/EDGE-001-000068

# 5. two cameras, same trees (forest): trunk bases clicked in both 000013 (a) and 000067 (b)
python scripts/two_camera_check.py --trees calib/shared_trees.csv \
    --calib_a results/EDGE-001-000013/calib_fitted.json --calib_b results/EDGE-001-000067/calib_fitted.json

# 6. app
streamlit run app/app.py -- --results results
```
In code: `from geocam.flox import pixel_to_latlon; pixel_to_latlon("EDGE-001-000068", u, v)`.

**Box cleaning** in `flox_measure.py` drops:
- scores under 0.5;
- foot points outside the lens circle;
- above-horizon feet;
- small boxes that never move in night clips (lens glare).

Boxes are linked into tracks with optimal matching and a 3 m gate per 0.5 s. Short tracks are dropped.

**Checks** (there is no ground truth; every check is reported by distance band, <10, 10–25, 25–50 and >50 m):
1. **Two cameras, same trees:** gap between the two cameras' map points. Pick trunks close to
   000013: 000067 stands about 36 m behind it, so it sees them from far away and dominates
   the gap.
2. **Size vs. distance:** the distance from the feet compared with the distance from the box's
   angular height (roe deer about 1 m with head up). A ratio near 1 means consistent.
3. **Leave-one-out** landmark error.
4. **Plausible motion:** the share of tracks with median speed between 0 and 2.5 m/s.

`tests/flox_mock_calib.py` builds a stand-in calibration (landmarks CSV, lens, forest pair) so
the whole chain runs on the real clips before anyone clicks. Its numbers are not results.

**What to expect, from a simulated fisheye camera at about 1.1 m with 8 landmarks and 3 px noise:**
- Points 3–40 m away land within about 1.5 m (median).
- Deer about 60 m out in the field carry roughly ±13 m.
- The plumb-line fit recovered the focal length within 6–9%.
- So report by band, show σ on the map, and use the forest clips for the precise examples.

## Landmarks, clean boxes, tracks, uncertainty

These steps need no geometry, except the last two, which plug into whatever
`pixel_to_latlon(camera, u, v)` the geometry produces.
```
# 1. day frames per camera (median over day clips removes the animals)
python scripts/flox_frames.py --data data/flox_challenge_a_pixel_to_gps --out data/flox_frames

# 2. landmarks: pick ground points on the aerial photo in the browser, download the CSV,
#    then click the same points in the frame
open tools/landmark_map.html
python scripts/landmarks.py --frame data/flox_frames/EDGE-001-000068_background.jpg \
    --map_points EDGE-001-000068_map_points.csv --out calib/EDGE-001-000068_landmarks.csv

# 3. clean boxes -> results/boxes_clean.csv (+ boxes_dropped.csv with the reason)
python scripts/clean_boxes.py --data data/flox_challenge_a_pixel_to_gps --out results

# 4. tracks -> results/tracks.csv (pixels now; add --geo once pixel_to_latlon exists)
python scripts/build_tracks.py --boxes results/boxes_clean.csv --out results/tracks.csv
python scripts/build_tracks.py --boxes results/boxes_clean.csv --data data/flox_challenge_a_pixel_to_gps \
    --geo geo.py --out results/tracks.csv

# 5. uncertainty regions (200 runs per foot point) -> results/uncertainty/ellipses.geojson
python scripts/uncertainty.py --tracks results/tracks.csv --data data/flox_challenge_a_pixel_to_gps \
    --geo geo.py --lens calib/lens.json --out results/uncertainty
```
`--geo` takes a `geo.py` with `pixel_to_latlon(camera, u, v)`, or a folder of fitted fisheye calibrations.

**Findings so far, on the real clips:**
- **Cleaning:** 517 of 534 boxes are kept. 17 are dropped for scores under 0.5, all from camera 067.
- **Night clips:** found from the sun's height (below −6°). This matches the README: 4 of 8 clips
  for 013 and 4 of 6 for 067. Colour saturation does not work, because the IR frames are tinted.
- **Still boxes at night are mostly real deer.** Checked by eye in clips d7a09811 and c3cd4edf:
  one shows eyeshine, the other a full body. So still boxes are only flagged (`static`), and a box
  is dropped as glare only if it is also tiny (under 30 px).
- **Tracks:** 37 tracks over 20 clips.
  - The six-deer clip (2ac6d215) gives 7 tracks: 4 full-length, and one deer split by a gap.
  - Boxes arrive only every 3–4 frames, so the gates scale with the time gap.
- **Tilt decides the far-field error** (stand-in calibration, 90% region along the viewing ray):
  - With ±2° tilt uncertainty, every deer beyond 25 m has an open-ended region.
  - With ±0.5°, it is about ±4 m at 10–25 m and ±18 m at 25–50 m.
  - So the pose fit has to pin tilt to about half a degree (tree line as horizon, or the deer-as-ruler fit).

The amsterdam-dunes pipeline below remains as a backup.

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

## Pipeline 
```
pip install -r requirements.txt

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
streamlit run app/app.py -- --results results
```

**Shared contract:** `image_id` = `mediaID` from media.csv. Pixels are in the original image
size. Ground coordinates are `east_m` / `north_m` in metres from the camera in UTM 31N
(`lat` / `lon` also included).

### Validation (strongest first)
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
| `known_fixedpos` | same | Trusts the GPS position exactly. It's reported alongside for comparison. On the mock, with GPS 1.4 m off, the 2-landmark error was 1.78 m against 0.66 m for `known`. |
| `pnp` | lens angle, ≥4 landmarks | Full camera pose. Also estimates camera height and position, which we check against the deployment record. |
| `homography` | ≥4 landmarks | Simple baseline, with no camera model. |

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
