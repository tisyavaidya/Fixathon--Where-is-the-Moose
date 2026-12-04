# Fixathon: Where Exactly Is That Moose? Landmarks and tracks

This branch holds the landmarks and tracks part of the project, on Flox's edge-camera
clips from Sättra Gård. It covers day frames and aerial views, landmark pairs, cleaning
the edge-model boxes, linking them into tracks, and uncertainty regions. It hands
`calib/<camera>_landmarks.csv` to the geometry work and `results/tracks.csv` to the app.

**Contract:**
- pixels are in the 1920×1080 frame (u = x·1920, v = y·1080);
- the foot point is the bottom-centre of the box;
- time = frame_index / 2 s;
- ground coordinates are metres east/north of the camera in SWEREF 99 TM (EPSG:3006);
- rows are keyed by `event_id` + `frame_index`.

```
pip install -r requirements.txt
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
`tests/stand_in_geo.py` lets steps 5 and 6 run for testing. It uses Flox's lens and height answers
below; tilt is still a guess. Never report numbers made with it.

## Camera facts from Flox
- **Field of view:** 110°. Taken across the 1920 px width with an equidistant fisheye, that is f ≈ 1000 px.
- **Mounting height:** 6–8 ft, about 1.8–2.4 m.
- **Position:** set with a phone / Google Maps, so expect a few metres of error.
- **Black border:** the camera's shell, not the lens circle.
- **Boxes:** drawn on the device, so not every frame has one, but they cover the animals precisely.
  That makes the bottom edge a good foot point.
- **No overlap between cameras.** No two cameras see the same ground, so no cross-camera check is possible.

## How it works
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

## Results on the real clips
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

## Credits
Clips, camera positions and boxes: Flox. Satellite imagery for picking landmarks: Esri World Imagery.
