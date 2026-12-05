# GeoCam: turning a fixed trail camera into a measuring instrument

Fixathon, Track 1 (Flox), Alternative A: *"Where exactly is that moose?"*

**Output:** for every detected animal, its map position (SWEREF 99 TM + lat/lon), its
distance from the camera, its estimated height (with a species-size check), a ±1σ position
uncertainty, and its heading and speed across frames. The demo shows the camera view side
by side with the orthophoto and live tracks.

---

## 1. What the track asks for, and what you decide yourselves

| Required by the brief | Your choice |
|---|---|
| Estimate the real-world position of a detected animal by linking the camera view to aerial or satellite imagery | Calibration method, detector, test site, how you validate |
| Keep manual calibration limited | How "limited" you go: we use **~8 clicks**, plus PnP so you need fewer |
| Deliver a working prototype or proof of concept, shown in a short video | Whether you use synthetic data (we use it only to check the code, never as results) |

**Scope decision:** we assume the ground in view is a plane (with a known-terrain stretch
option) and one fixed camera. Validation is real data: a phone on a tripod plus a team
member as the "animal". Real wildlife clips can go in the video as a qualitative extra, but
they cannot be scored without ground truth.

## 2. Method (and why)

1. **Calibration (baseline).** Click 8–12 landmark pairs between the camera frame and the
   orthophoto. Pick points **on the ground** (bases of fence posts and trees, path or road
   edges, the bottoms of rocks), spread from near to far and left to right. Fit two models:
   - a **ground-plane homography** (8 DOF, needs no camera model);
   - **PnP with known intrinsics** (6 DOF). Get the focal length from the camera's FOV.
     For a phone, look up the main-camera spec for the video mode you record in, or estimate
     it from H (about 4 % error in simulation). With the pose you can measure the animal's
     height and its distance from the camera, and you get a free sanity check: the recovered
     camera position and height must match reality.
2. **Detection.** MegaDetector v6 (PytorchWildlife, `pip install PytorchWildlife`) returns
   *animal / person / vehicle*. The *person* class detects the team member in validation runs.
3. **Ground-contact point.** Use the bottom-centre of the bounding box and project it to the
   map with H.
4. **Distance and size.** Ground distance is measured from the PnP camera position. Height
   comes from intersecting the ray through the top of the box with a vertical line standing
   on the foot point. It is then checked against species priors (moose, roe deer, red deer,
   boar, person) and flagged *ok / too_small / too_large*. A *too_small* flag usually means
   occlusion, a grazing posture, or a foot point that isn't on the ground.
5. **Uncertainty.** A ±3 px foot-point error is pushed through the Jacobian of the
   projection to get a per-detection σ in metres, drawn as a circle on the map. That σ grows
   with distance, and it is the honest thing to show the jury.
6. **Tracking.** A constant-velocity Kalman filter runs **in map metres**, with nearest-
   neighbour gating at 6 m. It outputs heading (degrees from north) and speed (m/s).
7. **Baseline to beat.** No map: distance comes from bbox height and an assumed animal
   height, direction from the camera's compass heading and the pixel column. This is the
   "just a camera" approach.

**Stretch goals, in order of value per hour:**
(a) Use a terrain model (Lantmäteriet Markhöjdmodell grid 1+, 1 m) and intersect the foot
ray with the DEM instead of a plane. This matters on slopes (see §5).
(b) Suggest landmark pairs automatically with LightGlue (Apache-2.0, ALIKED/DISK features;
avoid SuperPoint, whose weights are non-commercial) between the camera frame and an
orthophoto pre-warped with the current H. This is hard across a ground-to-aerial viewpoint
change, so treat it as "suggest pairs, a human confirms", not as zero-touch.
(c) Use RANSAC to reject bad clicks.

## 3. Data: verified status (4 Dec 2026)

| Need | Source | Status / action |
|---|---|---|
| Orthophoto < 1 m | **Lantmäteriet Ortofoto Nedladdning** (STAC API, SWEREF 99 TM GeoTIFF, 0.16–0.5 m) | Free as an EU "high-value dataset", but you need a Geotorget account, an order, and acceptance of the usage terms. **Order today:** approval time is unknown. |
| Quick visual check | Lantmäteriet *Min karta* (web viewer) | View only; don't build on it. |
| Fallback orthophoto | Any XYZ imagery in QGIS, exported as a PNG + world file in EPSG:3006 | Check the provider's terms yourself (not verified here). The code only needs *some* metric, georeferenced image. |
| Terrain (stretch) | Lantmäteriet Markhöjdmodell grid 1+ (1 m DTM) | Via Geotorget, same as above. |
| Sentinel-2 (Copernicus) | 10 m/px | Too coarse: a moose is about 0.2 px wide. Use it only for a context map. |
| Detector | MegaDetector v6 via PytorchWildlife | Weights download automatically. Run it on Nebius GPU or a laptop GPU; CPU is OK at a frame stride of 5–10. |
| Ground truth | Your own validation walk (below) | iNaturalist, GBIF and Movebank have no camera geometry, so they can't score position. |

QGIS workflow: load the GeoTIFF, crop about 150 × 150 m around the camera, then *Export →
Save as image* with "world file" ticked, CRS EPSG:3006. You get `ortho.png` + `ortho.pgw`.

## 4. Validation protocol (≈1.5 h on site)

1. **Pick a site** that has a clear orthophoto, ground features you can recognise from both
   views, mostly flat ground, and 60–80 m of open view (a park meadow, a sports field edge,
   a forest road).
2. **Camera:** phone on a tripod at about 1.5 m, landscape, video at a fixed zoom (1×, main
   lens). Measure the tripod height with a tape. Note the compass heading of the camera axis
   (phone compass, ±5°) and the camera's GPS position, averaged over 60 s.
3. **Landmarks:** grab one frame for clicking. Every landmark must also be visible in
   the orthophoto. Don't use objects that stick up (canopy tops, the tops of poles).
4. **Test stops: 10–15 points at 5–70 m**, held out from calibration. At each one the
   walker stands still for about 5 s. Log the truth in two ways:
   - **Ortho truth (primary):** stand on a feature you can identify in the orthophoto
     (a path junction, a post, a field-line corner). Accuracy is about 0.3–0.5 m.
   - **GPS truth (secondary):** phone GPS averaged over the stop. It is only good to
     **about 3–5 m**, which is about as large as the errors you're trying to measure, so
     report it separately (`truth_source` column).
   - Optional: a laser rangefinder or tape to the camera for distance-only truth.
5. **One continuous walk** along a known path (for example a straight path edge) at a
   steady pace, timed, to check heading and speed.

Then: `click_calib.py` → `evaluate.py` (error vs distance, error vs number of landmarks,
baseline comparison) → `run_pipeline.py` (demo video).

## 5. What to expect (SIMULATED, not real-world results)

`scripts/simulate.py` runs the real pipeline on a virtual camera. It assumes landmark click
noise of 2 px, 0.3 m of orthophoto error, and 3 px of bbox jitter, and it checks the code
and sets expectations. **These numbers must not be presented as measured accuracy.**

Median position error, camera at 1.5 m, 6 landmarks, flat ground:

| Distance | PnP | Homography | Baseline (size ±4 %) | Baseline (size ±15 %, animals) |
|---|---|---|---|---|
| 10 m | 0.4 m | 0.5 m | 0.8 m | 1.4 m |
| 30 m | 1.0 m | 1.2 m | 2.6 m | 4.4 m |
| 60 m | 4.6 m | 5.2 m | 6.6 m | 8.2 m |

What the simulation shows:

- Error grows about **quadratically with distance**, because the camera looks along the
  ground at a grazing angle. **Mounting height is the biggest lever:** a 4 m pole halves
  the error at 30–60 m compared with 1.5 m.
- **4 landmarks are fragile** (90th-percentile error at 30 m was about 13 m). With 5–8
  the 90th percentile drops to about 2.5–3 m, and beyond about 8 the gains are small.
  **Click 8.** Spreading landmarks from near to far matters more than how many you click.
- **Non-flat ground hurts.** Bumps of ±0.5 m roughly double the error at 30 m. That is
  the argument for the DEM stretch goal.
- Height is estimated to within about 0.1 m (median) up to 40 m. The camera position is
  recovered to within about 0.6 m. Heading error is about 3°, speed error about 0.06 m/s,
  and the remaining error is mainly calibration scale bias.

## 6. Reliability and real-world consequences

- **Road/rail warning.** The real question is usually *"is the animal within X m of the
  track, and is it moving towards it?"*, not its exact position. With σ of about 1 m at 30 m
  that question is answerable. At 60 m and beyond the uncertainty circle can span a whole
  verge, so the warning logic should use the σ (warn if P(inside the zone) > threshold)
  rather than the point estimate.
- **Failure modes:** an occluded or wrongly placed foot point (tall grass, snow, a head-down
  animal); a camera that gets knocked or drifts (re-check with the landmark reprojection);
  slopes; night IR frames (the detector works, but small far-away targets are often missed);
  and orthophotos that are a few years old (landmarks may have changed).
- **Not yet validated:** real animals, multiple animals crossing paths, winter scenes,
  trail-cam lenses with fisheye distortion (calibrate intrinsics with a checkerboard if
  needed).

## 7. Four parallel workstreams (24 h)

| Who | 0–4 h | 4–12 h | 12–20 h | 20–24 h |
|---|---|---|---|---|
| **A: Data & site** | Order the Lantmäteriet orthophoto and set up the QGIS fallback; choose a site | Record the validation set on site (with B) | Export truth CSVs; record extra clips (trail-cam footage if available) | Fix data issues |
| **B: Calibration & geometry** | Run `simulate.py`; understand PnP vs H | Click landmarks; LOO check; camera-position sanity check | Stretch: DEM intersection or LightGlue suggestions | Freeze the calibration |
| **C: Detection & tracking** | Install MegaDetector on GPU; test it on clips | Generate `dets.csv` for validation clips; tune conf/stride | Run `run_pipeline.py`; check the tracks | Render the final demo |
| **D: Evaluation & story** | Set up the eval notebook from `evaluate.py` | Baseline plumbing (compass, camera GPS) | Error vs distance, landmarks vs error, write the limitations | Cut the video and slides |

## 8. Video storyboard (≈3 min)

1. **Problem (20 s):** a trail-cam clip. "It sees a moose. Where *is* it?"
2. **Calibration (30 s):** a screen capture of clicking 8 pairs, then the recovered camera
   position landing on the actual tripod spot on the orthophoto.
3. **Live demo (60 s):** the side-by-side video, with boxes, distance and height labels on
   the left and the track, heading arrow and σ circle on the right.
4. **Evidence (45 s):** the error-vs-distance plot (ours vs baseline, real data) and the
   landmarks-needed curve. Say the numbers and the truth source out loud.
5. **Honesty and next steps (25 s):** the flat-ground assumption, the DEM, auto-matching,
   and what a road-warning threshold would need.

## Repo

```
geocam/geo.py       world files, SWEREF 99 TM/UTM <-> WGS84 (no pyproj needed)
geocam/calib.py     homography + PnP fit, LOO check, focal from H, camera pose
geocam/measure.py   foot point -> map, distance, height, sigma, size check, baseline
geocam/track.py     Kalman tracker in map metres (heading, speed)
scripts/click_calib.py        two-window landmark clicker -> calib.json
scripts/run_pipeline.py       video -> MegaDetector -> map -> tracks.csv + side-by-side demo.mp4
scripts/evaluate.py           real ground truth -> errors, baseline, landmarks-needed curve
scripts/simulate.py           SYNTHETIC expectations (results/sim_*.png)
scripts/make_synthetic_test.py  synthetic end-to-end test case (synth/)
```

Install: `pip install numpy opencv-python matplotlib PytorchWildlife`
(MegaDetector is only needed for `run_pipeline.py --detector megadetector`).
Note: MegaDetector v6's YOLOv10 weights are AGPL-3.0. That is fine for a hackathon, but
worth knowing before anything is commercialised.
