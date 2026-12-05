# Fixathon: Where Exactly Is That Moose?

Track 1 (Flox), Alternative A. We turn an ordinary trail camera into a measuring
instrument. From one photo we put the animal on an aerial map and report its distance,
size and direction of travel. No model training: a pretrained detector plus geometry.

**Main data:** Flox's edge-camera clips from Sättra Gård (`flox_challenge_a_pixel_to_gps`, 20 clips, three cameras).
**Backup data:** Amsterdam Water Supply Dunes camera-trap pilots (Camtrap DP, Zenodo
[10671148](https://zenodo.org/records/10671148), CC BY 4.0), with free Dutch aerial photos
from PDOK Luchtfoto (CC BY 4.0). The pipeline below is for this backup.

## App (Flox clips)
```
pip install -r requirements.txt
# put flox_challenge_a_pixel_to_gps/ in data/ (kept out of git)
python scripts/fetch_roads.py          # optional: data/roads.geojson is in the repo (© OpenStreetMap contributors, ODbL); this refreshes it
python app/app.py                      # opens the Streamlit app in the browser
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

Until `geo.py` exists, the app uses `tests/stand_in_geo.py` and shows a STAND-IN banner. Its numbers are not results.
Press **Reload teammates' files** in the sidebar after a push.
The video plan and slides are in [docs/storyboard.md](docs/storyboard.md).
The old dunes app is `app/app_dunes.py`.

**Credits:** clips, camera positions and boxes: Flox. Aerial imagery: Esri World Imagery. Roads: © OpenStreetMap contributors (ODbL).

## Facts from the data paper that shape the method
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
