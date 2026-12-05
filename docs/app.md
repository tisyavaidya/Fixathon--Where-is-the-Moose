# App (Flox clips)

![the app](img/app.jpg)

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

**Track log** (`app/deerlife.html`, data from `FloxApp.deer_profiles()`): every tracked deer as a record: camera, date, day or
night, a short summary, eight measurements from its track (distance walked, duration, average and top speed in m/s, distance
from the camera, nearest road, time standing still, road alerts), the route and the frame. Four records to a page (‹ › or ← →),
a camera filter, and rankings (fastest, longest, most stationary, closest to camera or road, data flags); clicking a row opens
that record. Top speeds over 14 m/s are flagged as geometry errors (stand-in lens model near the horizon), not deer.

**How much to trust the dots** (`app/accuracy.html`, below the player, always open): one card per camera with how
high and tilted it is, how many deer measured it, and a bar per distance band for how far a map dot can be from the
real spot 9 times out of 10 (`results/accuracy.json`, plus the typical shaded-region size from
`results/uncertainty/summary.json` on hover). Each camera has its own colour (teal, terracotta, violet, fixed by
serial number and checked for colour-blind separation); box cleaning and file sources sit in "Data sources".

**Heat map** (switch at the top, `extras/path_map.py`): every day clip of the selected camera on one aerial map: each
track as a line coloured by clip, a glow where mapped foot points pile up (HeatMap), the 50 m viewshed and the camera;
layers can be switched off top right. "Night clips too" adds the infrared clips; **⬇ Map** downloads it as HTML.

**⬇ Export** (top row, right): the current clip as GeoJSON, every clip as a zip of GeoJSON files
(`extras/export_geojson.py`), and the map of every day path of the selected camera as HTML (`extras/path_map.py`).

The app reads the other tracks' files when they exist and says what is still missing:

| From | File |
|---|---|
| Geometry | `geo.py` with `pixel_to_latlon(camera, u, v)` (optional `camera_latlon`), and `calib/lens.json` (`cx`, `cy`, `R`, `f`) |
| Geometry | `results/accuracy.json` |
| Tracks | `results/boxes_clean.csv`, `results/tracks.csv` |
| Tracks | `results/uncertainty/ellipses.geojson` and `results/uncertainty/summary.json` |

The app loads the real `geo.py` and `calib/` (see [geometry.md](geometry.md)). Without them it falls back to
`tests/stand_in_geo.py` and shows a STAND-IN banner; numbers from the stand-in are not results.
After a push, press **↻ Reload** (top right). "Data sources" under the accuracy card says which files each number comes from.
The video plan and slides are in [storyboard.md](storyboard.md).
The old dunes app is `app/app_dunes.py`.

**Credits:** clips, camera positions and boxes: Flox. Aerial imagery: Esri World Imagery. Roads: © OpenStreetMap contributors (ODbL).
