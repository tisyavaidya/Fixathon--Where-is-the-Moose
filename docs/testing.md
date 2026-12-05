# Testing

```bash
uv run pytest            # everything: 17 tests, ~20 s
uv run pytest -v         # one line per test
```

There are two test files. Neither writes to the committed `calib/` or `results/`.

## `tests/test_geometry.py`: unit tests on synthetic data (~2 s)

Each test builds a camera with a **known** lens and pose, makes noisy observations from it,
and checks that the fit gets the truth back. They need no data, so they always run.

| Test | Checks |
|---|---|
| `test_lens_roundtrip` | pixel → ray → pixel is exact; f from a field of view |
| `test_camera_roundtrip_and_conventions` | the camera looks the right way (east is east, right of centre is south for an east-facing camera), sky gives `nan`, ground ↔ pixel and lat/lon ↔ pixel round trips |
| `test_pose_fit_recovers_truth` | 8 landmarks with 2 px noise recover height (±0.15 m), tilt (±0.7°), heading (±1.5°), GPS offset (±1 m); leave-one-out under 0.6 m near the camera |
| `test_far_bearing_landmarks_fix_heading` | 2 near landmarks plus 2 far tree-line bearings fix the heading within 1° |
| `test_plumb_line_recovers_focal_length` | traced trunks recover f within 2%, plus each camera's tilt and roll; f + k1 must report a larger uncertainty |
| `test_deer_ruler_recovers_height` | 150 deer boxes recover the camera height within 6% (tilt known), or within 15% with the tilt fitted too |

## `tests/test_pipeline.py`: end-to-end on the real clips (~15 s)

It runs `scripts/pipeline.py` on the Flox data in a temporary folder, then checks every
handoff between the tracks. **It is skipped when the Flox data is not in
`data/flox_challenge_a_pixel_to_gps/`.**

| Test | Checks |
|---|---|
| `test_every_stage_ran` | all nine stages ran, in order |
| `test_lens_contract` | `lens.json` has `f`, `k1`, `cx`, `cy`, `R`; f between 780 and 870 px; centre (960, 540) |
| `test_cameras_calibrated_and_reproducible` | every camera is fitted; the run reproduces the committed calibration within 0.05; the field camera is 1.8–2.4 m high |
| `test_geo_interface` | `geo.py` loaded by path (like the app): sky and housing give `nan`, a near pixel lands under 10 m away and east of the camera, map → pixel round trip, arrays work |
| `test_boxes_contract` | over 400 boxes kept, from all three cameras |
| `test_tracks_contract` | the columns the app needs; `t_s = frame_index / 2`; pixels inside the frame; event ids exist; over 90% mapped; distances equal what `geo.py` gives |
| `test_tracks_are_plausible` | median speed under 2.5 m/s; the field deer are 15–70 m out |
| `test_uncertainty_contract` | closed lon/lat polygons near Sättra Gård; all three cameras; fitted tilt sigma used; regions grow with distance |
| `test_accuracy_contract` | the keys the app reads; the file is flat; error grows with distance |
| `test_missing_handoff_stops_the_run` | running `tracks` without cleaned boxes fails and names the stage |
| `test_missing_data_is_reported` | a wrong data folder gives "Flox data not found" |

## Running a subset

```bash
uv run pytest tests/test_geometry.py               # fast, no data needed
uv run pytest tests/test_pipeline.py -v            # end-to-end only
uv run pytest -k tracks                            # tests whose name contains "tracks"
uv run python tests/test_geometry.py               # without pytest
```

## Checking the app

The app has no automated test yet. To check that it starts and renders without errors:

```bash
uv run python - <<'EOF'
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app/app.py", default_timeout=240); at.run()
print("exceptions:", [e.value for e in at.exception], "errors:", [e.value for e in at.error])
EOF
```
Both lists should be empty. Then open the app (`uv run python app/app.py`) and check:
- there is no yellow STAND-IN banner;
- the field clip shows distances on the deer;
- the map shows the 90% regions.

## Adding a test

- **Geometry maths:** add a synthetic test to `tests/test_geometry.py`. Build the truth with
  `truth_camera()`, observe, fit, and compare.
- **A new stage or file between tracks:** add the stage to `scripts/pipeline.py`, then add a
  contract test to `tests/test_pipeline.py` that reads the file from the `run` fixture. The
  pipeline runs once per test session, so new checks add almost no time.
