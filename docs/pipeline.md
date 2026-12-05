# The pipeline

One command takes the Flox clips through calibration, tracking and uncertainty to the
accuracy numbers the app shows:

```bash
uv run python scripts/pipeline.py              # everything, ~20 s
```

`scripts/pipeline.py` calls each track's own script in turn. After every stage it checks
that the expected files exist. It stops at the first stage that breaks and says which one,
and it writes a run log to `results/pipeline_run.json`.

## Stages

| Stage | Track | What it does | Script | Writes |
|---|---|---|---|---|
| `frames` | tracks | median day frame per camera (removes the animals); skipped if already there | `scripts/flox_frames.py` | `data/flox_frames/<cam>_background.jpg` |
| `lines` | geometry | snaps the traced trunks / tree line onto the frames | `scripts/trace_lines.py` | `calib/lines.json` |
| `lens` | geometry | plumb-line lens fit, shared by the three cameras | `scripts/lens_fit.py` | `calib/lens.json` |
| `pose` | geometry | tilt and roll; with landmarks the full pose and leave-one-out | `scripts/fit_pose.py` | `calib/<cam>.json` |
| `ruler` | geometry | deer as the ruler: camera height and ground tilt | `scripts/deer_ruler.py` | `calib/<cam>.json` |
| `boxes` | tracks | cleans the edge-model boxes (score, lens circle, night glare) | `scripts/clean_boxes.py` | `results/boxes_clean.csv`, `boxes_dropped.csv` |
| `tracks` | tracks | links boxes into tracks and maps them with `geo.py` | `scripts/build_tracks.py` | `results/tracks.csv` |
| `uncertainty` | tracks | 90% regions, per camera with that camera's fitted sigmas | `scripts/uncertainty.py` | `results/uncertainty/` |
| `accuracy` | geometry | headline numbers and an error budget by distance band | `scripts/accuracy.py` | `results/accuracy.json` |

Groups:
- `calibrate`: lines, lens, pose, ruler
- `track`: boxes, tracks, uncertainty
- `report`: accuracy
- `all` (the default): frames plus the three groups

## Options

```bash
uv run python scripts/pipeline.py --stages track report      # keep the calibration, redo tracks onwards
uv run python scripts/pipeline.py --stages lens pose ruler   # any list of stages, run in pipeline order
uv run python scripts/pipeline.py --calib /tmp/run/calib --results /tmp/run/results   # leave the committed files alone
uv run python scripts/pipeline.py -v                         # show each command and its last lines of output
```

| Option | Default | Meaning |
|---|---|---|
| `--stages` | `all` | stages or groups to run |
| `--data` | `data/flox_challenge_a_pixel_to_gps` | the Flox folder |
| `--calib` | `calib` | where calibration is read and written. A new folder starts with the committed hand-made inputs (rough lines, landmarks) and the committed calibration for stages you skip |
| `--results` | `results` | where results go |
| `--frames` | `data/flox_frames` | background frames |
| `--n_samples` | `200` | uncertainty: noisy runs per foot point |
| `--force` | off | rebuild cached frames |

## The shared contract

Every file between the tracks follows these rules (agreed at kick-off):
- pixels are in the 1920×1080 frame: `u = x·1920`, `v = y·1080` from the Flox box fractions;
- the foot point is the bottom-centre of the box (Flox: boxes include the legs);
- time = `frame_index / 2` s (60 frames at 2 frames per second);
- ground coordinates are metres east/north of the camera, SWEREF 99 TM (EPSG:3006) axes;
  `lat`/`lon` are WGS84;
- rows are keyed by `event_id` + `frame_index`.

## Who reads what

| File | Made by | Read by |
|---|---|---|
| `calib/rough_lines.json` | geometry (by hand) | `lines` stage |
| `calib/<cam>_landmarks.csv` | tracks (by hand, `tools/landmark_map.html` + `scripts/landmarks.py`) | `pose` stage |
| `calib/lens.json` | `lens` | `geo.py`, `uncertainty.py`, the app (`cx`, `cy`, `R`, `f`) |
| `calib/<cam>.json` | `pose`, `ruler` | `geo.py` |
| `geo.py` | geometry | `build_tracks.py`, `uncertainty.py`, the app |
| `results/boxes_clean.csv` | `boxes` | `tracks`, the app |
| `results/tracks.csv` | `tracks` | `uncertainty`, the app |
| `results/uncertainty/ellipses.geojson`, `summary.json` | `uncertainty` | the app |
| `results/accuracy.json` | `accuracy` | the app (accuracy panel), the video |
| `data/roads.geojson` | `scripts/fetch_roads.py` (committed) | the app (road alert) |

## What is in git and what is generated

- **Committed:** `calib/` (the calibration), `results/accuracy.json`, `results/tracks.csv`,
  `results/boxes_*.csv`, `data/roads.geojson`.
- **Generated, not in git:**
  - `results/uncertainty/` (the 90% regions);
  - `results/geometry/` (figures for the video);
  - `data/flox_frames/`.

  Run the pipeline after cloning to create them.
- **Never in git:** the Flox data itself (`data/flox_challenge_a_pixel_to_gps/`).

## Common workflows

- **After cloning:** `uv sync`, put the Flox data in `data/`, then
  `uv run python scripts/pipeline.py`.
- **New landmarks arrived:** save them as `calib/<cam>_landmarks.csv`, then
  `uv run python scripts/pipeline.py --stages pose ruler track report`.
- **Re-traced lines:** edit `calib/rough_lines.json` (or trace interactively, see
  [geometry.md](geometry.md)), then `uv run python scripts/pipeline.py --stages calibrate track report`.
- **Changed the tracker:** `uv run python scripts/pipeline.py --stages track report`.
- **Try something without touching the committed files:** add `--calib /tmp/x/calib --results /tmp/x/results`.

Then turn on **Developer details** (bottom of Explore) and press **↻ Reload** to pick up the new files.
