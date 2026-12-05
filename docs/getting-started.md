# Getting started

From a fresh clone to the app on your screen in five minutes.

## 1. Install uv

The project uses [uv](https://docs.astral.sh/uv/) for Python and its packages.

```bash
brew install uv                                     # macOS
# or: curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. Get the code and the packages

```bash
git clone https://github.com/tisyavaidya/Fixathon--Where-is-the-Moose.git
cd Fixathon--Where-is-the-Moose
uv sync
```

`uv sync` creates `.venv/` with everything from `pyproject.toml`, pinned by `uv.lock`.
- **Python version:** it fetches Python 3.14 if needed (`.python-version`). Any Python 3.11+
  works: `uv sync --python 3.12`.
- **Without uv:** `python -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
  use `.venv/bin/python` wherever these docs say `uv run python`.

## 3. Add the Flox data

The clips are not in git. Put Flox's folder `flox_challenge_a_pixel_to_gps/` (about 5 MB)
in `data/`:

```bash
cp -r ~/Downloads/flox_challenge_a_pixel_to_gps data/
# or link it:  ln -s ~/Downloads/flox_challenge_a_pixel_to_gps data/
```

You should now have `data/flox_challenge_a_pixel_to_gps/events.jsonl`.

## 4. Build the results

```bash
uv run python scripts/pipeline.py
```

This takes about 20 s. It rebuilds the background frames, the calibration, the tracks, the
90% regions and `results/accuracy.json`. Some of these are not in git, notably the 90%
regions the app draws. See [pipeline.md](pipeline.md).

## 5. Open the app

```bash
uv run python app/app.py
```

The browser opens at http://localhost:8501. Stop the app with Ctrl+C.
- **Different port:** `uv run streamlit run app/app.py --server.port 8502`
- **What is in the app:** see [app.md](app.md).

## 6. Run the tests

```bash
uv run pytest
```

17 tests, about 20 s. See [testing.md](testing.md).

## Try the geometry from Python

```python
import geo
cam = "EDGE-001-000068"                     # field camera
geo.distance_m(cam, 960, 700)               # metres from the camera to the ground at that pixel
geo.pixel_to_latlon(cam, 960, 700)          # where that is on the map
geo.camera_pose(cam)                        # height, tilt, heading, how it was fitted
```

Run this with `uv run python`, or see each camera's calibration with
`uv run python geo.py`. Details: [geometry.md](geometry.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| `Flox data not found in .../data/flox_challenge_a_pixel_to_gps` | Step 3: the folder must be at exactly that path, or a link to it. |
| `uv: command not found` | Step 1, then open a new terminal. |
| `ModuleNotFoundError` (cv2, scipy, ...) | Run `uv sync`, and start commands with `uv run`. Or activate the environment once: `source .venv/bin/activate`. |
| The app shows a yellow **STAND-IN** banner | It did not find `geo.py` or `calib/`. Start it from the repo folder; numbers made with the stand-in are not results. |
| No 90% regions on the map | `results/uncertainty/` is not in git: run `uv run python scripts/pipeline.py --stages track`, then turn on **Developer details** (bottom of Explore) and press **↻ Reload**. |
| `Port 8501 is not available` | The app is already running: open http://localhost:8501, or use another port (step 5). |
| "Guess the deer" stays blank | It needs internet (map tiles, MapLibre, fonts). |
| `pytest` says "skipped" for the pipeline tests | The Flox data is missing (step 3). The geometry unit tests still run. |
| `trace_lines.py` / `landmarks.py` window does not open | They need a desktop session (an OpenCV window). Use `trace_lines.py --rough` without a window. |
| Results changed slightly after a pipeline run | Re-running the fits gives tiny drift (hundredths of a degree). Commit them or `git restore calib/ results/`. |

## Where to go next

- [pipeline.md](pipeline.md): every stage, the file contract between the tracks, common workflows
- [geometry.md](geometry.md): lens, camera pose, deer as the ruler, accuracy, `geo.py`
- [landmarks-and-tracks.md](landmarks-and-tracks.md): frames, landmarks, box cleaning, tracking, uncertainty
- [app.md](app.md): the app (player, map, road alert, game, deer life)
- [testing.md](testing.md): what the tests check
- [storyboard.md](storyboard.md): the video plan
- [backup-dunes.md](backup-dunes.md): the Amsterdam dunes backup pipeline
