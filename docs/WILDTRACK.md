# Running GeoCam on WILDTRACK + SWISSIMAGE (no cameras, no phones)

Real footage, real ground truth: WILDTRACK camera views of the ETH Zürich plaza,
person positions in metres, plus the free swisstopo SWISSIMAGE 10 cm orthophoto.
One WILDTRACK camera plays the "trail camera", people play the "animals".

## 0. Downloads (on the Nebius GPU machine, not hall wifi)
- WILDTRACK annotated release (~6.8 GB): https://www.epfl.ch/labs/cvlab/data/data-wildtrack/
  (also on Academic Torrents). Unzip so that `Wildtrack/Image_subsets`, `Wildtrack/annotations_positions`
  and `Wildtrack/calibrations` exist.
- SWISSIMAGE 10 cm: https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10 , then pick the 1 km
  tile(s) covering the ETH Zürich main building (find the plaza on map.geo.admin.ch, read its LV95 E/N).
  Free, but credit "© swisstopo".
- `pip install numpy opencv-python matplotlib PytorchWildlife rasterio`

## 1. Prepare the evaluation camera (pick one with a long view, e.g. C1)
```
python scripts/wt_prepare.py --root Wildtrack --cam 1 --out wt_c1
python scripts/wt_prepare.py --root Wildtrack --cam 2 --out wt_c2     # only for its frame.png (alignment)
```
Check the `[sanity]` line: it should say OK (a few px). If it says LARGE, the positionID
convention or calibration units differ from what `geocam/wildtrack.py` assumes; fix it before going on.

## 2. Orthophoto crop + calibration clicks (the "field calibration")
```
python scripts/crop_ortho.py --tif <swissimage tiles>.tif --E <plaza E> --N <plaza N> --half 60 --out eth
python scripts/click_calib.py --frame wt_c1/frame.png --ortho eth.png --world eth.pgw --out calib_c1.json
python scripts/click_calib.py --frame wt_c2/frame.png --ortho eth.png --world eth.pgw --out align_c2.json
```
Click 10–12 ground points per camera: paving joints, kerb corners, drain covers, step edges and
the bases of bollards. The two cameras get different clicks on purpose, so the evaluation
calibration and the ground-truth alignment are independent.

## 3. Bring the ground truth into LV95
```
python scripts/wt_align.py --root Wildtrack --align_cam 2 --align_pairs align_c2.json \
    --val wt_c1/val_wt.csv --true_cam wt_c1/true_camera_wt.json --out wt_c1
```
The alignment residual it prints is the noise floor of your truth. Report it.

## 4. Geometry accuracy (ground-truth boxes, so detector errors are excluded)
```
python scripts/evaluate.py --calib calib_c1.json --val wt_c1/val_map.csv \
    --true_cam wt_c1/true_camera_map.json --prior_h 1.75 --out results_c1_ortho
# best case: landmarks with the dataset's own ground coordinates (report separately)
python scripts/evaluate.py --calib wt_c1/calib_bestcase.json --val wt_c1/val_wt.csv \
    --true_cam wt_c1/true_camera_wt.json --prior_h 1.75 --out results_c1_best
```
You get error vs distance, error vs number of landmarks, the bbox-height baseline, and the
recovered camera position and height compared with the truth.

## 5. End to end with MegaDetector + tracking, plus the demo video
```
python scripts/run_pipeline.py --video wt_c1/cam.mp4 --calib calib_c1.json --ortho eth.png --world eth.pgw \
    --detector megadetector --classes person --species person --hfov <from wt_prepare> --crs lv95 \
    --map_half_m 25 --out wt_c1/demo.mp4 --csv wt_c1/tracks.csv
python scripts/wt_match.py --tracks wt_c1/tracks.csv --val wt_c1/val_map.csv \
    --true_cam wt_c1/true_camera_map.json --out wt_c1/e2e
```
You get recall/precision, position error vs distance, and speed and heading error against
ground-truth velocities. The video is only 2 fps, because WILDTRACK annotates 2 frames per second.

## 6. Repeat for 2–3 cameras
Different heights and angles give you a small "mounting height" study on real data.

## Honest framing for the jury
- Real: one fixed camera, a few clicks against a public orthophoto, scored against real
  ground truth. The detector runs end to end.
- Limits: people, not animals; a paved plaza (flat, textured); the area is only about 12 × 36 m,
  so long range (40–80 m) comes from `simulate.py` and must be labelled as simulated.

## Tested how
`tests/make_mock_wildtrack.py` builds a mock dataset in the same file format, and the whole
chain above runs on it. The mock is code-test data only. Its numbers mean nothing.
