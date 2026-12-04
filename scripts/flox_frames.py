"""Clean background frame per Flox camera, for clicking landmarks: the per-pixel MEDIAN
over day clips removes moving animals. Also writes one example frame per clip.

    python scripts/flox_frames.py --data data/flox_challenge_a_pixel_to_gps --out data/flox_frames
-> data/flox_frames/<camera>_background.jpg  (use with click_calib.py --fisheye)
"""
import argparse, glob, json, os
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="data/flox_frames")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
events = [json.loads(l) for l in open(os.path.join(a.data, "events.jsonl")) if l.strip()]
by_cam = {}
for e in events:
    by_cam.setdefault(e["device_serial"], []).append(e)
for cam, evs in by_cam.items():
    stack = []
    for e in evs:
        cap = cv2.VideoCapture(os.path.join(a.data, e["video"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 60
        for fi in range(0, n, 6):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, f = cap.read()
            if not ok:
                continue
            if fi == 0:
                cv2.imwrite(os.path.join(a.out, f"{cam}_{os.path.basename(e['video'])[:16]}.jpg"), f)
            sat = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean()
            if sat > 12:                      # day (colour) frames only; IR night frames are grey
                stack.append(f)
    if stack:
        bg = np.median(np.stack(stack[:80]), axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, f"{cam}_background.jpg"), bg)
        print(f"{cam}: background from {len(stack)} day frames")
    else:
        print(f"{cam}: no day frames - use one of the example frames")
