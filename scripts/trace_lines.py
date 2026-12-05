"""Trace lines for the lens and tilt fits: tree trunks (vertical), the base of the far tree line
(horizon), other straight edges (straight). Rough clicks are snapped onto the image.

Interactive (click a few points along each line; it snaps when you press a kind key):
    python scripts/trace_lines.py --camera EDGE-001-000013 --out calib/lines.json
      keys: v = finish as VERTICAL trunk (snap to the dark trunk centre)
            b = finish as vertical trunk that is BRIGHTER than its background (snowy trunk)
            h = finish as HORIZON (snap to the edge between dark trees above and the field below)
            s = finish as STRAIGHT line (snap to the strongest edge)
            r = finish WITHOUT snapping (any kind asked in the terminal)
            u = undo last click / last line,  q = save and quit
From a file of rough lines (what tests/rough_lines.json holds; same format as the output):
    python scripts/trace_lines.py --rough calib/rough_lines.json --out calib/lines.json

Lines from other cameras already in --out are kept. Overlays go to --report_dir (results/geometry).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.io import DATA, background_frame
from geometry.lines import snap_polyline

SNAP = {"v": ("vertical", "ridge", None), "b": ("vertical", "ridge", "bright"),
        "h": ("horizon", "edge", "dark_above"), "s": ("straight", "edge", None)}


def frame_for(camera, frame_path, data):
    if frame_path:
        return cv2.imread(frame_path)
    cache = os.path.join(os.path.dirname(data.rstrip("/")), "flox_frames", f"{camera}_background.jpg")
    if os.path.exists(cache):
        return cv2.imread(cache)
    img = background_frame(camera, data)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    cv2.imwrite(cache, img)
    return img


def snap(gray, rough, mode, polarity, search, sigma=2.5):
    if mode is None:
        return np.asarray(rough, float), {}
    return snap_polyline(gray, rough, mode=mode, polarity=polarity, search=search, sigma=sigma)


def draw(img, lines, camera, scale=1.0):
    col = {"vertical": (0, 255, 255), "horizon": (255, 0, 255), "straight": (0, 255, 0)}
    out = img.copy()
    for i, l in enumerate(l for l in lines if l["camera"] == camera):
        P = (np.asarray(l["points"]) * scale).astype(int)
        for p in P:
            cv2.circle(out, tuple(p), 3, col.get(l["kind"], (255, 255, 255)), -1)
        cv2.putText(out, l.get("name", str(i)), tuple(P[0] + [5, -5]), 0, 0.6, col.get(l["kind"]), 2)
    return out


def save(path, lines):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(dict(lines=lines), fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera")
    ap.add_argument("--frame", help="image to trace on (default: median day frame of the camera)")
    ap.add_argument("--rough", help="JSON with rough lines to snap (non-interactive)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="calib/lines.json")
    ap.add_argument("--report_dir", default="results/geometry", help="where the overlay images go")
    ap.add_argument("--search", type=float, default=20, help="snap search distance (px)")
    ap.add_argument("--scale", type=float, default=0.6, help="window scale (interactive)")
    a = ap.parse_args()

    old = json.load(open(a.out))["lines"] if os.path.exists(a.out) else []

    if a.rough:
        rough = json.load(open(a.rough))["lines"]
        cams = sorted({l["camera"] for l in rough})
        new = []
        for cam in cams:
            img = frame_for(cam, a.frame if len(cams) == 1 else None, a.data)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            for l in (l for l in rough if l["camera"] == cam):
                P, rep = snap(gray, l["points"], l.get("mode", "ridge"), l.get("polarity"), l.get("search", a.search),
                              l.get("sigma", 2.5))
                new.append(dict(camera=cam, kind=l["kind"], name=l.get("name", ""), points=np.round(P, 1).tolist(),
                                snap_rms_px=rep.get("curve_rms_px"),
                                **({"distance_m": l["distance_m"]} if "distance_m" in l else {})))
                print(f"{cam} {l.get('name', ''):>10} {l['kind']:>9}: {rep}")
            over = draw(img, new, cam)
            os.makedirs(a.report_dir, exist_ok=True)
            cv2.imwrite(os.path.join(a.report_dir, f"lines_{cam}.jpg"), over)
        lines = [l for l in old if l["camera"] not in cams] + new
        save(a.out, lines)
        print(f"saved {len(lines)} lines to {a.out}")
        return

    if not a.camera:
        sys.exit("--camera is needed in interactive mode")
    img = frame_for(a.camera, a.frame, a.data)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lines, clicks = list(old), []
    win = "trace lines"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: clicks.append((x / a.scale, y / a.scale))
                         if ev == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        view = cv2.resize(draw(img, lines, a.camera), None, fx=a.scale, fy=a.scale)
        for p in clicks:
            cv2.circle(view, (int(p[0] * a.scale), int(p[1] * a.scale)), 4, (0, 0, 255), -1)
        cv2.putText(view, "click along a line, then v/b/h/s/r to finish it; u undo; q save", (10, 25), 0, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        ch = chr(k) if k < 128 else ""
        if ch in SNAP and len(clicks) >= 2:
            kind, mode, pol = SNAP[ch]
            P, rep = snap(gray, clicks, mode, pol, a.search)
            lines.append(dict(camera=a.camera, kind=kind, name=f"{kind[0]}{len(lines)}", points=np.round(P, 1).tolist()))
            print(kind, rep)
            clicks = []
            save(a.out, lines)
        elif ch == "r" and len(clicks) >= 2:
            kind = input("kind (vertical/horizon/straight): ").strip() or "straight"
            lines.append(dict(camera=a.camera, kind=kind, name=f"{kind[0]}{len(lines)}", points=np.round(clicks, 1).tolist()))
            clicks = []
            save(a.out, lines)
        elif ch == "u":
            if clicks:
                clicks.pop()
            elif lines and lines[-1]["camera"] == a.camera:
                lines.pop()
                save(a.out, lines)
        elif ch == "q":
            save(a.out, lines)
            break
    cv2.destroyAllWindows()
    print(f"saved {len(lines)} lines to {a.out}")


if __name__ == "__main__":
    main()
