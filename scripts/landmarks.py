"""Pair landmark pixels with map positions -> calib/<camera>_landmarks.csv (name,u,v,lat,lon).

    # with points picked in tools/landmark_map.html (recommended)
    python scripts/landmarks.py --frame data/flox_frames/EDGE-001-000068_background.jpg \
        --map_points EDGE-001-000068_map_points.csv --out calib/EDGE-001-000068_landmarks.csv
    # or type lat,lon in the terminal after each click (e.g. pasted from Google Maps)
    python scripts/landmarks.py --frame ... --out calib/EDGE-001-000068_landmarks.csv

Click the GROUND point (bottom of the trunk / post, field corner) in the frame.
Keys: s = skip this map point, u = undo, q = save and quit. Pixels are in the 1920x1080 frame.
"""
import argparse, csv, os
import cv2
ap = argparse.ArgumentParser()
ap.add_argument("--frame", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--map_points", help="CSV name,lat,lon from tools/landmark_map.html")
ap.add_argument("--scale", type=float, default=0.75)
a = ap.parse_args()
img = cv2.imread(a.frame)
todo = list(csv.DictReader(open(a.map_points))) if a.map_points else None
rows = list(csv.DictReader(open(a.out))) if os.path.exists(a.out) else []
click = []
cv2.namedWindow("frame"); cv2.setMouseCallback("frame", lambda ev, x, y, *_: click.append((x / a.scale, y / a.scale)) if ev == cv2.EVENT_LBUTTONDOWN else None)


def save():
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "u", "v", "lat", "lon"]); w.writeheader(); w.writerows(rows)
    print(f"saved {len(rows)} landmarks to {a.out}")


i = 0
while True:
    v = cv2.resize(img, None, fx=a.scale, fy=a.scale)
    for r in rows:
        p = (int(float(r["u"]) * a.scale), int(float(r["v"]) * a.scale))
        cv2.drawMarker(v, p, (0, 255, 255), cv2.MARKER_CROSS, 16, 2); cv2.putText(v, r["name"], (p[0] + 6, p[1] - 6), 0, 0.6, (0, 255, 255), 2)
    msg = (f"click {todo[i]['name']}  (s skip, u undo, q save+quit)" if todo and i < len(todo) else
           ("all map points done - q to save" if todo else "click a ground point, then type lat,lon in the terminal (q save+quit)"))
    cv2.putText(v, msg, (10, 28), 0, 0.7, (255, 255, 255), 2)
    cv2.imshow("frame", v); k = cv2.waitKey(30) & 0xFF
    if click:
        u, vv = click.pop(0)
        if todo:
            if i < len(todo):
                p = todo[i]; rows.append(dict(name=p["name"], u=round(u, 1), v=round(vv, 1), lat=p["lat"], lon=p["lon"])); i += 1
        else:
            s = input(f"pixel ({u:.0f}, {vv:.0f}) - lat,lon: ").replace(";", ",").split(",")
            if len(s) == 2:
                rows.append(dict(name=f"lm{len(rows) + 1}", u=round(u, 1), v=round(vv, 1), lat=s[0].strip(), lon=s[1].strip()))
        save()
    if k == ord("s") and todo and i < len(todo):
        i += 1
    elif k == ord("u") and rows:
        rows.pop(); i = max(0, i - 1) if todo else i; save()
    elif k == ord("q"):
        save(); break
cv2.destroyAllWindows()
