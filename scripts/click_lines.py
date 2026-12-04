"""Click points along things that are STRAIGHT in reality (tree trunks, the far tree line,
field edges, building edges) on Flox frames - input for the lens fit.

    python scripts/click_lines.py --frames data/flox_frames/EDGE-001-000068_background.jpg \
        data/flox_frames/EDGE-001-000013_background.jpg --out calib/lines.json

Click 4-10 points along one straight object, press n for the next line, u = undo point,
f = next frame, s = save, q = quit. Aim for 5-10 lines spread over the image, including
some near the edges (that is where the fisheye bends most).
"""
import argparse, json
import cv2
ap = argparse.ArgumentParser(); ap.add_argument("--frames", nargs="+", required=True)
ap.add_argument("--out", default="calib/lines.json"); ap.add_argument("--scale", type=float, default=0.6)
a = ap.parse_args()
lines, cur, fi = [], [], [0]


def on(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN:
        cur.append([x / a.scale, y / a.scale])


cv2.namedWindow("frame"); cv2.setMouseCallback("frame", on)
while True:
    img = cv2.imread(a.frames[fi[0]]); h, w = img.shape[:2]
    v = cv2.resize(img, None, fx=a.scale, fy=a.scale)
    for l in [l for l in lines if l["frame"] == a.frames[fi[0]]] + [dict(points=cur)]:
        p = [(int(x * a.scale), int(y * a.scale)) for x, y in l["points"]]
        for i, q in enumerate(p):
            cv2.circle(v, q, 4, (0, 255, 255), -1)
            if i: cv2.line(v, p[i - 1], q, (0, 200, 255), 1)
    cv2.putText(v, f"frame {fi[0] + 1}/{len(a.frames)}  lines {len(lines)}  (n next line, f next frame, s save)",
                (10, 25), 0, 0.6, (255, 255, 255), 2)
    cv2.imshow("frame", v); k = cv2.waitKey(30) & 0xFF
    if k == ord("n") and len(cur) >= 3:
        lines.append(dict(frame=a.frames[fi[0]], points=list(cur), img_size=[w, h])); cur.clear()
    elif k == ord("u") and cur:
        cur.pop()
    elif k == ord("f"):
        fi[0] = (fi[0] + 1) % len(a.frames)
    elif k == ord("s"):
        json.dump(lines, open(a.out, "w"), indent=1); print(f"saved {len(lines)} lines to {a.out}")
    elif k == ord("q"):
        break
cv2.destroyAllWindows()
