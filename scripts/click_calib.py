"""Click landmark pairs: camera frame <-> orthophoto. Runs on your laptop (needs a display).

    python scripts/click_calib.py --frame cam.jpg --ortho ortho.png --world ortho.pgw \
        --hfov 66 --out calib.json

Workflow: click a point in CAMERA window, then the same point in ORTHO window,
repeat. Pick 8-12 points on the GROUND (bases of posts/trees, path edges, rock
bottoms, road markings), spread from near to far and left to right.
Keys: u = undo last pair, s = save & print leave-one-out errors, q = quit.
"""
import argparse, json, sys, os
import numpy as np
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib, K_from_fov
from geocam.geo import read_world_file, ortho_px_to_map

ap = argparse.ArgumentParser()
ap.add_argument("--frame", required=True); ap.add_argument("--ortho", required=True)
ap.add_argument("--world", required=True); ap.add_argument("--out", default="calib.json")
ap.add_argument("--hfov", type=float, default=None, help="horizontal FOV (deg) of the camera at this resolution")
ap.add_argument("--scale", type=float, default=0.6, help="display scale for big images")
ap.add_argument("--fisheye", action="store_true", help="Flox fisheye cameras: only save the pairs (fit with flox_measure.py)")
a = ap.parse_args()

cam = cv2.imread(a.frame); orth = cv2.imread(a.ortho)
A = read_world_file(a.world)
cam_pts, orth_pts, pending = [], [], [None]


def on_cam(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and pending[0] is None:
        pending[0] = (x / a.scale, y / a.scale)


def on_orth(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and pending[0] is not None:
        cam_pts.append(pending[0]); orth_pts.append((x / a.scale, y / a.scale)); pending[0] = None


cv2.namedWindow("CAMERA"); cv2.namedWindow("ORTHO")
cv2.setMouseCallback("CAMERA", on_cam); cv2.setMouseCallback("ORTHO", on_orth)


def draw(img, pts, extra=None):
    v = cv2.resize(img, None, fx=a.scale, fy=a.scale)
    for i, p in enumerate(pts):
        q = (int(p[0] * a.scale), int(p[1] * a.scale))
        cv2.circle(v, q, 6, (0, 255, 255), 2); cv2.putText(v, str(i + 1), (q[0] + 8, q[1] - 8), 0, 0.7, (0, 255, 255), 2)
    if extra:
        cv2.circle(v, (int(extra[0] * a.scale), int(extra[1] * a.scale)), 6, (0, 0, 255), 2)
    return v


def save():
    if len(cam_pts) < 4:
        print("need >= 4 pairs"); return
    mp = ortho_px_to_map(A, orth_pts)
    h, w = cam.shape[:2]
    if a.fisheye:
        json.dump(dict(H=np.eye(3).tolist(), origin=mp.mean(0).tolist(), img_size=[w, h], K=None,
                       pairs=[np.asarray(cam_pts).tolist(), mp.tolist()]), open(a.out, "w"), indent=1)
        print(f"saved {len(cam_pts)} fisheye pairs to {a.out} - now run scripts/flox_measure.py"); return
    if a.hfov:
        K = K_from_fov(w, h, a.hfov)
        c = GroundCalib.fit_pnp(cam_pts, mp, K, img_size=(w, h))
        E, N, hgt = c.camera_position
        print(f"camera position E={E:.1f} N={N:.1f}, height={hgt:.2f} m  <- check against reality!")
    else:
        c = GroundCalib.fit(cam_pts, mp, img_size=(w, h))
        f = c.estimate_focal()
        if f: print(f"focal estimated from H: {f:.0f}px  (HFOV ~{np.degrees(2*np.arctan(w/2/f)):.1f} deg)")
    c.to_json(a.out)
    loo = c.loo_errors()
    print(f"saved {a.out} with {len(cam_pts)} pairs; leave-one-out error per point (m):",
          np.round(loo, 2), "median", np.round(np.median(loo), 2) if len(loo) else "-")


while True:
    cv2.imshow("CAMERA", draw(cam, cam_pts, pending[0])); cv2.imshow("ORTHO", draw(orth, orth_pts))
    k = cv2.waitKey(30) & 0xFF
    if k == ord("u") and cam_pts:
        cam_pts.pop(); orth_pts.pop()
    elif k == ord("s"):
        save()
    elif k == ord("q"):
        break
cv2.destroyAllWindows()
