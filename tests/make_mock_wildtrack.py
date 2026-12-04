"""Build a tiny MOCK dataset in WILDTRACK's file format (code test only - not data).
Also writes a fake LV95 'SWISSIMAGE' crop and simulated click files, so the whole
WILDTRACK chain can be exercised without downloading anything.

    python tests/make_mock_wildtrack.py --out /tmp/mockwt
"""
import argparse, json, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib
from geocam.wildtrack import CAMS, GRID_W, CELL, X0, Y0

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/mockwt"); a = ap.parse_args()
R0 = a.out; rng = np.random.default_rng(3)
W, H = 1920, 1080
K = np.array([[1750, 0, 960], [0, 1750, 540], [0, 0, 1.0]])
for d in ["calibrations/intrinsic_zero", "calibrations/extrinsic", "annotations_positions"]:
    os.makedirs(f"{R0}/Wildtrack/{d}", exist_ok=True)
ROOT = f"{R0}/Wildtrack"

# dataset world: cm, Z points DOWN (to exercise the frame flip)
def look_at(C, T):
    z = (T - C) / np.linalg.norm(T - C)
    up = np.array([0, 0, -1.0])
    x = np.cross(z, up); x /= np.linalg.norm(x)   # image right
    y = np.cross(z, x)                             # image down
    return np.vstack([x, y, z])

cams = {}
centre = np.array([300.0, 900.0, 0.0])
for i, (C, T) in enumerate([((300, -900, -280), (300, 1100, 0)), ((1400, 600, -320), (200, 1000, 0)),
                            ((-800, 1800, -250), (400, 800, 0))]):
    C, T = np.array(C, float), np.array(T, float)
    R = look_at(C, T); t = -R @ C
    cams[i + 1] = (R, t)
for i in range(7):
    R, t = cams.get(i + 1, cams[1])
    fs = cv2.FileStorage(f"{ROOT}/calibrations/intrinsic_zero/intr_{CAMS[i]}.xml", cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", K); fs.write("distortion_coefficients", np.zeros((1, 5))); fs.release()
    rv = cv2.Rodrigues(R)[0].ravel()
    open(f"{ROOT}/calibrations/extrinsic/extr_{CAMS[i]}.xml", "w").write(
        f"<?xml version=\"1.0\"?>\n<opencv_storage>\n<rvec>{rv[0]} {rv[1]} {rv[2]}</rvec>\n"
        f"<tvec>{t[0]} {t[1]} {t[2]}</tvec>\n</opencv_storage>\n")


def proj(cam, Xw):
    R, t = cams[cam]; Xc = np.atleast_2d(Xw) @ R.T + t; uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

# people random-walking at ~1.3 m/s, 2 fps annotations (frame ids step 5)
P = 18
pos = np.c_[rng.uniform(-200, 800, P), rng.uniform(-700, 2500, P)]
vel = rng.normal(0, 1, (P, 2)); vel = vel / np.linalg.norm(vel, axis=1, keepdims=True) * 65  # cm per 0.5 s
for c in range(1, 8):
    os.makedirs(f"{ROOT}/Image_subsets/C{c}", exist_ok=True)
for k in range(40):
    fid = k * 5
    pos += vel; vel += rng.normal(0, 6, vel.shape)
    bounce = (pos[:, 0] < -250) | (pos[:, 0] > 850); vel[bounce, 0] *= -1
    bounce = (pos[:, 1] < -850) | (pos[:, 1] > 2650); vel[bounce, 1] *= -1
    pos[:, 0] = np.clip(pos[:, 0], -290, 890); pos[:, 1] = np.clip(pos[:, 1], -890, 2690)
    ann, imgs = [], {c: np.full((H, W, 3), 120, np.uint8) for c in (1, 2, 3)}
    for p in range(P):
        ix, iy = int(round((pos[p, 0] / 100 - X0) / CELL)), int(round((pos[p, 1] / 100 - Y0) / CELL))
        pid = iy * GRID_W + ix
        gx, gy = (X0 + CELL * ix) * 100, (Y0 + CELL * iy) * 100
        views = []
        for v in range(7):
            cam = v + 1 if v < 3 else None
            if cam is None:
                views.append(dict(viewNum=v, xmin=-1, ymin=-1, xmax=-1, ymax=-1)); continue
            (fu, fv), z = proj(cam, [gx, gy, 0])[0][0], proj(cam, [gx, gy, 0])[1][0]
            (tu, tv), _ = proj(cam, [gx, gy, -175])[0][0], 0
            w = 1750 * 0.5 / max(z / 100, 0.1)
            b = [fu - w / 2, tv, fu + w / 2, fv]
            if z > 0 and b[0] > 0 and b[2] < W and b[1] > 0 and b[3] < H:
                views.append(dict(viewNum=v, xmin=int(b[0]), ymin=int(b[1]), xmax=int(b[2]), ymax=int(b[3])))
                cv2.rectangle(imgs[cam], (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (40, 40, 200), -1)
            else:
                views.append(dict(viewNum=v, xmin=-1, ymin=-1, xmax=-1, ymax=-1))
        ann.append(dict(personID=p, positionID=pid, views=views))
    json.dump(ann, open(f"{ROOT}/annotations_positions/{fid:08d}.json", "w"))
    for c in range(1, 8):
        cv2.imwrite(f"{ROOT}/Image_subsets/C{c}/{fid:08d}.png", imgs.get(c, imgs[1]))

# fake LV95 orthophoto: map frame (X, -Y in metres) rotated 23 deg + offset
th = math.radians(23); Rr = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
T = np.array([2683100.0, 1247900.0])
to_lv = lambda m: np.atleast_2d(m) @ Rr.T + T
res = 0.1; half = 60
E0, N0 = to_lv([3, -9])[0]
img = np.full((int(2 * half / res), int(2 * half / res), 3), 90, np.uint8)
img = cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))
cv2.imwrite(f"{R0}/eth.png", img)
open(f"{R0}/eth.pgw", "w").write(f"{res}\n0\n0\n{-res}\n{E0 - half}\n{N0 + half}\n")

def clicks(cam, n, out):
    m = []
    while len(m) < n:
        xy = np.array([rng.uniform(-3, 9), -rng.uniform(-9, 27)])         # map frame
        uv, z = proj(cam, [xy[0] * 100, -xy[1] * 100, 0])
        if z[0] > 0 and 0 < uv[0, 0] < W and 0 < uv[0, 1] < H:
            m.append((uv[0] + rng.normal(0, 2, 2), to_lv(xy)[0] + rng.normal(0, 0.15, 2)))
    GroundCalib.fit(np.array([x[0] for x in m]), np.array([x[1] for x in m]), img_size=(W, H)).to_json(out)

clicks(1, 10, f"{R0}/calib_c1_lv95.json")   # what click_calib.py would produce for camera 1
clicks(2, 6, f"{R0}/align_c2.json")         # alignment clicks in camera 2
print("mock written to", R0, "| true LV95 transform: rot 23 deg, offset", T)
