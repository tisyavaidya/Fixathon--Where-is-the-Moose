"""MOCK Camtrap DP package shaped like the Amsterdam dunes pilots (code test only, not data):
one camera 30 cm above ground, 52 deg lens, a fox walking through 3 bursts, a fake
UTM-31N 'aerial photo', and simulated landmark clicks.

    python tests/make_mock_camtrap.py --out /tmp/mockdunes
"""
import argparse, csv, json, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib, K_from_fov
from geocam.geo import wgs84_to_crs

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/mockdunes"); a = ap.parse_args()
rng = np.random.default_rng(7)
P = os.path.join(a.out, "pilot2"); os.makedirs(f"{P}/media/DEP1", exist_ok=True)
lat, lon, h, hfov, yaw, pitch = 52.3469, 4.5276, 0.30, 52.0, 120.0, 4.0
W, H = 1920, 1080
K = K_from_fov(W, H, hfov)
E0, N0 = wgs84_to_crs(lat, lon, "EPSG:25831")
cam_true_offset = np.array([1.2, -0.8])     # the deployment GPS is ~1.4 m off (realistic)
C = np.array([E0 + cam_true_offset[0], N0 + cam_true_offset[1], h])
y, p = math.radians(yaw), math.radians(pitch)
fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])
rgt = np.array([math.cos(y), -math.sin(y), 0.0]); R = np.vstack([rgt, np.cross(fwd, rgt), fwd])


def proj(X):
    Xc = (np.atleast_2d(X) - C) @ R.T; uv = Xc @ K.T; return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


# fake ortho 80 x 80 m at 8 cm, centred on the recorded camera position
res, half = 0.08, 40
img = np.full((int(2 * half / res),) * 2 + (3,), (120, 160, 150), np.uint8)
img = cv2.add(img, rng.integers(0, 30, img.shape, dtype=np.uint8))
for _ in range(120):
    c = tuple(int(v) for v in rng.integers(0, img.shape[0], 2)); cv2.circle(img, c, int(rng.integers(4, 15)), (60, 110, 80), -1)
os.makedirs(f"{a.out}/data", exist_ok=True)
cv2.imwrite(f"{a.out}/data/ortho_cam1.png", img)
open(f"{a.out}/data/ortho_cam1.pgw", "w").write(f"{res}\n0\n0\n{-res}\n{E0 - half + res/2}\n{N0 + half - res/2}\n")
json.dump(dict(crs="EPSG:25831", camera_lat=lat, camera_lon=lon, camera_E=E0, camera_N=N0, credit="MOCK"),
          open(f"{a.out}/data/ortho_cam1.crs.json", "w"))

# camera view = ortho warped onto the ground plane
gE = np.array([E0 - half, E0 + half, E0 + half, E0 - half]); gN = np.array([N0 + half, N0 + half, N0 - half, N0 - half])
src = np.c_[(gE - (E0 - half)) / res, ((N0 + half) - gN) / res].astype(np.float32)
# only warp the part in front of the camera: build ground->image homography directly
Gm = K @ np.c_[R[:, 0], R[:, 1], -R @ C + R @ np.array([0, 0, 0.0])]
T = np.array([[res, 0, E0 - half], [0, -res, N0 + half], [0, 0, 1]])       # ortho px -> map
Gh = K @ np.c_[R[:, 0], R[:, 1], -R @ C]                                    # map (E,N,0) -> image
bg = cv2.warpPerspective(img, Gh @ T, (W, H), borderValue=(200, 180, 160))
horizon = int(K[1, 2] - K[1, 1] * math.tan(p)) + 2
bg[:max(horizon, 0)] = (215, 200, 185)

# deployments / media / observations / events
dep = dict(deploymentID="DEP1", locationName="Zeeveld Noord (mock)", latitude=lat, longitude=lon,
           coordinateUncertainty=3, cameraModel="Snyper Commander", cameraHeight=h, cameraHeading="",
           cameraTilt="", deploymentTags="lens: 52°; height: 30 cm")
csv.DictWriter(open(f"{P}/deployments.csv", "w", newline=""), fieldnames=list(dep)).writeheader()
with open(f"{P}/deployments.csv", "a", newline="") as f:
    csv.DictWriter(f, fieldnames=list(dep)).writerow(dep)
med, obs, ev = [], [], []
k = 0
for b, (start, head) in enumerate([((3.0, 4.0), 70), ((-1.0, 9.0), 200), ((2.0, 2.5), 300)]):
    s = np.array(start)
    for i in range(5):                                   # 5-frame burst, 1 s apart
        # positions are relative to the TRUE camera, in the camera's own frame of reference:
        rel = s + 0.8 * i * np.array([math.sin(math.radians(head)), math.cos(math.radians(head))])
        rot = math.radians(yaw)
        dE = rel[0] * math.cos(rot) + rel[1] * math.sin(rot)
        dN = -rel[0] * math.sin(rot) + rel[1] * math.cos(rot)
        X = np.array([C[0] + dE, C[1] + dN, 0.0])
        (fu, fv), z = proj(X)[0][0], proj(X)[1][0]
        (tu, tv), _ = proj(X + [0, 0, 0.45])[0][0], 0
        wpx = K[0, 0] * 0.7 / z
        bx = np.array([fu - wpx / 2, tv, fu + wpx / 2, fv]) + rng.normal(0, 2, 4)
        frame = bg.copy(); cv2.rectangle(frame, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (40, 90, 200), -1)
        mid = f"M{k:03d}"; fn = f"IMG_{k:04d}.JPG"
        cv2.imwrite(f"{P}/media/DEP1/{fn}", frame)
        med.append(dict(mediaID=mid, deploymentID="DEP1", timestamp=f"2021-08-15T06:{10 + b:02d}:{i:02d}Z",
                        filePath=f"media/DEP1/{fn}", fileName=fn))
        obs.append(dict(observationID=f"O{k}", deploymentID="DEP1", mediaID=mid, eventID=f"E{b}",
                        observationType="animal", scientificName="Vulpes vulpes",
                        bboxX=bx[0] / W, bboxY=bx[1] / H, bboxWidth=(bx[2] - bx[0]) / W, bboxHeight=(bx[3] - bx[1]) / H,
                        true_E=X[0], true_N=X[1]))
        ev.append(dict(eventID=f"E{b}", mediaID=mid))
        k += 1
for name, rows in [("media", med), ("observations", obs), ("events", ev)]:
    with open(f"{P}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# simulated clicks: 8 ground landmarks 2-15 m in front of the camera
pts = []
while len(pts) < 8:
    r, ang = rng.uniform(2, 15), math.radians(yaw + rng.uniform(-24, 24))
    X = np.array([C[0] + r * math.sin(ang), C[1] + r * math.cos(ang), 0])
    uv, z = proj(X)
    if z[0] > 0 and 0 < uv[0, 0] < W and 0 < uv[0, 1] < H:
        pts.append((uv[0] + rng.normal(0, 2, 2), X[:2] + rng.normal(0, 0.1, 2)))
os.makedirs(f"{a.out}/calib", exist_ok=True)
GroundCalib.fit(np.array([q[0] for q in pts]), np.array([q[1] for q in pts]), img_size=(W, H)).to_json(f"{a.out}/calib/DEP1.json")
print("mock package written to", P)
