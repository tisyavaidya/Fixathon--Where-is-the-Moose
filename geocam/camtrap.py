"""Camtrap DP loader (deployments.csv, media.csv, observations.csv) + MegaDetector
batch output. Used for the Amsterdam Water Supply Dunes pilots (Zenodo 10671148),
but works for any Camtrap DP package that ships its media.

Shared contract: rows are keyed by image_id = mediaID from media.csv; pixel
coordinates are in the original image size.
"""
from __future__ import annotations
import csv, glob, json, os, re
from collections import defaultdict

ANIMAL_HEIGHT_M = {          # rough HEAD-UP heights (m) = what a bbox spans; plausibility check only
    # (shoulder heights read 20-30 % low against a box that includes the head)
    "Vulpes vulpes": (0.45, 0.60), "Oryctolagus cuniculus": (0.18, 0.35),
    "Dama dama": (1.00, 1.30), "Capreolus capreolus": (0.80, 1.00), "Cervus elaphus": (1.5, 2.0),
    "Sus scrofa": (0.8, 1.1), "Homo sapiens": (1.55, 1.95),
}


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


_AMBIGUOUS = object()


def _parts(path):
    return path.replace("\\", "/").strip("/").split("/")


def _suffix_index(items):
    """(path, value) pairs -> {path suffix: value}, for every trailing run of path components
    ("a/b/IMG_1.JPG", "b/IMG_1.JPG", "IMG_1.JPG"). A suffix shared by different values is marked
    ambiguous: camera traps reuse file names (IMG_0001.JPG) across cameras and cards."""
    idx = {}
    for path, val in items:
        parts = _parts(path)
        for i in range(len(parts)):
            k = "/".join(parts[i:])
            idx[k] = val if idx.get(k, val) == val else _AMBIGUOUS
    return idx


def _lookup(idx, path):
    """Longest unambiguous suffix match of `path` in a _suffix_index, else None."""
    parts = _parts(path)
    for i in range(len(parts)):
        v = idx.get("/".join(parts[i:]))
        if v is _AMBIGUOUS:
            return None              # shorter suffixes can only be more ambiguous
        if v is not None:
            return v
    return None


def _media_path(m):
    return m.get("filePath") or m.get("fileName") or ""


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class CamtrapPackage:
    def __init__(self, root: str):
        self.root = root
        self.deployments = {r["deploymentID"]: r for r in _rows(os.path.join(root, "deployments.csv"))}
        self.media = {r["mediaID"]: r for r in _rows(os.path.join(root, "media.csv"))}
        obs_path = os.path.join(root, "observations.csv")
        self.obs = _rows(obs_path) if os.path.exists(obs_path) else []
        self._index = None

    # ---------------------------------------------------------------- deployments
    def deployment_info(self, dep_id):
        d = self.deployments[dep_id]
        tags = d.get("deploymentTags", "") or ""
        lens = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°)", tags)
        h = _f(d.get("cameraHeight"))
        if h is None:
            m = re.search(r"height[^0-9]*(\d+(?:\.\d+)?)\s*cm", tags, re.I)
            h = float(m.group(1)) / 100 if m else None
        return dict(id=dep_id, lat=_f(d.get("latitude")), lon=_f(d.get("longitude")),
                    uncertainty_m=_f(d.get("coordinateUncertainty")), height_m=h,
                    heading_deg=_f(d.get("cameraHeading")), tilt_deg=_f(d.get("cameraTilt")),
                    model=d.get("cameraModel", ""), tags=tags, location=d.get("locationName", ""),
                    lens_deg=float(lens.group(1)) if lens else None)

    def summary(self):
        """Per deployment: #images, #observations by species - for choosing cameras."""
        n_img = defaultdict(int)
        for m in self.media.values():
            n_img[m["deploymentID"]] += 1
        sp = defaultdict(lambda: defaultdict(int))
        for o in self.obs:
            if o.get("observationType", "animal") == "animal" and o.get("scientificName"):
                sp[o["deploymentID"]][o["scientificName"]] += 1
        out = []
        for dep in self.deployments:
            info = self.deployment_info(dep)
            out.append(dict(**{k: info[k] for k in ("id", "location", "lat", "lon", "height_m", "lens_deg", "model")},
                            images=n_img[dep], top_species=dict(sorted(sp[dep].items(), key=lambda kv: -kv[1])[:3])))
        return out

    # ---------------------------------------------------------------- media
    def image_path(self, media_id):
        m = self.media[media_id]
        p = m.get("filePath", "")
        if p and not p.startswith("http"):
            cand = os.path.join(self.root, p)
            if os.path.exists(cand):
                return cand
        if self._index is None:      # fall back to searching the package by path suffix
            self._index = _suffix_index((os.path.relpath(f, self.root), f)
                                        for f in glob.glob(os.path.join(self.root, "**", "*.*"), recursive=True))
        return _lookup(self._index, p) or (_lookup(self._index, m["fileName"]) if m.get("fileName") else None)

    def media_for(self, dep_id):
        ms = [m for m in self.media.values() if m["deploymentID"] == dep_id]
        return sorted(ms, key=lambda m: m.get("timestamp", ""))

    # ---------------------------------------------------------------- boxes
    def expert_boxes(self, width, height):
        """Camtrap DP bboxes (relative 0-1, top-left origin) -> {mediaID: [(x1,y1,x2,y2,species,eventID)]}"""
        out = defaultdict(list)
        for o in self.obs:
            bx, by, bw, bh = (_f(o.get(k)) for k in ("bboxX", "bboxY", "bboxWidth", "bboxHeight"))
            if None in (bx, by, bw, bh) or not o.get("mediaID"):
                continue
            out[o["mediaID"]].append((bx * width, by * height, (bx + bw) * width, (by + bh) * height,
                                      o.get("scientificName") or "animal", o.get("eventID", "")))
        return out

    def species_by_event(self):
        """eventID or mediaID -> scientificName (for labelling detector boxes)."""
        out = {}
        for o in self.obs:
            if o.get("observationType", "animal") == "animal" and o.get("scientificName"):
                for k in (o.get("eventID"), o.get("mediaID")):
                    if k:
                        out[k] = o["scientificName"]
        return out

    def event_of_media(self):
        """mediaID -> eventID (sequence/burst), via observations or events.csv."""
        out = {}
        ev = os.path.join(self.root, "events.csv")
        if os.path.exists(ev):
            for r in _rows(ev):
                if r.get("mediaID") and r.get("eventID"):
                    out[r["mediaID"]] = r["eventID"]
        for o in self.obs:
            if o.get("mediaID") and o.get("eventID"):
                out.setdefault(o["mediaID"], o["eventID"])
        return out


def load_megadetector(json_path, package: CamtrapPackage, min_conf=0.5, deployment=None):
    """MegaDetector batch output -> {mediaID: [(x1,y1,x2,y2,'animal',conf)]} in pixels.
    Matches images by path (longest unambiguous suffix); boxes are relative [x, y, w, h].
    deployment: keep only that camera's images. Image size is read once per deployment
    (one camera writes one size), and only for images that have a box to keep."""
    import cv2
    with open(json_path) as f:
        d = json.load(f)
    cats = d.get("detection_categories", {"1": "animal", "2": "person", "3": "vehicle"})
    by_path = _suffix_index((_media_path(m), mid) for mid, m in package.media.items()
                            if deployment is None or m["deploymentID"] == deployment)
    sizes = {}
    out = defaultdict(list)
    for im in d.get("images", []):
        dets = [det for det in im.get("detections") or []
                if cats.get(str(det["category"])) == "animal" and det["conf"] >= min_conf]
        if not dets:
            continue
        mid = _lookup(by_path, im["file"])
        if mid is None:
            continue
        dep = package.media[mid]["deploymentID"]
        if dep not in sizes:
            path = package.image_path(mid)
            img = cv2.imread(path) if path else None
            if img is None:
                continue
            sizes[dep] = img.shape[:2]
        H, W = sizes[dep]
        for det in dets:
            x, y, w, h = det["bbox"]
            out[mid].append((x * W, y * H, (x + w) * W, (y + h) * H, "animal", float(det["conf"])))
    return out
