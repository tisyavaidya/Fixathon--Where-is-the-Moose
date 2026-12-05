"""Download the roads around the Flox cameras from OpenStreetMap -> data/roads.geojson (for the road alert).
Run it the night before: the venue may not reach the Overpass API.

    python scripts/fetch_roads.py --data data/flox_challenge_a_pixel_to_gps --half 1000 --out data/roads.geojson

Keeps roads that cars use (motorway ... service, track), not footpaths or cycleways.
Credit: "Roads © OpenStreetMap contributors (ODbL)".
"""
import argparse, json, math, os, ssl, urllib.parse, urllib.request

ROADS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|track|" \
        "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/flox_challenge_a_pixel_to_gps", help="Flox folder (cameras.json)")
ap.add_argument("--half", type=float, default=1000, help="half-size of the box around the cameras, metres")
ap.add_argument("--out", default="data/roads.geojson")
ap.add_argument("--url", nargs="+", default=["https://overpass-api.de/api/interpreter",
                                             "https://overpass.private.coffee/api/interpreter",
                                             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"],
                help="Overpass servers, tried in order (the main one is often busy)")
a = ap.parse_args()

cams = json.load(open(f"{a.data}/cameras.json"))
lats, lons = [c["camera_lat"] for c in cams], [c["camera_lon"] for c in cams]
dlat = a.half / 111320; dlon = a.half / (111320 * math.cos(math.radians(sum(lats) / len(lats))))
bbox = (min(lats) - dlat, min(lons) - dlon, max(lats) + dlat, max(lons) + dlon)
q = f'[out:json][timeout:60];way["highway"~"^({ROADS})$"]({",".join(f"{v:.6f}" for v in bbox)});out geom tags;'
try:                                  # python.org Python on macOS has no root certificates: use certifi's
    import certifi; ctx = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    ctx = None
osm = None
for url in a.url:
    req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "fixathon-roads-script/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=90, context=ctx) as r:
            osm = json.load(r)
        print("roads from", url); break
    except Exception as e:
        print(f"{url}: {e}")
if osm is None:
    raise SystemExit("no Overpass server answered - try again later")
feats = [dict(type="Feature", properties=dict(osm_id=w["id"], highway=w["tags"].get("highway"), name=w["tags"].get("name")),
              geometry=dict(type="LineString", coordinates=[[p["lon"], p["lat"]] for p in w["geometry"]]))
         for w in osm.get("elements", []) if w.get("type") == "way" and len(w.get("geometry", [])) >= 2]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(dict(type="FeatureCollection", features=feats,
               properties=dict(source="OpenStreetMap via Overpass", licence="ODbL", bbox=bbox)), open(a.out, "w"))
kinds = {}
for f in feats:
    kinds[f["properties"]["highway"]] = kinds.get(f["properties"]["highway"], 0) + 1
print(f"wrote {len(feats)} roads to {a.out}: {dict(sorted(kinds.items(), key=lambda kv: -kv[1]))}")
