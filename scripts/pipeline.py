"""Run the whole chain, Flox clips -> calibrated cameras -> deer tracks on the map -> accuracy.

    uv run python scripts/pipeline.py                         # everything, into calib/ and results/
    uv run python scripts/pipeline.py --stages track report   # reuse the committed calibration
    uv run python scripts/pipeline.py --calib /tmp/run/calib --results /tmp/run/results   # isolated run

Stages (in order) and who owns them:
  frames       B     median day frame per camera                  data/flox_frames/<cam>_background.jpg
  lines        geom  snap the traced trunks / tree line           <calib>/lines.json
  lens         geom  plumb-line lens fit                          <calib>/lens.json
  pose         geom  tilt/roll (+ full pose with landmarks)       <calib>/<cam>.json
  ruler        geom  deer as the ruler: height, ground tilt       <calib>/<cam>.json
  boxes        B     clean the edge-model boxes                   <results>/boxes_clean.csv
  tracks       B     link boxes into tracks, map them (geo.py)    <results>/tracks.csv
  uncertainty  B     90% regions with the fitted pose sigmas      <results>/uncertainty/
  accuracy     geom  headline numbers + error budget              <results>/accuracy.json
Groups: calibrate = lines lens pose ruler; track = boxes tracks uncertainty; report = accuracy;
all = frames + calibrate + track + report (default).

Every stage runs the team's own script; after each one the expected files are checked, so a
broken handoff stops the run where it breaks. A run summary goes to <results>/pipeline_run.json.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMERAS = ("EDGE-001-000068", "EDGE-001-000013", "EDGE-001-000067")
ORDER = ["frames", "lines", "lens", "pose", "ruler", "boxes", "tracks", "uncertainty", "accuracy"]
GROUPS = {"calibrate": ["lines", "lens", "pose", "ruler"], "track": ["boxes", "tracks", "uncertainty"],
          "report": ["accuracy"], "all": ORDER}


class StageError(RuntimeError):
    pass


def expand(stages):
    want = set()
    for s in stages:
        if s in GROUPS:
            want.update(GROUPS[s])
        elif s in ORDER:
            want.add(s)
        else:
            raise SystemExit(f"unknown stage {s!r}; choose from {ORDER + list(GROUPS)}")
    return [s for s in ORDER if s in want]


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.data = os.path.abspath(a.data)
        self.calib = os.path.abspath(a.calib)
        self.results = os.path.abspath(a.results)
        self.frames = os.path.abspath(a.frames)
        self.geom = os.path.join(self.results, "geometry")
        self.env = dict(os.environ, GEO_CALIB_DIR=self.calib, MPLBACKEND="Agg")
        self.log = []

    # ------------------------------------------------------------------ helpers
    def run(self, *args):
        cmd = [sys.executable, *map(str, args)]
        if self.a.verbose:
            print("   $", " ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) and c.startswith(ROOT) else c for c in cmd))
        p = subprocess.run(cmd, cwd=ROOT, env=self.env, capture_output=True, text=True)
        if self.a.verbose and p.stdout.strip():
            print("     " + "\n     ".join(p.stdout.strip().splitlines()[-6:]))
        if p.returncode != 0:
            raise StageError(f"{os.path.basename(args[0])} failed:\n{p.stderr.strip()[-2000:]}")
        return p.stdout

    def need(self, *paths):
        missing = [p for p in paths if not os.path.exists(p) or os.path.getsize(p) == 0]
        if missing:
            raise StageError("missing output: " + ", ".join(os.path.relpath(p, ROOT) for p in missing))

    def seed_calib(self):
        """An isolated calib dir starts with the hand-made inputs (rough lines, landmarks) and, for
        stages that are not re-run, the committed calibration."""
        src = os.path.join(ROOT, "calib")
        os.makedirs(self.calib, exist_ok=True)
        if os.path.samefile(src, self.calib):
            return
        for f in os.listdir(src):
            if f.endswith(("_landmarks.csv", "rough_lines.json")) or f.endswith(".json"):
                dst = os.path.join(self.calib, f)
                if not os.path.exists(dst):
                    shutil.copy(os.path.join(src, f), dst)

    # ------------------------------------------------------------------ stages
    def frames_stage(self):
        bgs = [os.path.join(self.frames, f"{c}_background.jpg") for c in CAMERAS]
        if all(os.path.exists(p) for p in bgs) and not self.a.force:
            return "cached"
        self.run("scripts/flox_frames.py", "--data", self.data, "--out", self.frames)
        self.need(*bgs)

    def lines_stage(self):
        rough = os.path.join(self.calib, "rough_lines.json")
        self.need(rough)
        out = os.path.join(self.calib, "lines.json")
        if os.path.exists(out):
            os.remove(out)          # re-snap all cameras from the rough clicks
        self.run("scripts/trace_lines.py", "--rough", rough, "--out", out, "--data", self.data, "--report_dir", self.geom)
        self.need(out)

    def lens_stage(self):
        self.run("scripts/lens_fit.py", "--lines", os.path.join(self.calib, "lines.json"),
                 "--out", os.path.join(self.calib, "lens.json"), "--report_dir", self.geom,
                 "--data", self.data, "--frames", self.frames)
        self.need(os.path.join(self.calib, "lens.json"))

    def pose_stage(self):
        for c in CAMERAS:
            args = ["scripts/fit_pose.py", "--camera", c, "--calib", self.calib, "--report_dir", self.geom,
                    "--lines", os.path.join(self.calib, "lines.json"),
                    "--frame", os.path.join(self.frames, f"{c}_background.jpg")]
            lm = os.path.join(self.calib, f"{c}_landmarks.csv")
            if os.path.exists(lm):
                args += ["--landmarks", lm]
            self.run(*args)
            self.need(os.path.join(self.calib, f"{c}.json"))

    def ruler_stage(self):
        for c in CAMERAS:
            lm = os.path.join(self.calib, f"{c}_landmarks.csv")
            # with landmarks the pose is already fitted: the ruler only reports (independent check)
            extra = [] if os.path.exists(lm) else ["--apply"]
            self.run("scripts/deer_ruler.py", "--camera", c, "--calib", self.calib, "--data", self.data,
                     "--report_dir", self.geom, *extra)
            self.need(os.path.join(self.geom, f"{c}_ruler.json"))

    def boxes_stage(self):
        self.run("scripts/clean_boxes.py", "--data", self.data, "--out", self.results)
        self.need(os.path.join(self.results, "boxes_clean.csv"))

    def tracks_stage(self):
        out = os.path.join(self.results, "tracks.csv")
        self.run("scripts/build_tracks.py", "--boxes", os.path.join(self.results, "boxes_clean.csv"),
                 "--data", self.data, "--geo", os.path.join(ROOT, "geo.py"), "--out", out)
        self.need(out)

    def uncertainty_stage(self):
        """B's script takes one set of sigmas; the cameras differ, so run it per camera with that
        camera's fitted uncertainty and merge the outputs."""
        sys.path.insert(0, ROOT)
        from geometry.io import load_camera, load_lens
        rows = list(csv.DictReader(open(os.path.join(self.results, "tracks.csv"))))
        udir = os.path.join(self.results, "uncertainty")
        os.makedirs(udir, exist_ok=True)
        lens = load_lens(self.calib)
        feats, urows, summary = [], [], {}
        for c in CAMERAS:
            sel = [r for r in rows if r["camera"] == c]
            if not sel:
                continue
            cam = load_camera(c, self.calib, lens)
            std = cam.meta.get("pose_std", {})
            landmarks = "landmarks" in (cam.meta.get("method") or "")
            sig = dict(tilt=max(std.get("tilt", 2.0), 0.5),
                       height=max(std.get("height", 0.0) / cam.height, 0.10),
                       heading=2.0 if landmarks else 10.0)
            sub = os.path.join(udir, c)
            os.makedirs(sub, exist_ok=True)
            part = os.path.join(sub, "tracks_part.csv")
            with open(part, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(sel)
            self.run("scripts/uncertainty.py", "--tracks", part, "--data", self.data, "--geo", os.path.join(ROOT, "geo.py"),
                     "--lens", os.path.join(self.calib, "lens.json"), "--n", self.a.n_samples,
                     "--sigma_tilt_deg", sig["tilt"], "--sigma_height", sig["height"],
                     "--sigma_heading_deg", sig["heading"], "--out", sub)
            self.need(os.path.join(sub, "ellipses.geojson"), os.path.join(sub, "uncertainty.csv"))
            feats += json.load(open(os.path.join(sub, "ellipses.geojson")))["features"]
            urows += list(csv.DictReader(open(os.path.join(sub, "uncertainty.csv"))))
            summary[c] = dict(json.load(open(os.path.join(sub, "summary.json"))), sigmas=sig)
        json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(udir, "ellipses.geojson"), "w"))
        keys = []
        for r in urows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(udir, "uncertainty.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(urows)
        json.dump(summary, open(os.path.join(udir, "summary.json"), "w"), indent=1)

    def accuracy_stage(self):
        self.run("scripts/accuracy.py", "--calib", self.calib, "--report_dir", self.geom,
                 "--out", os.path.join(self.results, "accuracy.json"), "--frames", self.frames)
        self.need(os.path.join(self.results, "accuracy.json"))

    # ------------------------------------------------------------------ main
    def go(self, stages):
        if not os.path.exists(os.path.join(self.data, "events.jsonl")):
            raise SystemExit(f"Flox data not found in {self.data}: put flox_challenge_a_pixel_to_gps in data/")
        os.makedirs(self.results, exist_ok=True)
        os.makedirs(self.geom, exist_ok=True)
        self.seed_calib()
        ok = True
        for s in stages:
            t = time.time()
            print(f"[{s:>11}] ", end="", flush=True)
            try:
                note = getattr(self, f"{s}_stage")()
                dt = time.time() - t
                print(f"ok  {dt:5.1f}s" + (f"  ({note})" if note else ""))
                self.log.append(dict(stage=s, ok=True, seconds=round(dt, 1), note=note))
            except StageError as e:
                print(f"FAILED\n{e}")
                self.log.append(dict(stage=s, ok=False, error=str(e)[-2000:]))
                ok = False
                break
        json.dump(dict(stages=self.log, calib=self.calib, results=self.results, data=self.data, ok=ok),
                  open(os.path.join(self.results, "pipeline_run.json"), "w"), indent=1)
        return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["all"], help=f"stages or groups: {list(GROUPS)} or {ORDER}")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "flox_challenge_a_pixel_to_gps"))
    ap.add_argument("--calib", default=os.path.join(ROOT, "calib"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--frames", default=os.path.join(ROOT, "data", "flox_frames"))
    ap.add_argument("--n_samples", type=int, default=200, help="uncertainty: noisy runs per foot point")
    ap.add_argument("--force", action="store_true", help="redo cached stages (frames)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    ok = Pipeline(a).go(expand(a.stages))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
