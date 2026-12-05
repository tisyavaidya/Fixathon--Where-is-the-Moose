"""Installation guide from error simulation: how high and how tilted should a Flox edge camera be?

    python extras/install_guide.py            # or: uv run python extras/install_guide.py

For every mounting (height 1.0-3.0 m x downward tilt 0-20 deg) a deer's foot point is placed on FLAT ground
straight ahead of the camera at 5..60 m, projected into the image with OUR lens model (calib/lens.json,
geometry.camera.Camera), and mapped back to the ground 500 times with the SAME error model our 90 % regions use
(scripts/uncertainty.py, with the sigmas scripts/pipeline.py passes to it):

    pixel    u, v += N(0, sigma_px)                      3 px
    tilt     v += f * N(0, sigma_tilt)                   0.5 deg   (pipeline: max(fitted std, 0.5))
    height   offset from the camera *= 1 + N(0, s_h)     10 %      (pipeline: max(fitted std / h, 0.10))
    heading  offset rotated about the camera N(0, s_hd)  10 deg    (pipeline: 10 without landmarks, 2 with)

scripts/uncertainty.py is a command-line script with no importable function, so its four perturbation lines are
mirrored here (see _perturb); the lens, projection and ground intersection are the repo's own code. Samples that
land at or above the horizon or outside the lens circle count as an infinite error.

"90 % error" = 90th percentile of the distance between the mapped dot and the true foot point. Usable range =
farthest distance d such that the 90 % error stays under the threshold for every distance from 5 m up to d.
The heading scenario is run twice: 10 deg (our cameras today: Flox's recorded heading) and 2 deg (what the
pipeline assumes once landmarks are fitted).

Outputs (extras/out/): install_error_vs_distance.png, install_table.csv, install_recommendation.md
Assumes flat ground, no lens-model error beyond sigma_tilt/sigma_px, a target straight ahead of the camera.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.camera import Camera  # noqa: E402
from geometry.lens import Lens  # noqa: E402

HEIGHTS = (1.0, 1.5, 2.0, 2.5, 3.0)
TILTS = (0.0, 5.0, 10.0, 15.0, 20.0)
DISTS = np.arange(5.0, 60.0 + 1e-9, 1.0)
LAT, LON = 59.412076, 17.466778            # field camera position; irrelevant for flat-ground errors
BLUES = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")   # ordinal ramp, one per height (validated)


def _perturb(cam, u, v, rng, n, s_px, s_tilt_deg, s_h, s_hd_deg):
    """Mirror of scripts/uncertainty.py lines 'du = ... rot = ...' and its re-mapping loop, vectorised.
    u, v: (k,) true pixels -> (k, n) east, north of the perturbed dots (nan = lost)."""
    k = len(u)
    du = rng.normal(0, s_px, (k, n))
    dv = rng.normal(0, s_px, (k, n)) + cam.lens.f * np.radians(rng.normal(0, s_tilt_deg, (k, n)))
    sh = 1 + rng.normal(0, s_h, (k, n))
    rot = np.radians(rng.normal(0, s_hd_deg, (k, n)))
    pu, pv = u[:, None] + du, v[:, None] + dv
    e, nn = cam.pixel_to_ground(pu, pv)
    lost = ~cam.lens.inside(pu, pv) | ~np.isfinite(e)            # geo.py masks outside the lens circle too
    x, y = (e - cam.de) * sh, (nn - cam.dn) * sh
    c, s = np.cos(rot), np.sin(rot)
    X, Y = cam.de + c * x + s * y, cam.dn - s * x + c * y        # clockwise = compass, as in uncertainty.py
    X[lost] = np.nan
    Y[lost] = np.nan
    return X, Y


def simulate(lens, height, tilt, s_hd_deg, a, seed):
    cam = Camera("SIM", LAT, LON, 0.0, lens, heading=0.0, tilt=tilt, roll=0.0, height=height, de=0.0, dn=0.0)
    u, v = cam.local_to_pixel(np.zeros_like(DISTS), DISTS, 0.0)      # true foot points straight ahead (north)
    visible = lens.inside(u, v) & (u >= 0) & (u < 1920) & (v >= 0) & (v < 1080)
    rng = np.random.default_rng(seed)
    X, Y = _perturb(cam, u, v, rng, a.n, a.sigma_px, a.sigma_tilt_deg, a.sigma_height, s_hd_deg)
    err = np.hypot(X - 0.0, Y - DISTS[:, None])
    err = np.where(np.isfinite(err), err, np.inf)
    p90 = np.quantile(err, 0.90, axis=1, method="higher")             # 'higher': no inf-inf interpolation
    p90 = np.where(visible, p90, np.inf)
    return p90, visible


def usable_range(p90, limit):
    ok = p90 < limit
    if not ok[0]:
        return 0.0
    bad = np.where(~ok)[0]
    return float(DISTS[-1] if len(bad) == 0 else DISTS[bad[0] - 1])


def fmt_err(x):
    return "inf" if not np.isfinite(x) else round(float(x), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lens", default=os.path.join(ROOT, "calib", "lens.json"))
    ap.add_argument("--n", type=int, default=500, help="Monte Carlo runs per setting and distance")
    ap.add_argument("--sigma_px", type=float, default=3.0)
    ap.add_argument("--sigma_tilt_deg", type=float, default=0.5)
    ap.add_argument("--sigma_height", type=float, default=0.10, help="relative, as in scripts/uncertainty.py")
    ap.add_argument("--sigma_heading_deg", type=float, default=10.0)
    ap.add_argument("--sigma_heading_landmarks_deg", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "extras", "out"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lens = Lens.load(a.lens)

    scen = (("hd10", a.sigma_heading_deg), ("hd2", a.sigma_heading_landmarks_deg))
    res = {}                                              # (h, t, scenario) -> p90 array
    for hi, h in enumerate(HEIGHTS):
        for ti, t in enumerate(TILTS):
            for si, (key, s_hd) in enumerate(scen):
                # same random draws for every tilt of a height (common random numbers): tilt differences are geometry, not noise
                res[(h, t, key)], vis = simulate(lens, h, t, s_hd, a, a.seed + 1000 * hi + si)

    rows = []
    for h in HEIGHTS:
        for t in TILTS:
            p10, p2 = res[(h, t, "hd10")], res[(h, t, "hd2")]
            i10, i20, i40 = (int(np.where(DISTS == d)[0][0]) for d in (10, 20, 40))
            rows.append(dict(height_m=h, tilt_deg=t,
                             range_3m=usable_range(p10, 3.0), range_5m=usable_range(p10, 5.0),
                             range_3m_heading2=usable_range(p2, 3.0), range_5m_heading2=usable_range(p2, 5.0),
                             err90_10m=fmt_err(p10[i10]), err90_20m=fmt_err(p10[i20]), err90_40m=fmt_err(p10[i40]),
                             err90_20m_heading2=fmt_err(p2[i20]), err90_40m_heading2=fmt_err(p2[i40])))
    with open(os.path.join(a.out, "install_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def best(h, key):        # tilt with the longest 3 m range, then 5 m range, then lowest error out to 30 m
        r3, r5 = ("range_3m", "range_5m") if key == "hd10" else ("range_3m_heading2", "range_5m_heading2")
        cand = [r for r in rows if r["height_m"] == h]
        near = lambda r: float(np.mean(np.minimum(res[(h, r["tilt_deg"], key)][DISTS <= 30], 1e3)))
        return max(cand, key=lambda r: (r[r3], r[r5], -near(r)))

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    titles = {"hd10": f"Heading known to ±{a.sigma_heading_deg:g}° (our cameras today)",
              "hd2": f"Heading known to ±{a.sigma_heading_landmarks_deg:g}° (after fitting landmarks)"}
    for ax, (key, _) in zip(axes, scen):
        for h, col in zip(HEIGHTS, BLUES):
            b = best(h, key)
            y = res[(h, b["tilt_deg"], key)]
            y = np.where(np.isfinite(y), y, np.nan)
            ax.plot(DISTS, y, color=col, lw=2, label=f"{h:g} m, tilt {b['tilt_deg']:g}°")
            last = np.where(np.isfinite(y) & (y < 20))[0]
            if len(last):
                j = last[-1]
                ax.annotate(f"{h:g} m", (DISTS[j], y[j]), xytext=(4, 0), textcoords="offset points",
                            fontsize=8, color="#333", va="center")
        for lim in (3, 5):
            ax.axhline(lim, color="#999", lw=1, ls="--")
            ax.text(5.3, lim + 0.25, f"{lim} m", fontsize=8, color="#666")
        ax.set_title(titles[key], fontsize=10.5, loc="left")
        ax.set_xlabel("Distance of the animal from the camera (m)")
        ax.set_xlim(5, 62)
        ax.set_ylim(0, 20)
        ax.grid(color="#eee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("90 % map-position error (m)")
    axes[1].legend(title="Height, best tilt", fontsize=8.5, title_fontsize=8.5, frameon=False, loc="upper left")
    fig.text(0.01, 0.005, "Each line uses the tilt with the longest range for that height; tilts 0-20° give nearly the "
             "same curve (see install_table.csv).", fontsize=8, color="#666")
    fig.suptitle(f"Flat-ground simulation, our lens (f = {lens.f:.0f} px) and noise model "
                 f"(±{a.sigma_px:g} px, tilt ±{a.sigma_tilt_deg:g}°, height ±{100 * a.sigma_height:g} %), "
                 f"{a.n} runs per point", fontsize=9.5, color="#444", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(a.out, "install_error_vs_distance.png"), dpi=150)

    # ------------------------------------------------------------------ recommendation
    b10 = {h: best(h, "hd10") for h in HEIGHTS}
    b2 = {h: best(h, "hd2") for h in HEIGHTS}
    # how much does tilt matter? spread of the usable range over the tilts, per height
    spread = max(max(r[k] for r in rows if r["height_m"] == h) - min(r[k] for r in rows if r["height_m"] == h)
                 for h in HEIGHTS for k in ("range_3m", "range_5m", "range_3m_heading2", "range_5m_heading2"))
    top10 = max(b10.values(), key=lambda r: (r["range_3m"], r["range_5m"]))
    top2 = max(b2.values(), key=lambda r: (r["range_3m_heading2"], r["range_5m_heading2"], r["height_m"] == 2.0))
    hd, hl = a.sigma_heading_deg, a.sigma_heading_landmarks_deg
    tilt_txt = (f"Tilt between 0 and 20° changes the usable range by at most {spread:g} m: on flat ground with our "
                "lens it decides what is in view, not how accurate a dot is. Tilt it so the paths you care about "
                "are in the frame" if spread <= 2 else
                f"Tilt matters: up to {spread:g} m of usable range between 0 and 20° (see the table)")
    lines = [
        f"- Measure the heading when installing (landmarks or a compass sighting, ±{hl:g}°). With only ±{hd:g}° "
        f"(our cameras today) the 90 % error passes 3 m by {top10['range_3m']:g} m and 5 m by {top10['range_5m']:g} m "
        "at any height or tilt: the sideways error grows with distance.",
        f"- Then mount at {top2['height_m']:g} m: under 3 m error up to {top2['range_3m_heading2']:g} m and under 5 m "
        f"up to {top2['range_5m_heading2']:g} m. At Flox's usual 2 m: {b2[2.0]['range_3m_heading2']:g} m and "
        f"{b2[2.0]['range_5m_heading2']:g} m; at 1 m: {b2[1.0]['range_3m_heading2']:g} m and {b2[1.0]['range_5m_heading2']:g} m.",
        f"- {tilt_txt}.",
        "- Assumes flat ground, an animal straight ahead and our noise model "
        f"(±{a.sigma_px:g} px foot point, tilt ±{a.sigma_tilt_deg:g}°, height ±{100 * a.sigma_height:g} %, "
        f"{a.n} runs per point); slopes, occlusion and box errors above 3 px are not included.",
    ]
    md = "# Installation recommendation (simulated)\n\n" + "\n".join(lines) + \
         "\n\nFull grid: `install_table.csv`; curves: `install_error_vs_distance.png`.\n"
    open(os.path.join(a.out, "install_recommendation.md"), "w").write(md)
    print("\n".join(lines))
    print(f"\nwrote {a.out}/install_error_vs_distance.png, install_table.csv, install_recommendation.md")


if __name__ == "__main__":
    main()
