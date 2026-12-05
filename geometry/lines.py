"""Snap roughly clicked lines (trunks, tree line, field edges) onto the image.

A few rough clicks along a trunk are enough: the polyline is densified, and at every sample
the point is moved along the local normal to the darkest ridge (trunk centre: mode='ridge')
or the strongest edge (mode='edge', e.g. the base of the far tree line against the field).
Points that disagree with a smooth curve through the rest are dropped.
"""
from __future__ import annotations

import numpy as np


def _densify(P, step):
    P = np.asarray(P, float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        for t in np.linspace(0, 1, n + 1)[1:]:
            out.append(a + t * (b - a))
    return np.array(out)


def _bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def snap_polyline(gray, rough, mode="ridge", search=20, step=8, sigma=2.5, polarity=None, tol=3.0):
    """Refine a rough polyline. gray: 2-D float image. Returns (points (n,2), report dict).

    mode='ridge': darkest point across the line (trunk centre; polarity='bright' for a
    bright ridge, e.g. a snowy trunk). mode='edge': strongest intensity step across the line
    (polarity 'dark_above' = dark above / bright below like trees over a field)."""
    import cv2
    g = cv2.GaussianBlur(np.asarray(gray, np.float32), (0, 0), sigma)
    S = _densify(rough, step)
    # local direction from the rough polyline
    tang = np.gradient(S, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    offs = np.arange(-search, search + 1, 0.5)
    out = []
    for p, nv in zip(S, nrm):
        xs, ys = p[0] + offs * nv[0], p[1] + offs * nv[1]
        prof = _bilinear(g, xs, ys)
        if mode == "ridge":
            score = prof if polarity != "bright" else -prof
            j = int(np.argmin(score))
            # sub-sample peak by a parabola
            if 0 < j < len(prof) - 1:
                a, b, c = score[j - 1], score[j], score[j + 1]
                den = a - 2 * b + c
                dj = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            else:
                dj = 0.0
            if j in (0, len(prof) - 1):
                continue
        else:
            d = np.gradient(prof)
            if polarity == "dark_above":
                # normal points 'down-ish' when the line is drawn left -> right
                d = d if nv[1] > 0 else -d
                j = int(np.argmax(d))
            elif polarity == "bright_above":
                d = -d if nv[1] > 0 else d
                j = int(np.argmax(d))
            else:
                j = int(np.argmax(np.abs(d)))
            dj = 0.0
            if j in (0, len(prof) - 1):
                continue
        o = offs[j] + dj * (offs[1] - offs[0])
        out.append(p + o * nv)
    P = np.array(out)
    if len(P) < 4:
        return P, dict(n=len(P), dropped=0)
    # outlier rejection against a smooth curve (parameter = arc length along the rough line)
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    keep = np.ones(len(P), bool)
    for _ in range(3):
        cx = np.polyfit(t[keep], P[keep, 0], 3)
        cy = np.polyfit(t[keep], P[keep, 1], 3)
        res = np.hypot(np.polyval(cx, t) - P[:, 0], np.polyval(cy, t) - P[:, 1])
        new = res < max(tol, 2.5 * np.median(res[keep]))
        if (new == keep).all():
            break
        keep = new
    return P[keep], dict(n=int(keep.sum()), dropped=int((~keep).sum()),
                         curve_rms_px=round(float(np.sqrt(np.mean(res[keep] ** 2))), 2))
