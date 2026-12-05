"""Tracking in *map* coordinates (metres): constant-velocity Kalman filter +
greedy nearest-neighbour association. Output heading (compass degrees, 0 = N)
and speed (m/s). Tracking on the map rather than in the image means speed is
physical and gating can use metres."""
from __future__ import annotations
import math
import numpy as np


class Track:
    _next = 1

    def __init__(self, xy, t, R):
        self.id = Track._next; Track._next += 1
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], 4.0, 4.0])
        self.t = t
        self.hits, self.misses = 1, 0
        self.history = [(t, xy[0], xy[1])]

    def predict(self, t, q=0.5):
        dt = max(t - self.t, 1e-3)
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ (q**2 * np.eye(2)) @ G.T
        self.t = t

    def update(self, xy, R):
        Hm = np.eye(2, 4)
        S = Hm @ self.P @ Hm.T + R
        Kg = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ (np.asarray(xy) - Hm @ self.x)
        self.P = (np.eye(4) - Kg @ Hm) @ self.P
        self.hits += 1; self.misses = 0
        self.history.append((self.t, self.x[0], self.x[1]))

    @property
    def speed(self):
        return float(math.hypot(self.x[2], self.x[3]))

    @property
    def heading_deg(self):
        return float(math.degrees(math.atan2(self.x[2], self.x[3])) % 360)


class MapTracker:
    def __init__(self, gate_m=6.0, max_misses=10, q=0.5):
        self.tracks: list[Track] = []
        self.assigned: dict[int, Track] = {}
        self.gate, self.max_misses, self.q = gate_m, max_misses, q

    def step(self, t, dets):
        """dets: list of (E, N, cov2x2). Returns active tracks.
        After the call, self.assigned maps each detection index to the track it updated or started."""
        for tr in self.tracks:
            tr.predict(t, self.q)
        self.assigned = {}
        unused = list(range(len(dets)))
        pairs = sorted(((np.hypot(*(np.array(d[:2]) - tr.x[:2])), ti, di)
                        for ti, tr in enumerate(self.tracks) for di, d in enumerate(dets)))
        used_t = set()
        for dist, ti, di in pairs:
            if dist > self.gate or ti in used_t or di not in unused:
                continue
            R = dets[di][2] + np.eye(2) * 0.25
            self.tracks[ti].update(dets[di][:2], R)
            self.assigned[di] = self.tracks[ti]
            used_t.add(ti); unused.remove(di)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.misses += 1
        for di in unused:
            self.tracks.append(Track(dets[di][:2], t, dets[di][2] + np.eye(2) * 0.25))
            self.assigned[di] = self.tracks[-1]
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]
        return self.tracks
