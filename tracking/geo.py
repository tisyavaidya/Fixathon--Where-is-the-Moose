"""Coordinate conversions: WGS84 lat/lon <-> SWEREF 99 TM (EPSG:3006) / UTM, pure numpy
(Lantmäteriet's Gauss-Krüger formulas). Other CRSs fall back to pyproj."""
from __future__ import annotations
import math
import numpy as np


# ------------------------------------------------- transverse Mercator (GRS80)
_A_GRS80 = 6378137.0
_F_GRS80 = 1 / 298.257222101

SWEREF99TM = dict(lon0=15.0, k0=0.9996, fn=0.0, fe=500000.0)


def utm(zone: int) -> dict:
    return dict(lon0=zone * 6 - 183.0, k0=0.9996, fn=0.0, fe=500000.0)


def _consts():
    a, f = _A_GRS80, _F_GRS80
    e2 = f * (2 - f)
    n = f / (2 - f)
    a_roof = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    return e2, n, a_roof


def wgs84_to_tm(lat, lon, p: dict = SWEREF99TM):
    """lat/lon (deg) -> (E, N) metres."""
    e2, n, ar = _consts()
    lat = np.radians(np.asarray(lat, float))
    lon = np.radians(np.asarray(lon, float))
    A = e2
    B = (5 * e2**2 - e2**3) / 6
    C = (104 * e2**3 - 45 * e2**4) / 120
    D = 1237 * e2**4 / 1260
    b1 = n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180
    b2 = 13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440
    b3 = 61 * n**3 / 240 - 103 * n**4 / 140
    b4 = 49561 * n**4 / 161280
    s = np.sin(lat)
    phis = lat - s * np.cos(lat) * (A + B * s**2 + C * s**4 + D * s**6)
    dl = lon - math.radians(p["lon0"])
    xi = np.arctan(np.tan(phis) / np.cos(dl))
    eta = np.arctanh(np.cos(phis) * np.sin(dl))
    k = p["k0"] * ar
    N = k * (xi + b1 * np.sin(2 * xi) * np.cosh(2 * eta) + b2 * np.sin(4 * xi) * np.cosh(4 * eta)
             + b3 * np.sin(6 * xi) * np.cosh(6 * eta) + b4 * np.sin(8 * xi) * np.cosh(8 * eta)) + p["fn"]
    E = k * (eta + b1 * np.cos(2 * xi) * np.sinh(2 * eta) + b2 * np.cos(4 * xi) * np.sinh(4 * eta)
             + b3 * np.cos(6 * xi) * np.sinh(6 * eta) + b4 * np.cos(8 * xi) * np.sinh(8 * eta)) + p["fe"]
    return E, N


def tm_to_wgs84(E, N, p: dict = SWEREF99TM):
    """(E, N) metres -> lat, lon (deg)."""
    e2, n, ar = _consts()
    E = np.asarray(E, float)
    N = np.asarray(N, float)
    d1 = n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360
    d2 = n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440
    d3 = 17 * n**3 / 480 - 37 * n**4 / 840
    d4 = 4397 * n**4 / 161280
    As = e2 + e2**2 + e2**3 + e2**4
    Bs = -(7 * e2**2 + 17 * e2**3 + 30 * e2**4) / 6
    Cs = (224 * e2**3 + 889 * e2**4) / 120
    Ds = -(4279 * e2**4) / 1260
    k = p["k0"] * ar
    xi = (N - p["fn"]) / k
    eta = (E - p["fe"]) / k
    xp = (xi - d1 * np.sin(2 * xi) * np.cosh(2 * eta) - d2 * np.sin(4 * xi) * np.cosh(4 * eta)
          - d3 * np.sin(6 * xi) * np.cosh(6 * eta) - d4 * np.sin(8 * xi) * np.cosh(8 * eta))
    ep = (eta - d1 * np.cos(2 * xi) * np.sinh(2 * eta) - d2 * np.cos(4 * xi) * np.sinh(4 * eta)
          - d3 * np.cos(6 * xi) * np.sinh(6 * eta) - d4 * np.cos(8 * xi) * np.sinh(8 * eta))
    phis = np.arcsin(np.sin(xp) / np.cosh(ep))
    dl = np.arctan(np.sinh(ep) / np.cos(xp))
    s = np.sin(phis)
    lat = phis + s * np.cos(phis) * (As + Bs * s**2 + Cs * s**4 + Ds * s**6)
    lon = math.radians(p["lon0"]) + dl
    return np.degrees(lat), np.degrees(lon)


# ------------------------------------------------- generic CRS helpers
_UTM_EPSG = {f"EPSG:{c}": z for z in range(28, 39) for c in (32600 + z, 25800 + z)}


def crs_to_wgs84(E, N, crs: str = "EPSG:3006"):
    crs = crs.upper()
    if crs in _UTM_EPSG:
        return tm_to_wgs84(E, N, utm(_UTM_EPSG[crs]))
    if crs == "EPSG:3006":
        return tm_to_wgs84(E, N, SWEREF99TM)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(E, N)
    return lat, lon


def wgs84_to_crs(lat, lon, crs: str = "EPSG:3006"):
    crs = crs.upper()
    if crs in _UTM_EPSG:
        return wgs84_to_tm(lat, lon, utm(_UTM_EPSG[crs]))
    if crs == "EPSG:3006":
        return wgs84_to_tm(lat, lon, SWEREF99TM)
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
