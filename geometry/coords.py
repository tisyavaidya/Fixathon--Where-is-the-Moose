"""WGS84 lat/lon <-> SWEREF 99 TM (EPSG:3006), the shared ground frame of the team contract."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _tf(src, dst):
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def latlon_to_sweref(lat, lon):
    """-> (E, N) metres in EPSG:3006."""
    E, N = _tf("EPSG:4326", "EPSG:3006").transform(np.asarray(lon, float), np.asarray(lat, float))
    return E, N


def sweref_to_latlon(E, N):
    """-> (lat, lon) degrees."""
    lon, lat = _tf("EPSG:3006", "EPSG:4326").transform(np.asarray(E, float), np.asarray(N, float))
    return lat, lon
