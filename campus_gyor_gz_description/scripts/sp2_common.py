"""Shared helpers for the Science Park II simulator data (ScienceParkII_kozlekedesi_szimulator).

The simulator's data.js (window.SP_DATA) stores OSM-derived geometry in local
metres (decimetre integers): x = (lon - lon0) * kx, y = (lat - lat0) * ky.
sim_to_map_affine() maps that frame to the map frame of the PCD / lanelet2 maps
(UTM 33N minus map_gyor_0 = 697237, 5285644), exact to ~0.1 m over the campus;
the remaining local error of the OSM data (1-3 m) is corrected per building by
generate_buildings.py, which also stores a smooth displacement field that the
ground colouring uses.
"""

import json
import math

import numpy as np

MAP_ORIGIN = (697237.0, 5285644.0)  # map_gyor_0, UTM zone 33N


def load_sim_data(path):
    """data.js (or a plain JSON) -> dict"""
    s = open(path, encoding="utf-8").read()
    return json.loads(s[s.index("{"):s.rindex("}") + 1])


def utm(lat, lon, zone=33):
    """WGS84 -> UTM (Snyder's series), metres."""
    a = 6378137.0
    f = 1 / 298.257223563
    k0 = 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    lat, lon = math.radians(lat), math.radians(lon)
    lon0 = math.radians(zone * 6 - 183)
    N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    T = math.tan(lat) ** 2
    C = ep2 * math.cos(lat) ** 2
    A = math.cos(lat) * (lon - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * lat)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * lat)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * lat))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000
    y = k0 * (M + N * math.tan(lat) * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A ** 4 / 24
                                       + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6 / 720))
    return x, y


def sim_to_map_affine(meta):
    """3x2 matrix M: [x y 1] @ M = map xy (least squares on a grid over the sim area)."""
    lat0, lon0, kx, ky = meta["lat0"], meta["lon0"], meta["kx"], meta["ky"]
    src, dst = [], []
    for x in np.linspace(-1000, 1000, 5):
        for y in np.linspace(-1000, 1000, 5):
            E, N = utm(lat0 + y / ky, lon0 + x / kx)
            src.append((x, y))
            dst.append((E - MAP_ORIGIN[0], N - MAP_ORIGIN[1]))
    A = np.c_[np.array(src), np.ones(len(src))]
    M, *_ = np.linalg.lstsq(A, np.array(dst), rcond=None)
    return M


def to_map(flat_dm, M):
    """flat decimetre list [x0, y0, x1, y1, ...] -> (n, 2) map coordinates"""
    p = np.asarray(flat_dm, float).reshape(-1, 2) / 10.0
    return np.c_[p, np.ones(len(p))] @ M


class Displacement:
    """Smooth 2D displacement field from the per-building fits (Gaussian weighted mean)."""

    def __init__(self, centres, shifts, sigma=40.0, prior_weight=0.3):
        self.c = np.asarray(centres, float).reshape(-1, 2)
        self.s = np.asarray(shifts, float).reshape(-1, 2)
        self.sigma, self.w0 = sigma, prior_weight

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        if len(self.c) == 0:
            return np.zeros_like(xy)
        out = np.zeros_like(xy)
        for i in range(0, len(xy), 20000):
            q = xy[i:i + 20000]
            d2 = ((q[:, None, :] - self.c[None]) ** 2).sum(-1)
            w = np.exp(-d2 / (2 * self.sigma ** 2))
            out[i:i + 20000] = (w @ self.s) / (w.sum(1, keepdims=True) + self.w0)
        return out

    def save(self, path):
        np.savez(path, centres=self.c, shifts=self.s, sigma=self.sigma, prior_weight=self.w0)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["centres"], z["shifts"], float(z["sigma"]), float(z["prior_weight"]))


# road classes of the simulator: P primary, S secondary, T tertiary, R residential,
# V service, D track; surface width [m] (SP.drawStatic)
ROAD_W = {"P": 9, "S": 8, "T": 7, "R": 5.8, "V": 3.6, "D": 5}


def sim_road_area(d, M, disp=None, kinds="PSTRVD", extra=0.0):
    """Union of the simulator's road surfaces (bridges included) in the map frame."""
    import shapely
    from shapely.geometry import LineString
    parts = []
    for r in d["roads"]:
        if r["k"] not in kinds:
            continue
        P = to_map(r["p"], M)
        if disp is not None:
            P = P + disp(P)
        if len(P) >= 2:
            parts.append(LineString(P).buffer(ROAD_W[r["k"]] / 2 + extra))
    return shapely.unary_union(parts)


def obj_xy_area(paths):
    """Union of the triangles of OBJ meshes, projected to xy (missing files are skipped)."""
    import os
    import shapely
    tris = []
    for path in paths:
        if not os.path.exists(path):
            continue
        V, F = [], []
        for line in open(path):
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:3]])
            elif line.startswith("f "):
                F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
        if F:
            T = np.array(V)[np.array(F)]
            tris.append(shapely.polygons(T))
    if not tris:
        return shapely.Polygon()
    T = np.concatenate(tris)
    return shapely.unary_union(T[shapely.area(T) > 1e-6])
