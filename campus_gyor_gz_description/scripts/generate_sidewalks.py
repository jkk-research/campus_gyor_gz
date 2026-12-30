#!/usr/bin/env python3
"""Sidewalks, footpaths and cycle paths as light strips (model campus_gyor_sidewalks).

Lines and types: OpenStreetMap (data/footways.json, (c) OpenStreetMap contributors, ODbL).
Position and width: fitted to the lidar where the ground cloud shows the paving
(paving and asphalt reflect much less than grass); elsewhere the OSM width or a default.
In a few places the lines are measured at the kerbs (dorm_parking.py).
Look (light paving with a kerb, red cycle strip, red apron around the roundabout
islands): after photos and Street View, looked at only, nothing is copied from there.

OSM ways that go on in each other are built as one strip (chains): one width, the cycle
strip on one side. Beside a road the strip follows the lanelet edge at a constant distance,
as straights and smooth arcs (steady, lay); the ramps of the Jedlik bridge get the
section of the bridge (RAMPS). The ends run up to the asphalt or into the
next strip and are cut along its edge.

Low poly: a strip has a cross-section only where its line, width or height
changes by more than TOL; no textures, visual only (the ground has the collision).

The centre lines go to data/sidewalk_lines.json, for the people who walk there (generate_paths.py).

  generate_sidewalks.py --pcd pointcloud_map_2026_07_20_only_ground.pcd --lanelet lanelet2_map_2026_12_03.osm
  generate_sidewalks.py --overpass answer.json    # data/footways.json anew, see QUERY
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dorm_parking as PARK  # noqa: E402
import uveges_yard as YARD  # noqa: E402
from generate_borozo import MOUTH  # noqa: E402
from generate_street_details import BRIDGE, ENTRANCE, ENTRANCE_CUT, SQUARE  # noqa: E402
from generate_traffic_lanes import read_ground, read_lanelets, read_obj  # noqa: E402
from simplify_road import Heights, read  # noqa: E402
from sp2_common import MAP_ORIGIN, utm  # noqa: E402

ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data", "footways.json")
LINES = os.path.join(ROOT, "data", "sidewalk_lines.json")
QUERY = '[out:json];way["highway"](47.688,17.618,47.700,17.638);out body geom;'

TOP = 0.13          # [m] above the ground mesh (the road paint ends at 0.08)
FLAT = 0.09         # the same for paths away from the road: flush with the grass, no kerb faces
KERB_DIST = 5.0     # a strip this close to a lanelet gets a kerb
SKIRT = 0.25        # height of the kerb faces, down into the ground
TOL = 0.05          # tolerance of the simplification, height
SIDE_TOL = 0.05     # the same sideways
LEVEL = 0.02        # a strip that runs into another one lies this much lower: no flicker on the overlap
CURB_RAMP = 1.2     # lowered kerb where a path meets the road: length
CURB_END = 0.05     # and height above the ground at its end (asphalt: 0.04)
SMOOTH = 2.5        # sigma of the centre line before it is laid beside the road
BEND = 4.0          # [m] waves shorter than about 2 pi times this are taken out of the line
BESIDE = 7.0        # a strip this close to the lanelets and parallel to them follows their edge
RUN = 12.0          # for at least this long
JUMP = 5.0          # [m2 m] error a constant distance may have before a new one is started
VERGE = 0.6         # grass between asphalt and sidewalk narrower than this is paved
EXTEND = 6.0        # an end this close to the asphalt or to another strip is drawn up to it
STEP = 1.0          # sampling along the lines
RES = 0.25          # masks
ROAD_GAP = 0.3      # free strip beside the lanelets
PAVED = 55.0        # lidar intensity: paving below, grass above
GRASSY = 50.0       # mean over the width of a strip: above this it lies on grass, not on paving
TWIN = 4.0          # a strip on grass this close to a paved one is the same path mapped twice
REACH = 6.0         # so far beside the OSM line the paved band is looked for
WIDTH = {"walk": 2.0, "cycle": 1.6, "both": 3.6}
RANGE = {"walk": (1.4, 4.0), "cycle": (1.4, 2.2), "both": (2.6, 6.0)}
SIDE_WIDTH = 1.8    # sidewalk known only as a tag of the road
# streets with a sidewalk on both sides that OSM does not tag (Szarvas utca, Leibstueck Maria utca)
OBSERVED = {187924871: "LR", 288089373: "LR", 102432333: "LR"}
# apron of the roundabout islands: centre, inner and outer radius (lidar: height and intensity profile)
APRONS = [((-14.05, -169.3), 6.7, 8.5), ((93.6, 14.5), 13.0, 15.3), ((-300.3, -506.1), 8.75, 11.0)]
# Jedlik bridge: its sidewalks go on along the ramps until s (frame of BRIDGE) on the south-east and the north-west side,
# where the paths of the map take over (OSM has them as part of the bridge; seams and width: lidar)
CHANGE = 14.0       # [m] the section of the bridge changes over into that of the path within this length
RAMPS = [(-74.0, 74.5), (-74.0, 77.0)]
COLOURS = {"paving": (0.72, 0.70, 0.66), "red": (0.66, 0.36, 0.32), "kerb": (0.60, 0.59, 0.57)}


def extract(path):
    """Overpass answer -> data/footways.json (map frame, decimetres)."""
    out = []
    for e in json.load(open(path))["elements"]:
        t = e.get("tags", {})
        h, foot = t.get("highway"), t.get("footway")
        if e["type"] != "way" or not h or t.get("indoor") or t.get("covered") or t.get("bridge") or t.get("tunnel"):
            continue
        P = np.array([utm(q["lat"], q["lon"]) for q in e["geometry"]]) - MAP_ORIGIN
        if P[:, 0].max() < -850 or P[:, 0].min() > 280 or P[:, 1].max() < -800 or P[:, 1].min() > 340:
            continue
        r = {"id": e["id"], "p": [int(v) for v in np.round(P * 10).ravel()]}
        if h in ("footway", "pedestrian") or (h == "path" and t.get("surface") in ("asphalt", "paving_stones")):
            r["k"] = "both" if t.get("segregated") else "walk"
        elif h == "cycleway":
            r["k"] = "both" if t.get("segregated") else "cycle"
        else:
            both = t.get("sidewalk:both") or (t.get("sidewalk") if t.get("sidewalk") not in ("left", "right") else None)
            L = t.get("sidewalk:left", both) in ("yes", "both") or t.get("sidewalk") == "left"
            R = t.get("sidewalk:right", both) in ("yes", "both") or t.get("sidewalk") == "right"
            r["k"] = "road"
            r["side"] = OBSERVED.get(e["id"], "L" * L + "R" * R)
            if not r["side"]:
                continue
        if P[0].tolist() == P[-1].tolist() and h == "pedestrian":
            continue            # squares are areas, not lines
        if "width" in t:
            r["w"] = float(t["width"])
        if t.get("oneway") == "yes":
            r["o"] = 1
        if foot == "crossing" or t.get("cycleway") == "crossing":
            r["x"] = 1
        out.append(r)
    with open(DATA, "w") as f:
        f.write('{"source": "(c) OpenStreetMap contributors, ODbL 1.0", "frame": "map, decimetres", "ways": [\n'
                + ",\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n]}\n")
    print(f"wrote {DATA}: {len(out)} ways")


class Grid:
    def __init__(self, x0, y0, w, h, res):
        self.x0, self.y0, self.res, self.shape = x0, y0, res, (int(h / res), int(w / res))

    def polys(self, polys):
        """Mask of the cells covered by polygons."""
        m = np.zeros(self.shape, np.uint8)
        for P in polys:
            cv2.fillPoly(m, [np.round((np.asarray(P) - (self.x0, self.y0)) / self.res * 16 - 8).astype(np.int32)], 1, shift=4)
        return m > 0

    def fill(self, m, polys):
        """Adds polygons to a uint8 mask."""
        for P in polys:
            cv2.fillPoly(m, [np.round((np.asarray(P) - (self.x0, self.y0)) / self.res * 16 - 8).astype(np.int32)], 1, shift=4)

    def at(self, a, xy, out=0):
        c = np.floor((np.asarray(xy) - (self.x0, self.y0)) / self.res).astype(int)
        ok = ((c >= 0) & (c < (self.shape[1], self.shape[0]))).all(-1)
        c = np.where(ok[..., None], c, 0)
        return np.where(ok, a[c[..., 1], c[..., 0]], out)


def intensity(pcd, G):
    """Mean lidar intensity per cell, small gaps filled; NaN where nothing was scanned."""
    with open(pcd, "rb") as f:
        n = 0
        for line in iter(f.readline, b""):
            if line.startswith(b"POINTS"):
                n = int(line.split()[1])
            if line.startswith(b"DATA"):
                assert line.split()[1] == b"binary"
                break
        P = np.fromfile(f, "<f4").reshape(n, -1)
    c = np.floor((P[:, :2] - (G.x0, G.y0)) / G.res).astype(int)
    ok = ((c >= 0) & (c < (G.shape[1], G.shape[0]))).all(1)
    k = c[ok, 1] * G.shape[1] + c[ok, 0]
    size = G.shape[0] * G.shape[1]
    cnt = np.bincount(k, minlength=size).reshape(G.shape).astype(float)
    tot = np.bincount(k, np.minimum(P[ok, 3], 150), minlength=size).reshape(G.shape)
    a, b = ndimage.gaussian_filter(tot, 1.0), ndimage.gaussian_filter(cnt, 1.0)
    return np.where(b > 0.3, a / np.maximum(b, 1e-6), np.nan)


def resample(P, step):
    P = np.asarray(P, float)
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.05]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]


def normals(P):
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]     # left


def smooth(v, n=9):
    v = ndimage.median_filter(v, min(n, 2 * (len(v) // 2) + 1), mode="nearest")
    return ndimage.gaussian_filter1d(v, 2.0, mode="nearest")


def measure(P, N, kind, width, I, blocked, G):
    """Right and left edge (offsets from the line) of the paved band, None where it is not visible."""
    t = np.arange(-6, 6.01, 0.2)
    X = P[:, None] + N[:, None] * t[None, :, None]
    prof, stop = G.at(I, X, np.nan), G.at(blocked, X, True)
    prof = np.where(np.isnan(prof), 0, prof), ~np.isnan(prof)
    k = np.ones(5)
    num = ndimage.convolve1d(prof[0], k, axis=0, mode="nearest")
    den = ndimage.convolve1d(prof[1].astype(float), k, axis=0, mode="nearest")
    lo, hi = RANGE[kind]
    E = np.full((len(P), 2), np.nan)
    for i in range(len(P)):
        paved = (den[i] >= 2) & (num[i] < PAVED * np.maximum(den[i], 1)) & ~stop[i]
        lab, n = ndimage.label(paved)
        best = None
        for j in range(1, n + 1):
            w = np.flatnonzero(lab == j)
            a, b = t[w[0]] - 0.1, t[w[-1]] + 0.1
            off = max(a, -b, 0)         # distance of the line from the band
            if lo <= b - a <= hi and off < 0.8 and abs(a + b) / 2 < 2.0 and (best is None or off < best[0]):
                best = off, a, b
        if best:
            E[i] = best[1:]
    ok = ~np.isnan(E[:, 0])
    share = ok.mean()
    if ok.sum() >= 4 and share > 0.3:
        u = np.arange(len(P))
        E = np.c_[np.interp(u, u[ok], E[ok, 0]), np.interp(u, u[ok], E[ok, 1])]
        return np.c_[smooth(E[:, 0]), smooth(E[:, 1])], share
    return np.tile([-width / 2, width / 2], (len(P), 1)).astype(float), 0.0


def brightness(P, N, E, I, G):
    """Mean lidar intensity across the strip per station, smoothed along it; NaN where not scanned."""
    f = np.linspace(0.1, 0.9, 7)
    v = G.at(I, P[:, None] + N[:, None] * (E[:, :1] + (E[:, 1:] - E[:, :1]) * f)[..., None], np.nan)
    ok = ~np.isnan(v)
    num, den = np.where(ok, v, 0).sum(1), ok.sum(1)
    num, den = (ndimage.convolve1d(q.astype(float), np.ones(5), mode="nearest") for q in (num, den))
    return np.where(den >= 12, num / np.maximum(den, 1), np.nan)


def track(P, N, E, kind, I, blocked, G):
    """Moves the stretches of a strip that lie on grass onto the paved band beside them.

    The band has to be paving between two strips of grass, up to REACH from the line, and
    is followed along the whole way with the least total cost (Viterbi), so a single bad
    station or a crossing path does not pull it away."""
    m = brightness(P, N, E, I, G)
    lab, n = ndimage.label(ndimage.binary_closing(np.nan_to_num(m, nan=0) > GRASSY, iterations=2))
    runs = [np.flatnonzero(lab == j) for j in range(1, n + 1)]
    runs = [r for r in runs if len(r) >= 5]
    if not runs:
        return E, 0
    d = 0.2
    t = np.arange(-REACH - 4, REACH + 4 + d / 2, d)
    X = P[:, None] + N[:, None] * t[None, :, None]
    v, stop = G.at(I, X, np.nan), G.at(blocked, X, True)
    ok = ~np.isnan(v)
    num, den = (ndimage.convolve1d(q.astype(float), np.ones(5), axis=0, mode="nearest") for q in (np.where(ok, v, 0), ok))
    A, B = (np.c_[np.zeros(len(P)), np.cumsum(q, 1)] for q in (num, den))
    S = np.c_[np.zeros(len(P)), np.cumsum(stop, 1)]
    c = np.flatnonzero(np.abs(t) <= REACH + 1e-6)
    cost, half = np.full((len(P), len(c)), np.inf), np.zeros((len(P), len(c)), int)

    def mean(a, b):
        w = B[:, b] - B[:, a]
        return np.where(w >= 2 * (b - a), (A[:, b] - A[:, a]) / np.maximum(w, 1), np.nan)

    for h in range(int(RANGE[kind][0] / 2 / d + 0.5), int(RANGE[kind][1] / 2 / d) + 1):
        q = mean(c - h, c + h + 1)
        side = np.minimum(np.nan_to_num(mean(c - h - 5, c - h - 1), nan=50), np.nan_to_num(mean(c + h + 2, c + h + 6), nan=50))
        k = np.clip((q - 35) / 25, 0, 1) + np.clip((62 - side) / 25, 0, 1)
        k = np.where(np.isnan(q), 1.0, k) + 2.0 * (S[:, c + h + 1] - S[:, c - h] > 0)
        better = k < cost - 0.02
        cost, half = np.where(better, k, cost), np.where(better, h, half)
    cost += 0.02 * np.abs(t[c])
    total, back = cost[0], np.zeros(cost.shape, int)
    for i in range(1, len(P)):
        step = np.stack([np.r_[np.full(max(-o, 0), np.inf), total[max(o, 0):len(c) + min(o, 0)], np.full(max(o, 0), np.inf)] + 0.05 * abs(o)
                         for o in (-2, -1, 0, 1, 2)])
        back[i] = step.argmin(0) - 2
        total = step.min(0) + cost[i]
    j = [int(total.argmin())]
    for i in range(len(P) - 1, 0, -1):
        j.append(j[-1] + back[i, j[-1]])
    j = np.array(j[::-1])
    i = np.arange(len(P))
    s, h = smooth(t[c][j], 5), smooth(half[i, j] * d + d / 2, 25)
    T = np.c_[s - h, s + h]
    after, moved, out = brightness(P, N, T, I, G), 0, E.copy()
    use = np.zeros(len(P))
    for r in runs:
        if not np.nanmean(np.nan_to_num(after[r], nan=99)) < min(PAVED - 7, np.nanmean(m[r]) - 10):
            continue
        a, b = r[0], r[-1]              # up to where both agree, or as long as the band is seen
        while a > 0 and abs(T[a] - E[a]).max() > 0.3 and after[a - 1] < PAVED:
            a -= 1
        while b < len(P) - 1 and abs(T[b] - E[b]).max() > 0.3 and after[b + 1] < PAVED:
            b += 1
        a, b = (0 if a < 4 else a), (len(P) - 1 if b > len(P) - 5 else b)
        use[a:b + 1] = 1
        moved += b - a + 1
    if moved:
        w = np.clip(ndimage.uniform_filter1d(use, 7, mode="nearest"), 0, 1)[:, None]
        out = E * (1 - w) + T * w
    return out, moved


def road_sides(P, N, side, road, wall, G):
    """Strips beside the carriageway of a road that has its sidewalks only as a tag."""
    t = np.arange(0, 11, 0.125)
    for s in side:
        sg = 1 if s == "L" else -1
        on = G.at(road, P[:, None] + N[:, None] * (sg * t)[None, :, None], False)
        good = on[:, :12].any(1)
        edge = np.array([t[np.flatnonzero(r)[-1]] if r.any() else np.nan for r in on])
        ok = good & ~np.isnan(edge) & (edge < 8)
        if ok.sum() < 6:
            continue
        u = np.arange(len(P))
        e = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(smooth(np.interp(u, u[ok], edge[ok]), 15), 7, mode="nearest"), 4.0, mode="nearest") + 0.2
        yield (np.c_[e, e + SIDE_WIDTH] if sg > 0 else np.c_[-e - SIDE_WIDTH, -e]), good


def chains(ways):
    """Joins ways of one kind that go on in each other -> dicts with the line, the flag of the measured
    parts, the width per point and the end points in the original map (they tell where it is attached)."""
    parts = []
    for w in ways:
        osm = np.array(w["p"], float).reshape(-1, 2) / 10
        line = PARK.PATHS.get(w["id"], osm)
        if line is None or w["k"] == "road":
            continue
        line, fixed = np.array(line, float), w["id"] in PARK.PATHS
        if fixed and (line[-1] - line[0]) @ (osm[-1] - osm[0]) < 0:
            line = line[::-1]
        fix = np.full(len(line), fixed)
        if w["id"] in PARK.PARTS:       # a measured part in place of the OSM points beside it
            part = np.array(PARK.PARTS[w["id"]])
            part = part if (line[-1] - line[0]) @ (part[-1] - part[0]) > 0 else part[::-1]
            t = (part[-1] - part[0]) / ((part[-1] - part[0]) ** 2).sum()
            f = (line - part[0]) @ t
            line = np.r_[line[f < 0], part, line[f > 1]]
            fix = np.r_[np.zeros((f < 0).sum(), bool), np.ones(len(part), bool), np.zeros((f > 1).sum(), bool)]
        P = resample(line, STEP)
        if len(P) < 2:
            continue
        near = np.hypot(*(P[:, None] - line[None]).transpose(2, 0, 1)).argmin(1)
        parts.append(dict(ids=[w["id"]], k=w["k"], P=P, fix=fix[near], w=np.where(fix[near], 3.4 if w["k"] == "both" else 1.9, w.get("w", WIDTH[w["k"]])),
                          one=np.full(len(P), bool(w.get("o"))), keep=np.full(len(P), w["id"] in PARK.OSM_LINE), osm=osm))

    def heading(c, end):
        P = c["osm"]
        a, b = (P[0], P[1]) if end == 0 else (P[-1], P[-2])
        return (a - b) / max(np.hypot(*(a - b)), 1e-9)      # out of the way

    def turned(c):
        return {k: (v[::-1] if isinstance(v, np.ndarray) else v) for k, v in c.items()}

    while True:
        ends = {}
        for i, c in enumerate(parts):
            if np.hypot(*(c["osm"][0] - c["osm"][-1])) > 0.05:
                for e in (0, -1):
                    ends.setdefault((c["k"], *np.round(c["osm"][e], 1)), []).append((i, e))
        best = None
        for q in ends.values():
            for x in range(len(q)):
                for y in range(x):
                    if q[x][0] != q[y][0]:
                        straight = -heading(parts[q[x][0]], q[x][1]) @ heading(parts[q[y][0]], q[y][1])
                        if straight > 0.5 and (best is None or straight > best[0]):
                            best = straight, q[x], q[y]
        if best is None:
            return parts
        (i, e), (j, f) = best[1:]
        a = parts[i] if e == -1 else turned(parts[i])
        b = parts[j] if f == 0 else turned(parts[j])
        new = {k: np.concatenate([a[k], b[k][1:]]) for k in ("fix", "w", "one", "keep", "P", "osm")}
        new.update(ids=a["ids"] + b["ids"], k=a["k"])
        parts = [c for k, c in enumerate(parts) if k not in (i, j)] + [new]


def soft(Q, sigma):
    """Smooth line through (n,2) points with the ends kept."""
    m = min(int(4 * sigma), len(Q) - 1)
    pad = np.r_[2 * Q[0] - Q[m:0:-1], Q, 2 * Q[-1] - Q[-2:-m - 2:-1]]
    return ndimage.gaussian_filter1d(pad, sigma, axis=0)[m:m + len(Q)]


def steady(q):
    """Distances along a strip (NaN: not beside a road) -> the same as few straight pieces, mostly constant
    ones: least squares with a price for every new piece (dynamic programming)."""
    out = np.full(len(q), np.nan)
    lab, n = ndimage.label(ndimage.binary_closing(~np.isnan(q), iterations=4))
    for i in (np.flatnonzero(lab == j) for j in range(1, n + 1)):
        if len(i) < RUN / STEP:
            continue
        ok = ~np.isnan(q[i])
        y = ndimage.median_filter(np.interp(i, i[ok], q[i][ok]), 7, mode="nearest")
        x, m = np.arange(len(y), dtype=float), len(y)
        S = np.cumsum(np.r_[[np.zeros(6)], np.c_[np.ones(m), x, x * x, y, x * y, y * y]], 0)
        best, back = np.r_[0, np.full(m, np.inf)], np.zeros(m + 1, int)
        for b in range(1, m + 1):
            k, sx, sxx, sy, sxy, syy = (S[b] - S[:b]).T
            vx, vy, c = sxx - sx * sx / k, syy - sy * sy / k, sxy - sx * sy / k
            slope = np.where(vx > 1, c / np.maximum(vx, 1), 0)
            slope = np.where(np.abs(slope * k) < 0.8, 0, slope)
            e = best[:b] + vy - 2 * slope * c + slope ** 2 * vx + JUMP + np.where(k < RUN / STEP, 3.0, 0)
            back[b] = e.argmin()
            best[b] = e.min()
        b = m
        while b:
            a = back[b]
            if b - a >= RUN / STEP:
                line = np.polyfit(x[a:b], y[a:b], 1) if b - a > 1 else (0, y[a])
                keep = slice(a + (2 if a else 0), b - (2 if b < m else 0))      # room to change over
                out[i[keep]] = np.median(y[a:b]) if abs(line[0]) * (b - a) < 0.8 else np.polyval(line, x[keep])
            b = a
    return out


class Field:
    """Signed distance to a mask (positive outside) with its gradient, read between the cells."""

    def __init__(self, G, mask):
        d = (ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)) * G.res
        self.G, self.d = G, ndimage.gaussian_filter(d.astype(np.float32), 1.5)

    def __call__(self, X):
        x, y = ((X - (self.G.x0, self.G.y0)) / self.G.res - 0.5).T
        f = lambda dx, dy: ndimage.map_coordinates(self.d, [y + dy, x + dx], order=1, mode="nearest")  # noqa: E731
        g = np.c_[f(1, 0) - f(-1, 0), f(0, 1) - f(0, -1)] / (2 * self.G.res)
        return f(0, 0), g


def lay(C, half, want, road, free, firm, pinned):
    """Smooth centre line: as close to C as it can be, at the wanted distance from the road edge where there is
    one, clear of everything in the way, and with a curvature that changes as slowly as possible (straights, arcs
    and easy transitions between them). Gauss-Newton on the points."""
    n = len(C)
    if n < 8:
        return C
    h = np.linalg.norm(np.diff(C, axis=0), axis=1).mean()
    N = normals(C)
    X, i = C.copy(), np.arange(n)
    beside = ~np.isnan(want)
    for _ in range(25):
        rows, cols, val, rhs, m = [], [], [], [], 0

        def add(r, c, v, b):
            nonlocal m
            rows.append(np.asarray(r).ravel() + m)
            cols.append(np.asarray(c).ravel())
            val.append(np.asarray(v, float).ravel())
            rhs.append(np.asarray(b, float))
            m += len(b)

        for k in (0, 1):                # change of curvature
            j = np.arange(n - 3)
            v = np.array([-1.0, 3.0, -3.0, 1.0]) * (BEND / h) ** 3
            add(np.repeat(j, 4), 2 * (j[:, None] + np.arange(4)) + k, np.tile(v, n - 3), np.zeros(n - 3))
        two = np.repeat(i, 2), np.c_[2 * i, 2 * i + 1]
        off = ((X - C) * N).sum(1)
        w = np.where(firm, 3.0, np.where(beside, 0.15, 1.0)) / np.sqrt(np.sqrt(1 + (off / 0.3) ** 2))
        for e, on in ((0, pinned[0]), (-1, pinned[1])):
            w[e] = 100.0 if on else w[e]
        add(*two, N * w[:, None], (C * N).sum(1) * w)
        T = np.c_[N[:, 1], -N[:, 0]]
        add(*two, T * 0.3, (C * T).sum(1) * 0.3)
        now = normals(X)
        d, g = road(X)
        w = np.where(beside, 3.0, 0) * (np.abs((g * now).sum(1)) > 0.7)
        t = np.where(beside, want, 0) + half
        add(*two, g * w[:, None], ((g * X).sum(1) + t - d) * w)
        d, g = free(X)
        w = 6.0 * ((d < half + 0.05) & (d > -1.0) & (np.abs((g * now).sum(1)) > 0.7) & ~firm)
        add(*two, g * w[:, None], ((g * X).sum(1) + half + 0.05 - d) * w)
        A = coo_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), (m, 2 * n)).tocsc()
        new = spsolve(A.T @ A, A.T @ np.concatenate(rhs)).reshape(-1, 2)
        step = np.abs(new - X).max()
        X = X + (new - X) * min(1, 1.5 / max(step, 1e-9))
        if step < 0.01:
            break
    return X


def simplify(Q):
    """Fewest rows of the strip (both edges in 3D) that keep every other one within TOL / SIDE_TOL -> kept rows."""
    n = len(Q)
    chord = np.r_[0, np.cumsum(np.linalg.norm(np.diff((Q[:, :2] + Q[:, 3:5]) / 2, axis=0), axis=1))]
    tol = np.array([SIDE_TOL, SIDE_TOL, TOL] * 2)
    best, back = np.full(n, n + 1), np.zeros(n, int)
    best[0] = 0
    for a in range(n - 1):
        bad = 0
        for b in range(a + 1, n):
            f = (chord[a + 1:b] - chord[a]) / max(chord[b] - chord[a], 1e-9)
            if b - a > 1 and (np.abs(Q[a + 1:b] - Q[a] - (Q[b] - Q[a]) * f[:, None]) > tol).any():
                bad += 1
                if bad > 6:
                    break
            elif best[a] + 1 < best[b]:
                best[b], back[b], bad = best[a] + 1, a, 0
            else:
                bad = 0
    keep = [n - 1]
    while keep[-1]:
        keep.append(back[keep[-1]])
    return keep[::-1]


class Mesh:
    """Indexed mesh with shared vertices; flat normals come from the renderer-friendly split top / kerb."""

    def __init__(self):
        self.v, self.n, self.f = [], [], {k: [] for k in COLOURS}

    def quads(self, A, B, colour, normal=None):
        """Strip between two polylines (n,3), A on the right of B seen along the line and from the front."""
        base = len(self.v)
        n = len(A)
        if normal is None:
            t = np.gradient((A + B) / 2, axis=0)    # one edge alone may stand still on a sharp bend
            m = np.cross(t, B - A)
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        else:
            m = np.tile(normal, (n, 1))
        for a, b, c in zip(A, B, m):
            self.v += [a, b]
            self.n += [c, c]
        for i in range(n - 1):
            a, b, c, d = base + 2 * i, base + 2 * i + 1, base + 2 * i + 2, base + 2 * i + 3
            self.f[colour] += [(a, c, d), (a, d, b)]

    def write(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "sidewalks.mtl"), "w") as f:
            for k, (r, g, b) in COLOURS.items():
                f.write(f"newmtl {k}\nKa {r} {g} {b}\nKd {r} {g} {b}\nKs 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n")
        with open(os.path.join(folder, "sidewalks.obj"), "w") as f:
            f.write("# generated by generate_sidewalks.py (map frame, metres); lines (c) OpenStreetMap contributors, ODbL\n"
                    "mtllib sidewalks.mtl\no sidewalks\n")
            f.write("".join(f"v {x:.2f} {y:.2f} {z:.2f}\n" for x, y, z in self.v))
            nid, idx = {}, []
            for c in np.round(self.n, 2) + 0.0:
                idx.append(nid.setdefault(tuple(c), len(nid) + 1))
            f.write("".join("vn %g %g %g\n" % c for c in nid))
            for k, F in self.f.items():
                f.write(f"usemtl {k}\n" + "".join("f " + " ".join(f"{i + 1}//{idx[i]}" for i in t) + "\n" for t in F))
        return sum(map(len, self.f.values()))


def save_lines(lines, ramps, path):
    """Centre lines, split where they meet -> nodes and ways, input of generate_paths.py.

    They meet where OpenStreetMap has a point in both of them. One-way cycle paths run in the direction of travel."""
    along = lambda P: np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]  # noqa: E731
    ways = {w["id"]: w for w in json.load(open(DATA))["ways"]}
    meet, nodes, out = {}, [], []
    for i, c in enumerate(lines):
        if c["osm"] is None:
            continue
        s, f = along(c["C"]), along(c["osm"])
        for q, u in zip(np.round(c["osm"], 1), f / f[-1]):
            d = np.hypot(*(c["C"] - q).T)
            j = int((d + 12 * np.abs(s / s[-1] - u)).argmin())
            if d[j] < 9:                # the wider one that goes on there keeps its place
                meet.setdefault(tuple(q), []).append(((2 if 0.02 < u < 0.98 else 1) * c["wid"].max(), i, s[j], c["C"][j]))
    stops = [[] for _ in lines]
    for found in meet.values():
        if len({i for _, i, _, _ in found}) > 1:
            nodes.append(max(found, key=lambda v: v[0])[3])
            for _, i, s, _ in found:
                stops[i].append((s, len(nodes) - 1))

    def add(P, a, b, k, wid, **more):
        P = cv2.approxPolyDP(P.astype(np.float32)[:, None], 0.03, False)[:, 0]
        out.append(dict(a=a, b=b, k=k, w=round(float(wid), 2), xy=[round(float(v), 2) for v in P.ravel()], **more))

    for c, at in zip(lines, stops):
        C, s = c["C"], along(c["C"])
        at = sorted(at)
        for e, q in ((0, C[0]), (-1, C[-1])):
            if not at or abs(at[e][0] - (0 if e == 0 else s[-1])) > 2:
                nodes.append(q)
                at.insert(0 if e == 0 else len(at), (0.0 if e == 0 else s[-1], len(nodes) - 1))
        more, turn = ({"red": c["red"]} if c["k"] == "both" else {}), False
        if c["one"]:
            place = lambda q: np.hypot(*(c["osm"] - q).T).argmin()  # noqa: E731
            line = [np.array(ways[i]["p"], float).reshape(-1, 2) / 10 for i in c["ids"] if ways[i].get("o")]
            turn = sum(int(place(q[-1])) - int(place(q[0])) for q in line) < 0
            more["one"] = 1
            if turn and "red" in more:
                more["red"] = "R" if more["red"] == "L" else "L"
        wid = np.median(c["wid"][c["ok"]]) if c["ok"].any() else WIDTH[c["k"]]
        for (s0, a), (s1, b) in zip(at, at[1:]):
            if s1 - s0 > 0.5 and a != b:
                v = np.r_[s0, s[(s > s0) & (s < s1)], s1]
                P = np.c_[np.interp(v, s, C[:, 0]), np.interp(v, s, C[:, 1])]
                add(P[::-1], b, a, c["k"], wid, **more) if turn else add(P, a, b, c["k"], wid, **more)

    o, u = np.array(BRIDGE["o"]), np.array(BRIDGE["u"])         # the sidewalks of the bridge, ramp to ramp
    across = np.array([-u[1], u[0]])
    for k, side in enumerate(BRIDGE["sides"]):
        t = np.linspace(*BRIDGE["s"], 20)[1:-1, None]
        half = across * (side["width"] / 2 * (1 if k else -1))
        first, last = sorted((r for r in ramps if r[1] @ half > 0), key=lambda r: r[0][-1] @ u)
        mid = [(e[0][:, :2] + e[-1][:, :2]) / 2 for _, _, e in (first, last)]
        nodes += [mid[0][-1], mid[1][-1]]
        add(np.vstack([mid[0][::-1], o + t * u + across * (side["rail"][0] + side["rail"][1] * t) - half, mid[1]]),
            len(nodes) - 2, len(nodes) - 1, "both", side["width"], red="L" if k == 0 else "R", bridge=1)
    with open(path, "w") as f:
        f.write('{"source": "lines (c) OpenStreetMap contributors, ODbL 1.0, fitted to the lidar map", "frame": "map, metres",\n"nodes": '
                + json.dumps([[round(float(v), 2) for v in q] for q in nodes], separators=(",", ":")) + ',\n"ways": [\n'
                + ",\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n]}\n")
    print(f"wrote {path}: {len(nodes)} nodes, {len(out)} ways, {os.path.getsize(path) / 1024:.0f} kB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overpass", help="Overpass answer of QUERY: only writes data/footways.json")
    p.add_argument("--pcd", help="ground cloud with intensity (without it: OSM lines and default widths)")
    p.add_argument("--lanelet", default=os.path.expanduser("~/.cache/campus_gyor_gz/lanelet2_map_2026_12_03.osm"))
    p.add_argument("--out-dir", default=os.path.join(MODELS, "campus_gyor_sidewalks"))
    p.add_argument("--lines", default=LINES, help="where the centre lines go")
    p.add_argument("--plot", help="overview PNG")
    a = p.parse_args()
    if a.overpass:
        return extract(a.overpass)

    g = np.load(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    H, W = g["land"].shape
    G = Grid(float(g["x0"]), float(g["y0"]), W, H, RES)
    up = lambda m: np.kron(m, np.ones((int(1 / RES),) * 2, bool))  # noqa: E731
    lanes = [q["poly"] for q in read_lanelets(a.lanelet).values()]
    road = G.polys(lanes)
    tri = lambda name: (lambda V, F: V[F][:, :, :2])(*read_obj(os.path.join(MODELS, name)))  # noqa: E731
    wall = G.polys(np.concatenate([tri("campus_gyor_buildings/meshes/buildings_collision.obj"),
                                   tri("campus_gyor_detailed_buildings/meshes/collision.obj")]))
    parking = G.polys(tri("campus_gyor_road/meshes/parking.obj"))
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / RES) + 1,) * 2)  # noqa: E731
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8), disc(r)) > 0  # noqa: E731
    outside = ~cv2.erode(up(g["land"] & ~g["deck"]).astype(np.uint8), disc(1.0)).astype(bool)
    blocked = grow(road, ROAD_GAP) | parking | wall | outside
    blocked |= grow(G.polys(ENTRANCE_CUT), 0.4)     # ramp and stair of Igazgatasi epulet
    blocked |= G.polys([[q[:2] for q in ENTRANCE["back"][1:]] + ENTRANCE["lawn"][::-1]])
    blocked |= grow(G.polys(SQUARE["paving"]), 0.2) | G.polys(SQUARE["lawns"])      # square of the Management Campus
    blocked |= G.polys(YARD.PAVED + YARD.PAVERS + YARD.TERRACE + YARD.HOLE)         # yard and terrace at Uveges
    blocked |= G.polys([MOUTH])         # street to the Hid borozo
    for c, _, r in APRONS:              # islands
        blocked |= G.polys([[(c[0] + (r + 1) * np.cos(t), c[1] + (r + 1) * np.sin(t)) for t in np.linspace(0, 6.28, 40)]])
    to_road = ndimage.distance_transform_edt(~road) * RES
    ground = read_ground(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground.obj"))
    I = intensity(a.pcd, G) if a.pcd else np.full(G.shape, np.nan)

    def z(xy):
        v = np.ma.filled(ground(xy[:, 0], xy[:, 1]), np.nan)
        ok = ~np.isnan(v)
        return np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.any() else np.full(len(v), np.nan)

    F = Grid(G.x0, G.y0, W, H, RES / 2)     # finer: where strips end
    asphalt = np.zeros(F.shape, np.uint8)
    F.fill(asphalt, np.concatenate([tri("campus_gyor_road/meshes/asphalt.obj"), tri("campus_gyor_road/meshes/parking.obj")]))
    F.fill(asphalt, SQUARE["paving"])
    done = np.zeros(F.shape, np.uint8)      # strips so far: the same place is not built twice
    M, length, fitted, shown, moved = Mesh(), {}, 0.0, [], []
    tips = []                               # section at the ends of the strips: paving, red, paving between 4 points; way in
    built = []                              # OSM line and final centre line of the chains, for the ends of the next ones
    lines = []                              # the same with all that save_lines wants to know

    lane_edge, clear, tar = Field(G, road), Field(G, blocked), Field(G, G.polys(np.concatenate(
        [tri("campus_gyor_road/meshes/asphalt.obj"), tri("campus_gyor_road/meshes/parking.obj")])))

    def fit_in(C, wid, firm, pinned):
        """Lays the strip beside the road, clear of roads, walls and parking areas, narrower where it must be
        -> line, width, stations with room."""
        every = max(1, int(round(STEP / np.linalg.norm(C[1] - C[0]))))
        for _ in range(2):              # the second time from the smooth line: truer distances
            d, g = lane_edge(C)
            q = d - wid / 2
            q[(np.abs((g * normals(C)).sum(1)) < 0.9) | (q > BESIDE) | (q < -1) | firm] = np.nan
            want = np.repeat(np.maximum(steady(q[::every]), ROAD_GAP), every)[:len(C)]
            want = np.r_[want, np.full(len(C) - len(want), np.nan)]
            C = lay(C, wid / 2, want, lane_edge, clear, firm, pinned)
        N, (gap, g) = normals(C), tar(C)
        side = np.sign(-(g * N).sum(1))
        gap = np.where(~np.isnan(want), gap - wid / 2, np.nan)
        lab, n = ndimage.label(np.nan_to_num(gap, nan=9) < 2 * VERGE)
        add = np.zeros(len(C))
        for j in range(1, n + 1):       # no strips of grass a hand wide
            i = np.flatnonzero(lab == j)
            m = np.median(gap[i])
            if 0 < m < VERGE and len(i) * STEP / every > RUN:
                add[i] = m + 0.05
        add = ndimage.gaussian_filter1d(add, 3.0 * every, mode="nearest")
        C, wid = C + N * (side * add / 2)[:, None], wid + add
        o = np.linspace(-1, 1, 41)
        X = C[:, None] + N[:, None] * (wid[:, None] / 2 * o)[..., None]
        part, solid = (np.where(h.any(1), np.where(h, np.abs(o), 9).min(1), 1.0) for h in (G.at(blocked, X, True), G.at(wall, X, True)))
        ok = ndimage.binary_closing(np.pad(part > 0.45, 4), iterations=3)[4:-4] & (solid > 0.45)
        end = ~ok
        end[[0, -1]] = True             # where a strip meets the road finish() cuts it, it does not get narrower
        end = ndimage.binary_dilation(end, iterations=int(4 * every / STEP))
        part[end] = solid[end]
        k = 10 * every
        w = wid * ndimage.gaussian_filter1d(ndimage.minimum_filter1d(part, 2 * k + 1, mode="nearest"), k / 2, mode="nearest")
        return C, w, ok & (w > 0.75)

    def finish(r, l, stop):
        """Draws the end (last points) of both edges up to the first cell of stop, each edge on its own."""
        inside = lambda q: F.at(stop, q, 0) > 0  # noqa: E731
        t = (r[-1] + l[-1] - r[max(-4, -len(r))] - l[max(-4, -len(l))])
        t /= max(np.hypot(*t), 1e-9)
        n = len(r)
        while n > 2 and len(r) - n < 9 and (inside(r[n - 1]) or inside(l[n - 1])):      # back out of it
            n -= 1
        if inside(r[n - 1]) or inside(l[n - 1]):
            return r, l, 0
        u = np.arange(0, EXTEND + len(r) - n, 0.05)
        q = [inside(e[n - 1] + t * u[:, None]) for e in (r, l)]
        s = [u[v.argmax()] if v.any() else None for v in q]
        if s[0] is None and s[1] is None:
            return r, l, 0
        s = [(s[1 - i] if v is None else v) for i, v in enumerate(s)]
        w = np.hypot(*(r[n - 1] - l[n - 1]))
        s = [min(v, min(s) + 1.5 * w) + 0.15 for v in s]
        return np.r_[r[:n], [r[n - 1] + t * s[0]]], np.r_[l[:n], [l[n - 1] + t * s[1]]], 1

    def strip(C, wid, room, kind, oneway, red_right, attached, tag):
        """Pieces of a chain with room -> mesh. attached: the chain runs into another strip at its start / end."""
        N = normals(C)
        twice = F.at(done, C[:, None] + N[:, None] * (wid[:, None] * np.linspace(-0.45, 0.45, 7))[..., None], 0).mean(1) > 0.5
        lab, n = ndimage.label(room & ~twice)
        for j in range(1, n + 1):
            i = np.flatnonzero(lab == j)
            if len(i) < 2:
                continue
            f = np.linspace(-0.5, 0.5, 21)
            on = F.at(done, C[i][:, None] + N[i][:, None] * (wid[i, None] * f)[..., None], 0) > 0
            cut = [np.where(on[:, 0], on.argmin(1), 0), np.where(on[:, -1], on[:, ::-1].argmin(1), 0)]     # a strip beside it
            cut = [ndimage.gaussian_filter1d(ndimage.maximum_filter1d(q / 20 * wid[i], 5, mode="nearest"), 3.0, mode="nearest") for q in cut]
            r, l = (C[i] + N[i] * (cut[0] - wid[i] / 2)[:, None], C[i] + N[i] * (wid[i] / 2 - cut[1])[:, None])
            if np.median(np.hypot(*(r - l).T)) < 0.8:       # what is left beside another strip
                continue
            t = np.gradient(C[i], axis=0)
            for e in (r, l):                # no folds on the inside of a sharp bend
                for k in range(1, len(e)):
                    if (e[k] - e[k - 1]) @ t[k] <= 0:
                        e[k] = e[k - 1]
            ends = []
            for e in (1, 0):
                r, l = r[::-1], l[::-1]     # the end looked at is the last one
                a = i[-1] if e == 0 else i[0]
                b = a + (1 if e == 0 else -1)
                c, out = C[a], C[a] - C[i[-2] if e == 0 else i[1]]
                out = out / max(np.hypot(*out), 1e-9)
                ahead = c + out * np.arange(0, EXTEND, 0.25)[:, None]
                on_road, on_strip = F.at(asphalt, ahead, 0) > 0, F.at(done, ahead, 0) > 0
                hits = [np.flatnonzero(v)[0] if v.any() else 999 for v in (on_strip, on_road)]
                what = 0
                if min(hits) < 999 and (0 <= b < len(C) or attached[e] or hits[1] < 999 or hits[0] < 14):
                    r, l, what = finish(r, l, done if hits[0] <= hits[1] else asphalt)
                    what *= 1 if hits[0] <= hits[1] else 2
                ends.append(what)
            what0, what1 = ends
            c = (r + l) / 2
            L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
            if L < (1.5 if what0 and what1 else 8.0):
                continue
            if F.at(asphalt, c, 0).mean() > 0.6 and L > 6 and near(done, c).mean() > 0.6:       # a second line beside a strip
                continue
            zr, zl = z(r), z(l)
            rise = np.array([z(r + (l - r) * f) - zr - (zl - zr) * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)])
            step = rise.min(0) < -0.25
            rise = rise.max(0)
            rise = ndimage.maximum_filter1d(np.maximum(rise, 0), 3, mode="nearest")     # humps between the edges
            for e in (zr, zl):
                step[1:] |= np.abs(np.diff(e)) > 0.3
                step[:-1] |= np.abs(np.diff(e)) > 0.3
            flat, n_flat = ndimage.label((rise < 0.2) & ~step)            # not across a stair or a wall
            if n_flat == 0:
                continue
            if n_flat > 1 or not flat.all():
                k = np.flatnonzero(flat == np.bincount(flat[flat > 0]).argmax())
                r, l, zr, zl, rise, c = (q[k] for q in (r, l, zr, zl, rise, c))
                what0, what1 = what0 * (k[0] == 0), what1 * (k[-1] == len(flat) - 1)
                L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
                if L < 2:
                    continue
            zr, zl = zr + rise, zl + rise
            if np.isnan(zr).any() or np.isnan(zl).any():
                continue
            kerb = min(np.median(G.at(to_road, r, 99)), np.median(G.at(to_road, l, 99))) < KERB_DIST
            top = np.full(len(r), TOP if kerb else FLAT)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            for what, d in ((what0, s), (what1, s[-1] - s)):
                if what == 1:               # under the strip it runs into
                    top = np.minimum(top, TOP - LEVEL if kerb else FLAT - LEVEL)
                if what == 2 and kerb:      # lowered kerb
                    top = np.minimum(top, CURB_END + (TOP - CURB_END) * np.clip(d / CURB_RAMP, 0, 1))
            Q = np.c_[r, zr + top, l, zl + top]
            Q = Q[simplify(Q)]
            r3, l3 = Q[:, :3], Q[:, 3:]
            if kind == "both":
                w = np.linalg.norm(l3 - r3, axis=1, keepdims=True)
                f = np.clip((1.5 if oneway else 2.0) / np.maximum(w, 0.1), 0.3, 0.6)
                m = r3 + (l3 - r3) * (f if red_right else 1 - f)
                M.quads(r3, m, "red" if red_right else "paving")
                M.quads(m, l3, "paving" if red_right else "red")
                cross = (r3, r3, m, l3) if red_right else (r3, m, l3, l3)
            else:
                cross = r3, r3, l3, l3
                M.quads(r3, l3, "red" if kind == "cycle" else "paving")
            if kerb:
                low = np.array([0, 0, SKIRT])
                M.quads(r3 - low, r3, "kerb")
                M.quads(l3, l3 - low, "kerb")
                for q0, q1, what in ((l3[0], r3[0], what0), (r3[-1], l3[-1], what1)):
                    if not what:
                        M.quads(np.array([q0, q1]) - low, np.array([q0, q1]), "kerb")
            for j, k in ((0, min(6, len(r) - 1)), (-1, max(-7, -len(r)))):
                way = r[k] + l[k] - r[j] - l[j]
                tips.append((np.array([v[j] for v in cross]), way / max(np.hypot(*way), 1e-9)))
            ring = np.r_[r, l[::-1]]
            F.fill(done, [np.r_[r[a:a + 2], l[a:a + 2][::-1]] for a in range(len(r) - 1)])
            shown.append((ring, kind, tag, r, l, kerb))
            length[kind] = length.get(kind, 0) + L

    def ramps():
        """Sidewalks on the ramps of the Jedlik bridge: its section carried on along the lanelet edge
        -> per ramp the line, the way out, the edges of the paving and the red lane, the height."""
        found = []
        o, u = np.array(BRIDGE["o"]), np.array(BRIDGE["u"])
        across = np.array([-u[1], u[0]])
        for k, side in enumerate(BRIDGE["sides"]):
            out = across * (1 if k else -1)
            for s0, s1 in zip(BRIDGE["s"], RAMPS[k]):
                q = o + np.linspace(s0, s1, int(abs(s1 - s0)) + 1)[:, None] * u
                at = lambda s: o + s * u + across * (side["rail"][0] + side["rail"][1] * s)  # noqa: E731
                gap = lane_edge(at(np.array([[s0]])) - out * side["width"])[0][0]
                w = np.arange(-6, 16, 0.05)
                d = lane_edge((q[:, None] + out * w[:, None]).reshape(-1, 2))[0].reshape(len(q), -1)
                w = w[-1 - (d <= gap)[:, ::-1].argmax(1)]
                w = soft(np.c_[w, w], 5.0)[:, :1]
                w += at(np.array([[s0]])) @ out - side["width"] - o @ out - w[0]        # exactly at the kerb of the bridge
                e = [q + out * (w + v) for v in (0, *BRIDGE["lane"], side["width"])]
                h = ndimage.gaussian_filter1d(np.max([z(v) for v in e[:3]], 0), 2.0, mode="nearest") + TOP       # level across (the ground falls away outside)
                h += (np.polyval(side["z"], s0) - h) * np.clip(1 - np.linspace(0, abs(s1 - s0), len(q)) / 6, 0, 1)
                F.fill(done, [np.r_[e[0][a:a + 2], e[-1][a:a + 2][::-1]] for a in range(len(q) - 1)])
                found.append((q, out, [np.c_[v, h] for v in e]))
        return found

    def draw_ramp(q, out, e):
        """Leads the section of a ramp over into that of the strip at its end -> mesh."""
        e = np.array(e)                 # edge, station, xyz
        gap = [np.hypot(*(t.mean(0) - e[:, -1].mean(0))[:2]) for t, _ in tips]
        if min(gap) < 4:
            t, way = tips[int(np.argmin(gap))]
            if np.hypot(*(t[0] - e[0, -1])[:2]) > np.hypot(*(t[-1] - e[0, -1])[:2]):
                t = t[::-1]
            f = np.clip(1 - np.linalg.norm(np.diff(q, axis=0), axis=1)[::-1].cumsum()[::-1] / CHANGE, 0, 1)
            f = np.r_[f, 1.0]
            mid = e.mean(0)[:, :2]
            bend = np.r_[way - (mid[-1] - mid[-4]) / np.hypot(*(mid[-1] - mid[-4])), 0] * CHANGE       # goes on in its direction
            e = e + (f * f * (3 - 2 * f))[None, :, None] * (t - e[:, -1])[:, None] + (f ** 3 - f ** 2)[None, :, None] * bend
            e = np.concatenate([e, e[:, -1:] + (*(way * 0.4), -0.02)], 1)       # a little under it: no gap
        keep = sorted(set(simplify(np.c_[e[0], e[3]])) | set(simplify(np.c_[e[1], e[2]])))
        e = e[:, keep]
        low = np.array([0, 0, SKIRT + 0.1])
        turn = np.cross(q[1] - q[0], out) > 0          # out is on the left of the line
        pair = (lambda a, b: (a, b)) if turn else (lambda a, b: (b, a))
        for a, b, colour in ((e[0], e[1], "paving"), (e[1], e[2], "red"), (e[2], e[3], "paving")):
            M.quads(*pair(a, b), colour)
        M.quads(*pair(e[0] - low, e[0]), "kerb")
        M.quads(*pair(e[-1], e[-1] - 3 * low), "kerb")         # the bank falls away beside the bridge
        r, l = (v[:, :2] for v in pair(e[0], e[-1]))
        shown.append((np.r_[r, l[::-1]], "both", "ramp", r, l, True))
        length["both"] = length.get("both", 0) + np.linalg.norm(np.diff(q, axis=0), axis=1).sum()

    bridge = ramps()                    # keeps the place free, drawn when the strips beside it are known
    ring = np.array([(r * np.cos(t), r * np.sin(t)) for r in np.arange(0.5, TWIN + 0.1, 0.5) for t in np.linspace(0, 6.1, 20)])
    near = lambda m, xy: F.at(m, xy[:, None] + ring, 0).any(1)  # noqa: E731

    ways = json.load(open(DATA))["ways"]
    # wide combined paths first, then the others; long ones first; road tags last
    order = {"both": 0, "cycle": 1, "walk": 2}
    for c in sorted(chains(ways), key=lambda c: (order[c["k"]], -len(c["P"]))):
        P, k, fix = c["P"], c["k"], c["fix"]
        if (~G.at(outside, P, True)).sum() < 3 or len(P) < 3:
            continue
        d = np.diff(P, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        turn = np.flatnonzero((d[1:] * d[:-1]).sum(1) < -0.2)
        if len(turn):                   # hairpin (ramp): only the longest leg
            cut = np.r_[0, turn + 1, len(P) - 1]
            j = int(np.diff(cut).argmax())
            leg = slice(cut[j], cut[j + 1] + 1)
            P, fix = P[leg], fix[leg]
            c.update({q: c[q][leg] for q in ("w", "one", "keep")})
            if len(P) < 4:
                continue
        N, no = normals(P), blocked | (cv2.resize(done, G.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0)
        E, share = measure(P, N, k, np.median(c["w"]), I, no, G)
        fitted += share * len(P)
        T, n = track(P, N, E, k, I, no, G)
        n = int(((np.abs(T - E).max(1) > 0.3) & ~fix & ~c["keep"]).sum())
        E = np.where(c["keep"][:, None], E, T)
        if n:
            moved.append((n, c["ids"][0]))
        # still on grass, and a paved strip next to it: OSM has two lines for one path
        room = np.ones(len(P), bool)
        lab, n = ndimage.label((np.nan_to_num(brightness(P, N, E, I, G), nan=0) > GRASSY) & ~fix & ~c["keep"])
        for q in (np.flatnonzero(lab == j) for j in range(1, n + 1)):
            if len(q) >= 5 and near(done, P[q] + N[q] * E[q].mean(1, keepdims=True)).mean() > 0.5:
                room[max(q[0] - 2, 0):q[-1] + 3] = False
        # one width, no wobble
        wid = np.where(fix, c["w"], E[:, 1] - E[:, 0])
        long = min(81, 2 * (len(P) // 2) + 1)
        wid = ndimage.gaussian_filter1d(ndimage.median_filter(wid, long, mode="nearest"), 10, mode="nearest")
        mid = np.where(fix, 0, E.mean(1))
        mid = ndimage.gaussian_filter1d(ndimage.median_filter(mid, min(9, long), mode="nearest"), 4, mode="nearest")
        mid = np.where(ndimage.binary_erosion(fix, iterations=3, border_value=1), 0, mid)
        C = P + N * mid[:, None]
        # ends that belong to a chain built before follow it to its place
        attached = [False, False]
        s = np.arange(len(P)) * STEP
        for e, at in ((0, c["osm"][0]), (1, c["osm"][-1])):
            for osm, final in built:
                j = np.hypot(*(osm - at).T).argmin()
                if np.hypot(*(osm[j] - at)) < 0.8:
                    j = np.hypot(*(final - C[-e]).T).argmin()
                    q = final[j] - C[-e]
                    if np.hypot(*q) < 7:
                        reach = max(2.5 * np.hypot(*q), 4.0)
                        C = C + q * np.clip(1 - (s[-1] - s if e else s) / reach, 0, 1)[:, None] ** 2
                        attached[e] = True
                    break
        C = soft(resample(C, STEP / 2), SMOOTH / (STEP / 2))
        idx = np.linspace(0, len(P) - 1, len(C))
        wid, room, one = np.interp(idx, np.arange(len(P)), wid), room[np.round(idx).astype(int)], c["one"].mean() > 0.5
        built.append((resample(c["osm"], 0.5) if len(c["osm"]) > 1 else c["osm"], C))
        firm = np.interp(idx, np.arange(len(P)), fix | c["keep"]) > 0.5
        C, wid, ok = fit_in(C, wid, firm, attached)
        built[-1] = built[-1][0], C
        N = normals(C)
        # red strip: on the road side if one-way, else on the far side
        dr, dl = G.at(to_road, C - N * wid[:, None] / 2, 99), G.at(to_road, C + N * wid[:, None] / 2, 99)
        by_road = np.minimum(dr, dl) < 15
        near_r = (np.sign(dl - dr) * by_road).sum() > 0
        lines.append(dict(ids=c["ids"], osm=c["osm"], k=k, C=C, wid=wid, ok=room & ok, one=one, red="R" if near_r == one else "L"))
        strip(C, wid, room & ok, k, one, near_r == one, attached, c["ids"][0])
    for w in ways:                      # sidewalks known only as a tag of the road
        if w["k"] != "road" or PARK.PATHS.get(w["id"], w) is None:
            continue
        P = resample(np.array(w["p"], float).reshape(-1, 2) / 10, STEP)
        if len(P) < 6:
            continue
        N = normals(P)
        for E, good in road_sides(P, N, w["side"], road, wall, G):
            C = soft(resample(P + N * E.mean(1, keepdims=True), STEP / 2), SMOOTH / (STEP / 2))
            wid = np.full(len(C), SIDE_WIDTH)
            C, wid, ok = fit_in(C, wid, np.zeros(len(C), bool), (False, False))
            lab, n = ndimage.label(ok)
            ok &= np.r_[0, np.bincount(lab.ravel(), minlength=n + 1)[1:]][lab] > 15 / (STEP / 2)
            lines.append(dict(osm=None, k="walk", C=C, wid=wid, ok=ok, one=False))
            strip(C, wid, ok, "walk", False, False, [False, False], w["id"])

    for ramp in bridge:
        draw_ramp(*ramp)
    save_lines(lines, bridge, a.lines)
    for c, r0, r1 in APRONS:            # flush with the road outside, rising to the island kerb
        t = np.linspace(0, 2 * np.pi, 33)
        u = np.c_[np.cos(t), np.sin(t)]
        ray = np.arange(r0 + 0.3, r1 + 2, 0.05)     # up to the lanelets: their edge line lies outside the apron
        first = ray[G.at(road, c + u[:, None] * ray[:, None], False).argmax(1)]
        edge = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(np.minimum(first - 0.2, r1)[:-1], 3, mode="wrap"), 1.0, mode="wrap")
        o, i_ = c + u * np.r_[edge, edge[:1]][:, None], c + u * r0
        zo = z(o)
        M.quads(np.c_[o, zo + 0.09], np.c_[i_, np.maximum(z(i_), zo) + 0.12], "red")

    top = np.array(M.f["paving"] + M.f["red"])      # nothing of the ground may show through
    M.v = list(Heights(read(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground_colour_simple.obj"))).lift(np.array(M.v), top))
    n = M.write(os.path.join(a.out_dir, "meshes"))
    with open(os.path.join(a.out_dir, "model.sdf"), "w") as f:
        f.write("""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_sidewalks.py - do not edit by hand. -->
<sdf version="1.9">
  <model name="campus_gyor_sidewalks">
    <static>true</static>
    <link name="link">
      <visual name="visual"><geometry><mesh><uri>model://campus_gyor_sidewalks/meshes/sidewalks.obj</uri></mesh></geometry></visual>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(a.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_sidewalks</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Sidewalks, footpaths, cycle paths and roundabout aprons (lines: OpenStreetMap contributors, ODbL).</description>
</model>
""")
    size = os.path.getsize(os.path.join(a.out_dir, "meshes", "sidewalks.obj"))
    print({k: round(v) for k, v in length.items()}, f"m; fitted to the lidar {fitted:.0f} m; {n} triangles, {size / 1e6:.2f} MB")
    print(f"moved onto the paving beside the OSM line: {sum(n for n, _ in moved)} m,", *(f"{i}:{n}" for n, i in moved))
    overlap = sum((G.polys([r]) & road).sum() for r, *_ in shown) * RES ** 2
    print(f"overlap with the lanelets {overlap:.1f} m2")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        fig, ax = plt.subplots(figsize=(24, 24))
        ext = [G.x0, G.x0 + W, G.y0, G.y0 + H]
        ax.imshow(np.where(np.isnan(I), 110, I), origin="lower", extent=ext, cmap="gray", vmin=10, vmax=110)
        ax.contour(road, [0.5], colors="yellow", linewidths=0.5, extent=ext)
        ax.contour(wall, [0.5], colors="orange", linewidths=0.6, extent=ext)
        ax.add_collection(PolyCollection([r for r, *_ in shown], alpha=0.35,
                                         facecolors=[{"walk": "cyan", "both": "magenta", "cycle": "red"}[k] for _, k, *_ in shown],
                                         edgecolors="blue", linewidths=0.4))
        ax.set_xlim(-760, 260)
        ax.set_ylim(-780, 330)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)


if __name__ == "__main__":
    main()
