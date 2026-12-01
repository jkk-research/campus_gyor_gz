#!/usr/bin/env python3
"""Buildings of the Gyor campus world: Science Park II simulator footprints fitted to the PCD.

The Science Park II traffic simulator (data.js) has OSM building footprints with
heights, roof types and colours, placed for the look only. Here every building
inside the modelled area (land mask of generate_ground.py) is fitted to the lidar
map one by one:

  1. sim frame -> map frame with the exact projection (sp2_common, ~0.1 m);
  2. wall evidence from the full PCD: 0.25 m cells with >= --wall-min points
     1.5 ... 40 m above the ground mesh; distance transform of those cells;
  3. per building a similarity (shift <= 6 m, 3 m for small ones, rotation <= 3 deg, scale 0.94-1.06,
     about its centroid) minimising the robust (2 m clipped) mean squared
     distance of the outline to the walls plus the share of the footprint lying
     on open ground the lidar saw (ground returns: no building there), with a
     weak prior towards no change;
     grid search + Nelder-Mead;
  4. a fit is accepted when the cost dropped clearly and >= --min-fit of the
     outline lies within 0.5 m of a wall (or >= 0.3 and 0.15 more than before,
     for buildings scanned from one side); other buildings (not or barely scanned)
     get the smooth displacement field of the accepted ones (shift only);
  5. heights from the PCD: roof top = 95th percentile of the highest point per
     cell inside the footprint (if enough cells are scanned); when the roof
     itself is not scanned (walls only) that is a lower bound and the sim height
     is kept if higher; unscanned buildings keep the sim height. Pitched roofs keep the sim's roof shape (eaves + inset ridge), flat
     roofs are flat. Walls start 0.5 m below the lowest ground along the outline;
  6. passages (find_passages): strips across the footprint where the lidar saw
     the ground, nothing 0.5 ... 2.8 m above it and a flat underside higher up
     (bridges between buildings, gateways) are raised to the measured underside
     and closed below, so vehicles drive through.

Output: models/campus_gyor_buildings (one OBJ + MTL, used as visual and
collision; walls in the simulator's facade colours with its window pattern per
style as geometry (sp2_facades), roofs in the simulator's roof colours), a CSV report, the
displacement field (used by generate_ground_colour.py) and an optional preview.
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import triangle
from scipy import ndimage, optimize
from shapely.geometry import Polygon

from generate_ground import read_pcd_xyz
from sp2_common import Displacement, load_sim_data, sim_to_map_affine, to_map
from sp2_facades import FACADE, WINDOWS

# facade palettes of the simulator's 3D view (r2_3d.js)
PAL = {"house": ["#efe6cf", "#f3ead8", "#e9d9b0", "#e3e1da", "#f0dccb", "#f6f3ea", "#d9cdb4", "#e6d3a3"],
       "block": ["#e9e2d0", "#dcd9d2", "#e6cfa8", "#ece9e1"], "panel": ["#d9dad6", "#e3decf", "#cfd3d6"],
       "hall": ["#d4d7da", "#e6e6e2", "#c3cbd3", "#dcd6ca"], "church": ["#efe3bd"], "ribbon": ["#b9bbb8"],
       "modern": ["#e6e6e2"], "mesh": ["#ffffff"]}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0  # noqa: E501


# ----------------------------------------------------------------- lidar rasters
class Raster:
    def __init__(self, x0, y0, res, shape):
        self.x0, self.y0, self.res, self.shape = x0, y0, res, shape

    def sample(self, arr, x, y, order=1):
        return ndimage.map_coordinates(arr, [(y - self.y0) / self.res - 0.5, (x - self.x0) / self.res - 0.5],
                                       order=order, mode="nearest")

    def cells_in(self, poly):
        """row, col indices of cells whose centre lies in poly"""
        import shapely
        x0, y0, x1, y1 = poly.bounds
        c0, c1 = int((x0 - self.x0) / self.res), int((x1 - self.x0) / self.res) + 1
        r0, r1 = int((y0 - self.y0) / self.res), int((y1 - self.y0) / self.res) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, self.shape[1]), min(r1, self.shape[0])
        if c1 <= c0 or r1 <= r0:
            return np.zeros(0, int), np.zeros(0, int)
        C, R = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        X, Y = self.x0 + (C + 0.5) * self.res, self.y0 + (R + 0.5) * self.res
        m = shapely.contains_xy(poly, X, Y)
        return R[m], C[m]


def lidar_rasters(pcd, ground, res, cache):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if float(z["res"]) == res and "hlo" in z:
            log(f"  lidar rasters from cache {cache}")
            return (z["cnt"], z["hmax"], z["gcnt"], z["low"], z["hlo"],
                    Raster(float(z["x0"]), float(z["y0"]), res, z["cnt"].shape))
    gz, gx0, gy0, gres = ground["z"], float(ground["x0"]), float(ground["y0"]), float(ground["res"])
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]
    log(f"  reading {pcd}")
    x, y, z = read_pcd_xyz(pcd)
    hag = z - zf[np.clip(((y - gy0) / gres).astype(int), 0, zf.shape[0] - 1),
                 np.clip(((x - gx0) / gres).astype(int), 0, zf.shape[1] - 1)]
    ny, nx = int(gz.shape[0] * gres / res), int(gz.shape[1] * gres / res)
    cx, cy = ((x - gx0) / res).astype(int), ((y - gy0) / res).astype(int)
    inb = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
    gm = inb & (np.abs(hag) < 0.25)  # open ground seen by the lidar: no building there
    gcnt = np.zeros((ny, nx), np.int32)
    np.add.at(gcnt, (cy[gm], cx[gm]), 1)
    m = inb & (hag > 1.5) & (hag < 40)
    cnt = np.zeros((ny, nx), np.int32)
    np.add.at(cnt, (cy[m], cx[m]), 1)
    hmax = np.full((ny, nx), -np.inf, np.float32)
    np.maximum.at(hmax, (cy[m], cx[m]), hag[m].astype(np.float32))
    # passages: nothing in the car envelope, the lowest point above it
    m = inb & (hag > 0.5) & (hag < PASS_LOW)
    low = np.zeros((ny, nx), np.int32)
    np.add.at(low, (cy[m], cx[m]), 1)
    m = inb & (hag >= PASS_LOW) & (hag < 40)
    hlo = np.full((ny, nx), np.inf, np.float32)
    np.minimum.at(hlo, (cy[m], cx[m]), hag[m].astype(np.float32))
    hlo[np.isinf(hlo)] = np.nan
    if cache:
        np.savez_compressed(cache, cnt=cnt, hmax=hmax, gcnt=gcnt, low=low, hlo=hlo, x0=gx0, y0=gy0, res=res)
    return cnt, hmax, gcnt, low, hlo, Raster(gx0, gy0, res, cnt.shape)


# ------------------------------------------------------------------------ fit
def outline_samples(P, step=0.5):
    out = []
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        t = (np.arange(n) + 0.5) / n
        out.append(a + t[:, None] * (b - a))
    return np.vstack(out)


def similarity(Q, c, p):
    tx, ty, th, s = p
    C, S = np.cos(th), np.sin(th)
    v = Q - c
    return c + s * np.c_[C * v[:, 0] - S * v[:, 1], S * v[:, 0] + C * v[:, 1]] + [tx, ty]


def interior_samples(poly, step=1.0, margin=0.75):
    import shapely
    inner = poly.buffer(-margin)
    if inner.is_empty:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = inner.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    m = shapely.contains_xy(inner, X, Y)
    return np.c_[X[m], Y[m]]


def fit_building(P, rast, DT, FREE, args):
    poly = Polygon(P)
    c = np.asarray(poly.centroid.coords[0])
    B = outline_samples(P)
    I = interior_samples(poly)
    nb, ni = len(B), len(I)
    BI = np.vstack([B, I])
    # small footprints snap to any nearby wall: search them closer
    lim = args.max_shift if poly.area >= 80 else min(args.max_shift, 3.0)
    th_lim, s_lim = np.radians(3.0), 0.06

    def cost_many(q, TX, TY, th, s):
        """outline: robust distance to walls; interior: share lying on open ground"""
        qx, qy = q[None, :, 0] + TX[:, None], q[None, :, 1] + TY[:, None]
        e = np.minimum(rast.sample(DT, qx[:, :nb], qy[:, :nb]), 2.0)
        free = rast.sample(FREE, qx[:, nb:], qy[:, nb:]).mean(axis=1) if ni else 0.0
        prior = (TX ** 2 + TY ** 2) / 64 + (th / 0.06) ** 2 + ((s - 1) / 0.08) ** 2
        return np.mean(e ** 2, axis=1) + args.free_weight * free + 0.02 * prior

    def cost(p):
        if np.hypot(p[0], p[1]) > lim or abs(p[2]) > th_lim or abs(p[3] - 1) > s_lim:
            return 1e3
        return cost_many(similarity(BI, c, (0, 0, p[2], p[3])), np.array([p[0]]), np.array([p[1]]), p[2], p[3])[0]

    c0 = cost((0, 0, 0, 1))
    best = (c0, (0.0, 0.0, 0.0, 1.0))
    T = np.arange(-lim, lim + 0.01, 0.5)
    TX, TY = (a.ravel() for a in np.meshgrid(T, T))
    inside = np.hypot(TX, TY) <= lim
    TX, TY = TX[inside], TY[inside]
    for th in np.radians(np.arange(-3, 3.1, 1.5)):
        for s in (0.94, 0.97, 1.0, 1.03, 1.06):
            cc = cost_many(similarity(BI, c, (0, 0, th, s)), TX, TY, th, s)
            k = int(np.argmin(cc))
            if cc[k] < best[0]:
                best = (cc[k], (TX[k], TY[k], th, s))
    r = optimize.minimize(cost, np.array(best[1], float), method="Nelder-Mead",
                          options=dict(xatol=0.02, fatol=1e-4, maxiter=400))
    if r.fun < best[0]:
        best = (r.fun, tuple(float(v) for v in r.x))
    q = similarity(B, c, best[1])
    fit = float(np.mean(rast.sample(DT, q[:, 0], q[:, 1]) < 0.5))
    fit0 = float(np.mean(rast.sample(DT, B[:, 0], B[:, 1]) < 0.5))
    return c, best[1], float(c0), float(best[0]), fit0, fit


# ------------------------------------------------------------------------ mesh
# per-building corrections the fit cannot find (index in data.js "bld"):
#   2449 - the blue footbridge between the two campus buildings (lidar: deck at x -91 ... -87.7,
#          the simulator's outline lies 1.8 m east of it; too narrow for the wall fit)
#   1933 - Szentharomsag-templom: the wall fit pulled it 6 m off (only the west half of the
#          nave roof is scanned, ~15.5 m); yellow walls, red roof and the west tower facing
#          the river (photo from the park on the river side), the tower is not in the scan
#   1518 - Raba Quelle slide park: the simulator skips this outline and builds the slide
#          park instead (generate_slide_park.py); its fit still steers the displacement field
#   2452 - no building in the scan there, only a bus shelter (generate_street_details.py)
#   data/detailed_buildings.json, "blocks" - campus buildings with a detailed model
#          (campus_gyor_detailed_buildings): in the report, not in the mesh
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "detailed_buildings.json")) as _f:
    DETAILED = json.load(_f)["blocks"]
OVERRIDES = {1518: dict(skip=True),
             2452: dict(skip=True),
             **{i: dict(detailed=True) for i in DETAILED},
             2449: dict(shift=(-1.8, 0.0), wall="#3d6fb4"),
             1933: dict(place="sim", wall="#e9c048", roof="#a4553c", height=16.0,
                        tower=dict(toward=(17.0, -351.0), size=5.6, shaft=26.0, top=38.0))}

PASS_LOW = 2.8  # [m] car envelope above the ground that must be empty under a passage


def find_passages(Q, top, rast, FREE, low, hlo, bin_w=0.5, min_len=2.5):
    """Drive-through parts of a footprint (bridges between buildings, gateways).

    The footprint is cut into strips across its long axis. A strip is a passage
    when the lidar saw the ground in >= 70 % of it, nothing 0.5 ... 2.8 m above
    the ground, and a flat underside above that (lowest points of >= 30 % of
    the cells, interquartile spread < 1.0 m; underside = lower quartile). -> axis origin, direction, [(s0, s1, bottom)].
    """
    import shapely
    poly = Polygon(Q)
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e = [rect[1] - rect[0], rect[2] - rect[1]]
    u = e[int(np.argmax([np.hypot(*v) for v in e]))]
    u = u / np.hypot(*u)
    c = np.asarray(poly.centroid.coords[0])
    R, C = rast.cells_in(poly)
    if len(R) < 12:
        return c, u, []
    xy = np.c_[rast.x0 + (C + 0.5) * rast.res, rast.y0 + (R + 0.5) * rast.res]
    sb = np.floor(((xy - c) @ u) / bin_w).astype(int)
    free = (FREE[R, C] > 0) & (low[R, C] == 0)
    Rb, Cb = rast.cells_in(poly.buffer(1.5))
    hb = hlo[Rb, Cb]
    okb = np.isfinite(hb) & (hb < top - 1.0)
    xyb = np.c_[rast.x0 + (Cb[okb] + 0.5) * rast.res, rast.y0 + (Rb[okb] + 0.5) * rast.res]
    sbb, hb = np.floor(((xyb - c) @ u) / bin_w).astype(int), hb[okb]
    good = {}
    for k in np.unique(sb):
        m = sb == k
        hk = hb[sbb == k]
        if m.sum() >= 3 and free[m].mean() >= 0.7 and len(hk) >= 0.3 * m.sum() and np.median(hk) >= 3.3:
            good[k] = hk
    runs, cur = [], []
    for k in sorted(good):
        if cur and k > cur[-1] + 2:  # one missing strip is bridged
            runs.append(cur)
            cur = []
        cur.append(k)
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        s0, s1 = r[0] * bin_w, (r[-1] + 1) * bin_w
        h = np.concatenate([good[k] for k in r])
        bottom = float(np.percentile(h, 25)) - 0.15  # poles, lamps and people lie below
        if s1 - s0 >= min_len and np.percentile(h, 75) - np.percentile(h, 25) < 1.0 and bottom >= 3.0 \
                and top - bottom >= 1.0:
            out.append((s0, s1, bottom))
    return c, u, out


def split_passages(Q, c, u, passages):
    """-> [(ring, bottom or None)]: solid parts and the raised passage parts of a footprint."""
    import shapely
    poly = Polygon(Q).buffer(0)
    v = np.array([-u[1], u[0]])
    big = 1e3
    parts, strips = [], []
    for s0, s1, bottom in passages:
        strip = Polygon([c + u * s0 - v * big, c + u * s1 - v * big, c + u * s1 + v * big, c + u * s0 + v * big])
        strips.append(strip)
        parts += [(g, bottom) for g in shapely.get_parts(poly.intersection(strip))]
    rest = poly.difference(shapely.unary_union(strips)) if strips else poly
    parts += [(g, None) for g in shapely.get_parts(rest)]
    return [(np.asarray(g.exterior.coords)[:-1], b) for g, b in parts
            if isinstance(g, Polygon) and g.area > 0.5]


def lathe(profile, c, z0, n=8):
    """Closed solid of revolution; profile [(r, dz)] from bottom to top -> triangles."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    ring = lambda r, z: [(c[0] + r * np.cos(t), c[1] + r * np.sin(t), z0 + z) for t in a]
    R = [ring(r, z) for r, z in profile]
    tris = []
    for A, B in zip(R[:-1], R[1:]):
        for k in range(n):
            j = (k + 1) % n
            tris += [[A[k], A[j], B[j]], [A[k], B[j], B[k]]]
    return tris


def tower_mesh(P, toward, size, z0, zref, shaft, top, wall_rgb):
    """Church tower on the footprint edge facing `toward`: square shaft with the
    church window pattern, white cornice, onion dome, lantern, spire and cross.
    -> [(kind, rgb, triangles)], windows [(triangle, colour)]."""
    P = ccw(P)
    best, edge = -2.0, None
    c = np.asarray(Polygon(P).centroid.coords[0])
    w = np.asarray(toward, float) - c
    w /= np.hypot(*w)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = np.hypot(*(b - a))
        if L < size:
            continue
        nrm = np.array([(b - a)[1], -(b - a)[0]]) / L  # outward of a ccw ring
        if nrm @ w > best:
            best, edge = nrm @ w, (a, b, nrm)
    a, b, nrm = edge
    u = (b - a) / np.hypot(*(b - a))
    m = (a + b) / 2 - nrm * (size / 2 - 0.6)  # stands 0.6 m out of the facade
    h = size / 2
    sq = np.array([m - u * h - nrm * h, m + u * h - nrm * h, m + u * h + nrm * h, m - u * h + nrm * h])
    zs = zref + shaft
    walls, roof, wins = building_mesh(sq, z0, zref, zs, zs, False, 0.0, "church")
    white, dark, gold = np.array([0.95, 0.94, 0.9]), np.array([0.22, 0.23, 0.23]), np.array([0.85, 0.7, 0.3])
    parts = [("wall", wall_rgb, walls), ("roof", white, roof)]
    cw, cr, _ = building_mesh(np.array([m - u * (h + .35) - nrm * (h + .35), m + u * (h + .35) - nrm * (h + .35),
                                        m + u * (h + .35) + nrm * (h + .35), m - u * (h + .35) + nrm * (h + .35)]),
                              zs, zs, zs + 0.6, zs + 0.6, False, 0.0, "church")
    parts.append(("trim", white, cw + cr))
    H = top - shaft - 0.6  # dome, lantern and spire
    r = h * 0.95
    dome = [(r * 0.75, 0), (r * 0.95, .12 * H), (r * 0.85, .26 * H), (r * 0.45, .38 * H), (r * 0.2, .44 * H),
            (r * 0.2, .52 * H), (r * 0.3, .56 * H), (r * 0.22, .66 * H), (r * 0.06, .9 * H), (0.0, .92 * H)]
    parts.append(("roof", dark, lathe(dome, m, zs + 0.6)))
    cross = lathe([(0.06, .9 * H), (0.06, H), (0.0, H)], m, zs + 0.6, n=4)
    bar = [m - u * 0.4, m + u * 0.4]
    z1 = zs + 0.6 + 0.97 * H
    cross += [[(*bar[0], z1), (*bar[1], z1), (*bar[1], z1 + .08)], [(*bar[0], z1), (*bar[1], z1 + .08), (*bar[0], z1 + .08)]]
    parts.append(("trim", gold, cross))
    return parts, wins


def ccw(P):
    P = P[:-1] if np.allclose(P[0], P[-1]) else P
    a = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if a > 0 else P[::-1]


def roof_inset(P, d):
    """The simulator's mitred inset ring (SP.roofInset) of a ccw ring."""
    n = len(P)
    e1 = P - np.roll(P, 1, axis=0)
    e2 = np.roll(P, -1, axis=0) - P
    n1 = np.c_[-e1[:, 1], e1[:, 0]] / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    n2 = np.c_[-e2[:, 1], e2[:, 0]] / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-9)
    kk = np.maximum(1 + (n1 * n2).sum(1), 0.25)
    Q = P + (n1 + n2) * (d / kk)[:, None]  # ccw: left normal points inwards
    q = Polygon(Q)
    if not q.is_valid or q.area < 0.05 * Polygon(P).area or not Polygon(P).contains(q.buffer(-0.01)):
        return None
    return Q if n == len(Q) else None


def cap(P, z):
    n = len(P)
    t = triangle.triangulate({"vertices": P, "segments": np.c_[np.arange(n), (np.arange(n) + 1) % n]}, "pQ")
    V, F = t["vertices"], t["triangles"]
    c = V[F].mean(1)
    import shapely
    F = F[shapely.contains_xy(Polygon(P), c[:, 0], c[:, 1])]
    return [[(*V[a], z), (*V[b], z), (*V[cc], z)] for a, b, cc in F]


def building_mesh(P, z0, zref, z_eave, z_top, pitched, rd, style):
    """-> wall triangles, roof triangles, windows [(triangle, colour hex)]; ccw seen from outside.

    Windows follow the simulator's facade cells (sp2_facades): whole bays per
    wall edge, storeys from the reference ground up to the eaves, glass quads
    4 cm in front of the wall.
    """
    P = ccw(P)
    n = len(P)
    walls, roof, wins = [], [], []
    Q = roof_inset(P, rd) if pitched and rd > 0 and z_top - z_eave > 0.3 else None
    zw = z_eave if Q is not None else z_top
    bay, fl = FACADE[style]
    n_st = int(np.floor((zw - zref - 0.3) / fl))
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        L = float(np.hypot(*(b - a)))
        if L < 0.05:
            continue
        walls += [[(*a, z0), (*b, z0), (*b, zw)], [(*a, z0), (*b, zw), (*a, zw)]]
        if L < 0.8 * bay:
            continue
        nb = max(1, round(L / bay))
        bw = L / nb
        e = (b - a) / L
        off = np.array([e[1], -e[0]]) * 0.04  # outwards (right of a ccw edge)
        for j in range(nb):
            for k in range(n_st):
                for x, y, w, h, col in WINDOWS[style]:
                    t0, t1 = (j + x / 64) * bw, (j + (x + w) / 64) * bw
                    za = zref + k * fl + (64 - y - h) / 64 * fl
                    zb = zref + k * fl + (64 - y) / 64 * fl
                    p0, p1 = a + e * t0 + off, a + e * t1 + off
                    wins += [([(*p0, za), (*p1, za), (*p1, zb)], col), ([(*p0, za), (*p1, zb), (*p0, zb)], col)]
    if Q is None:
        roof += cap(P, zw)
    else:
        for i in range(n):
            j = (i + 1) % n
            pa, pb, qa, qb = (*P[i], zw), (*P[j], zw), (*Q[i], z_top), (*Q[j], z_top)
            roof += [[pa, pb, qb], [pa, qb, qa]]
        roof += cap(Q, z_top)
    return walls, roof, wins


def write_obj_mtl(path, groups):
    """groups: {material: dict(rgb, tris, uvs (or None), texture (file name or None))}; flat normals."""
    mtl = os.path.splitext(os.path.basename(path))[0] + ".mtl"
    with open(os.path.join(os.path.dirname(path), mtl), "w") as f:
        for name, g in groups.items():
            rgb = (1.0, 1.0, 1.0) if g["texture"] else g["rgb"]
            f.write(f"newmtl {name}\nKa {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\nKd {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\n"
                    f"Ks 0.05 0.05 0.05\nNs 10\nd 1.0\nillum 2\n")
            if g["texture"]:
                f.write(f"map_Kd {g['texture']}\n")
            f.write("\n")
    nv = nt = nvt = 0
    with open(path, "w") as f:
        f.write(f"# campus_gyor_buildings, generated by generate_buildings.py (map frame, metres)\nmtllib {mtl}\no buildings\n")
        for name, g in groups.items():
            if not g["tris"]:
                continue
            T = np.asarray(g["tris"], float)
            N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            f.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in T.reshape(-1, 3)))
            f.write("".join(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in N))
            f.write(f"usemtl {name}\n")
            k = np.arange(len(T))
            if g["uvs"] is not None:
                UV = np.asarray(g["uvs"], float).reshape(-1, 2)
                f.write("".join(f"vt {a:.4f} {b:.4f}\n" for a, b in UV))
                f.write("".join(f"f {nv + 3 * i + 1}/{nvt + 3 * i + 1}/{nt + i + 1} {nv + 3 * i + 2}/{nvt + 3 * i + 2}/{nt + i + 1} "
                                f"{nv + 3 * i + 3}/{nvt + 3 * i + 3}/{nt + i + 1}\n" for i in k))
                nvt += len(UV)
            else:
                f.write("".join(f"f {nv + 3 * i + 1}//{nt + i + 1} {nv + 3 * i + 2}//{nt + i + 1} {nv + 3 * i + 3}//{nt + i + 1}\n"
                                for i in k))
            nv += 3 * len(T)
            nt += len(T)
    return nt


def write_model(model_dir, collision_obj, visual_objs):
    visuals = "\n".join(f"""      <visual name="{os.path.splitext(v)[0]}">
        <geometry><mesh><uri>model://campus_gyor_buildings/meshes/{v}</uri></mesh></geometry>
      </visual>""" for v in visual_objs)
    with open(os.path.join(model_dir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_buildings.py - do not edit by hand.
     Science Park II simulator footprints, each fitted to the PCD (position, rotation, scale, height).
     Facade windows are geometry (sp2_facades), not textures: ogre2 lights textured mesh
     materials without ambient, walls facing away from the sun would be black. -->
<sdf version="1.9">
  <model name="campus_gyor_buildings">
    <static>true</static>
    <link name="link">
{visuals}
      <collision name="collision">
        <geometry><mesh><uri>model://campus_gyor_buildings/meshes/{collision_obj}</uri></mesh></geometry>
      </collision>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(model_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_buildings</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Buildings of the Gyor campus: Science Park II simulator footprints fitted to the lidar map.</description>
</model>
""")


# ------------------------------------------------------------------------ main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sim_data", help="Science Park II simulator data.js (02_forras/src/data.js)")
    p.add_argument("pcd", help="full PCD map (with buildings), x y z ... float32 binary")
    p.add_argument("--ground-grid", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_buildings"))
    p.add_argument("--res", type=float, default=0.25, help="lidar raster resolution [m]")
    p.add_argument("--wall-min", type=int, default=6, help="points per cell that count as a wall")
    p.add_argument("--max-shift", type=float, default=6.0, help="largest shift of a fit [m] (3 m below 80 m^2)")
    p.add_argument("--free-weight", type=float, default=8.0, help="penalty for footprint on open (scanned) ground")
    p.add_argument("--min-fit", type=float, default=0.45, help="outline share within 0.5 m of walls to accept a fit")
    p.add_argument("--min-height-cells", type=int, default=15, help="scanned cells needed to measure the height")
    p.add_argument("--min-area", type=float, default=15.0, help="smaller footprints are dropped [m^2]")
    p.add_argument("--cache", default=None, help="cache file for the lidar rasters (.npz)")
    p.add_argument("--report", default=None, help="CSV report (default: <out-dir>/fit_report.csv)")
    p.add_argument("--preview", default=None, help="preview PNG")
    p.add_argument("--preview-window", type=float, nargs=4, default=None, metavar=("X0", "X1", "Y0", "Y1"))
    args = p.parse_args()

    d = load_sim_data(args.sim_data)
    M = sim_to_map_affine(d["meta"])
    ground = np.load(args.ground_grid)
    land, gx0, gy0, gres = ground["land"], float(ground["x0"]), float(ground["y0"]), float(ground["res"])
    gz = ground["z"]
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]

    def ground_z(xy):
        return ndimage.map_coordinates(zf, [(xy[:, 1] - gy0) / gres - 0.5, (xy[:, 0] - gx0) / gres - 0.5],
                                       order=1, mode="nearest")

    log("lidar rasters")
    cnt, hmax, gcnt, low, hlo, rast = lidar_rasters(args.pcd, ground, args.res, args.cache)
    # open ground: cells with ground returns (closing fills the scan-line gaps)
    FREE = ndimage.binary_closing(gcnt > 0, structure=np.ones((3, 3), bool)).astype(np.float32)
    DT = ndimage.distance_transform_edt(cnt < args.wall_min) * args.res
    seen = ndimage.distance_transform_edt(cnt == 0) * args.res < 15

    log("buildings in the modelled area")
    sel = []
    for i, b in enumerate(d["bld"]):
        P = to_map(b["p"], M)
        poly = Polygon(P)
        if not poly.is_valid or poly.area < args.min_area:
            continue
        cx, cy = poly.centroid.x, poly.centroid.y
        r, c = int((cy - gy0) / gres), int((cx - gx0) / gres)
        if 0 <= r < land.shape[0] and 0 <= c < land.shape[1] and land[r, c]:
            sel.append((i, b, P))
    log(f"  {len(sel)} buildings")

    log("fitting to the lidar walls")
    fits = {}
    for i, b, P in sel:
        B = outline_samples(P)
        cov = float(np.mean(rast.sample(seen.astype(float), B[:, 0], B[:, 1], 0)))
        if cov < 0.2:
            fits[i] = dict(cov=cov, ok=False)
            continue
        c, prm, c0, c1, fit0, fit = fit_building(P, rast, DT, FREE, args)
        # buildings seen from one side only reach fit ~0.5: accept a clear improvement too
        ok = c1 < 0.85 * c0 and (fit >= args.min_fit or (fit >= 0.3 and fit >= fit0 + 0.15))
        fits[i] = dict(cov=cov, ok=ok, c=c, p=prm, cost0=c0, cost=c1, fit0=fit0, fit=fit)
    for i in OVERRIDES:  # corrected by hand: their fit must not steer the displacement field
        if i in fits and ("place" in OVERRIDES[i] or "shift" in OVERRIDES[i]):
            fits[i]["ok"] = False
    acc = [f for f in fits.values() if f["ok"]]
    log(f"  accepted {len(acc)} fits, {len(sel) - len(acc)} buildings follow the displacement field")
    field = Displacement([f["c"] for f in acc], [f["p"][:2] for f in acc])
    os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    field.save(os.path.join(args.out_dir, "sim_displacement.npz"))

    log("heights and meshes")
    import shutil
    shutil.rmtree(os.path.join(args.out_dir, "meshes", "textures"), ignore_errors=True)  # older versions
    groups, rows, outlines = {}, [], []
    for k, (i, b, P) in enumerate(sel):
        if OVERRIDES.get(i, {}).get("skip"):
            continue
        f = fits[i]
        c = np.asarray(Polygon(P).centroid.coords[0])
        if f["ok"]:
            Q, how = similarity(P, f["c"], f["p"]), "fit"
            prm = f["p"]
        else:
            sh = field(c[None])[0]
            Q, how = P + sh, "field"
            prm = (sh[0], sh[1], 0.0, 1.0)
        if OVERRIDES.get(i, {}).get("place") == "sim":
            Q, how, prm = P, "override (sim position)", (0.0, 0.0, 0.0, 1.0)
        if "shift" in OVERRIDES.get(i, {}):
            Q, how = Q + OVERRIDES[i]["shift"], how + "+override"
        poly = Polygon(Q)
        R_, C_ = rast.cells_in(poly.buffer(0.3))
        h_cells = hmax[R_, C_]
        h_cells = h_cells[np.isfinite(h_cells)]
        rt, rd = bool(b.get("rt")), float(b.get("rd") or 0.0)
        h_sim = max(3.0, float(b["h"]))
        hr = min(rd * 0.85, 9.0 if b.get("fs") == "church" else 5.5) if rt else 0.0
        sim_top = (max(2.7, h_sim - hr * 0.5) + hr) if rt else h_sim
        inner = poly.buffer(-1.5)
        Ri, Ci = rast.cells_in(inner) if not inner.is_empty else (np.zeros(0, int), np.zeros(0, int))
        roof_cov = float(np.isfinite(hmax[Ri, Ci]).mean()) if len(Ri) else 0.0
        if len(h_cells) >= args.min_height_cells:
            top = float(np.clip(np.percentile(h_cells, 95), 2.5, 60.0))
            if roof_cov >= 0.3:
                h_src = "pcd"
            else:  # roof not scanned (walls only): the measurement is a lower bound
                h_src = "pcd" if top >= sim_top else "sim (pcd lower bound)"
                top = max(top, sim_top)
        else:
            top = sim_top
            h_src = "sim"
        if "height" in OVERRIDES.get(i, {}):
            top, h_src = OVERRIDES[i]["height"], "override"
        eave = max(2.5, top - hr) if rt else top
        Bz = ground_z(outline_samples(np.vstack([Q, Q[:1]]) if not np.allclose(Q[0], Q[-1]) else Q))
        zref = float(np.median(Bz))
        z0 = float(Bz.min()) - 0.5
        fs = b.get("fs") if b.get("fs") in PAL else "house"
        pc, pu, passages = find_passages(Q, top, rast, FREE, low, hlo)
        walls, roof, wins = [], [], []
        for part, bottom in (split_passages(Q, pc, pu, passages) if passages else [(Q, None)]):
            if bottom is None:
                w_, r_, n_ = building_mesh(part, z0, zref, zref + eave, zref + top, rt, rd, fs)
            else:  # raised part: flat, underside from the PCD, closed below
                zb = zref + bottom
                w_, r_, n_ = building_mesh(part, zb, zb, zref + eave, zref + eave, False, 0.0, fs)
                r_ += [[a, cc, b] for a, b, cc in cap(ccw(part), zb)]
            walls += w_
            roof += r_
            wins += n_
        if "wall" in OVERRIDES.get(i, {}):
            wcol = hexrgb(OVERRIDES[i]["wall"])
        elif b.get("wc") is not None and fs != "mesh":
            wcol = np.array([(b["wc"] >> 16) & 255, (b["wc"] >> 8) & 255, b["wc"] & 255]) / 255.0
        else:
            pal = PAL[fs]
            wcol = hexrgb(pal[i % len(pal)]) * (0.93 + 0.12 * ((i * 7919) % 100) / 100)
        rcol = (np.array([(b["rc"] >> 16) & 255, (b["rc"] >> 8) & 255, b["rc"] & 255]) / 255.0
                if b.get("rc") is not None else wcol * 0.8) * 1.12
        if "roof" in OVERRIDES.get(i, {}):
            rcol = hexrgb(OVERRIDES[i]["roof"])

        def add(kind, rgb, tris):
            q = tuple(np.round(np.clip(rgb, 0, 1) * 15).astype(int))
            name = f"{kind}_{q[0]}_{q[1]}_{q[2]}"
            if OVERRIDES.get(i, {}).get("detailed"):
                return
            groups.setdefault(name, dict(rgb=np.array(q) / 15.0, tris=[], uvs=None, texture=None))["tris"].extend(tris)

        if "tower" in OVERRIDES.get(i, {}):
            t = OVERRIDES[i]["tower"]
            tparts, twins = tower_mesh(Q, t["toward"], t["size"], z0, zref, t["shaft"], t["top"], wcol)
            for kind, rgb, tris in tparts:
                add(kind, rgb, tris)
            wins += twins
        add("wall", wcol, walls)
        add("roof", rcol, roof)
        for col in {c for _, c in wins}:  # the simulator multiplies the pattern by the wall colour
            add("win", hexrgb(col) * wcol, [t for t, c in wins if c == col])
        rows.append(dict(index=i, name=b.get("n", ""), cls=b.get("c", ""), fs=fs, placed=how,
                         x=round(poly.centroid.x, 1), y=round(poly.centroid.y, 1),
                         coverage=round(f["cov"], 2), fit_before=round(f.get("fit0", 0), 2), fit=round(f.get("fit", 0), 2),
                         dx=round(prm[0], 2), dy=round(prm[1], 2), rot_deg=round(np.degrees(prm[2]), 2),
                         scale=round(prm[3], 3), h_sim=round(sim_top, 1), height=round(top, 1), height_from=h_src,
                         roof_scanned=round(roof_cov, 2),
                         roof="pitched" if rt else "flat", area=round(poly.area, 1),
                         passage=";".join(f"{s1 - s0:.1f}m@{b:.1f}m" for s0, s1, b in passages)))
        outlines.append((P, Q, how))

    obj = os.path.join(args.out_dir, "meshes", "buildings.obj")
    for old in os.listdir(os.path.join(args.out_dir, "meshes")):
        if old.endswith((".obj", ".mtl")):
            os.remove(os.path.join(args.out_dir, "meshes", old))
    nt = write_obj_mtl(obj, groups)
    # collision without the window quads
    write_obj_mtl(os.path.join(args.out_dir, "meshes", "buildings_collision.obj"),
                  {k: g for k, g in groups.items() if not k.startswith("win_")})
    write_model(args.out_dir, "buildings_collision.obj", ["buildings.obj"])
    rep = args.report or os.path.join(args.out_dir, "fit_report.csv")
    with open(rep, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nf = sum(r["placed"] == "fit" for r in rows)
    nh = sum(r["height_from"] == "pcd" for r in rows)
    sh = np.array([np.hypot(r["dx"], r["dy"]) for r in rows if r["placed"] == "fit"])
    log(f"  {len(rows)} buildings, {nt} triangles, {len(groups)} materials -> {obj}")
    log(f"  placed by fit {nf}, by field {len(rows) - nf}; height from pcd {nh}; "
        f"fit shift median {np.median(sh):.2f} m, max {sh.max():.2f} m")
    log(f"  report {rep}")

    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(18, 18))
        ext = [rast.x0, rast.x0 + cnt.shape[1] * rast.res, rast.y0, rast.y0 + cnt.shape[0] * rast.res]
        ax.imshow(np.log1p(cnt), origin="lower", extent=ext, cmap="gray_r", vmax=4)
        for P, Q, how in outlines:
            ax.plot(P[:, 0], P[:, 1], "r-", lw=0.5)
            ax.plot(*np.vstack([Q, Q[:1]]).T, "-", color="tab:blue" if how == "fit" else "orange", lw=1.0)
        allq = np.vstack([q for _, q, _ in outlines])
        win = args.preview_window or (allq[:, 0].min() - 20, allq[:, 0].max() + 20,
                                      allq[:, 1].min() - 20, allq[:, 1].max() + 20)
        ax.set_xlim(win[0], win[1])
        ax.set_ylim(win[2], win[3])
        ax.set_aspect("equal")
        ax.set_title("red: simulator (projected), blue: fitted to the PCD walls, orange: displacement field")
        fig.tight_layout()
        fig.savefig(args.preview, dpi=80)
        log(f"  preview {args.preview}")


if __name__ == "__main__":
    main()
