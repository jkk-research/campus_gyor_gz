#!/usr/bin/env python3
"""Takes wrong steps out of the roads: moves the ground, and everything on it, up or down.

The ground follows the PCD, and there it has two faults that a car feels:
  * the PCD consists of two parts that do not fit in height. South of a line through the campus the
    ground lies 0.4 - 0.7 m too low (LOW); where a road crosses the line it had a step, 0.55 m
    at the roundabout in front of the Spar;
  * where the PCD shows nothing the heights are interpolated, up to 2.5 m off, with ramps of up to
    28 % where the filled areas meet.
The elevations of the lanelet2 map run smoothly there. So the roads get them in these places; the
ground beside them follows smoothly, the seam (SEAM) is levelled. Elsewhere the ground stays as it is.

What lies on the ground (DRAPED) keeps its distance to it at every corner; buildings, trees and other
things with a level base (STANDING) move as a whole and keep it at the lowest corner of the base; so do
the poses in MODELS_WITH_POSES. Run it last; a second run changes next to nothing.
Afterwards: generate_gates_signs.py, surfaces.py, generate_traffic_lanes.py, generate_route.py.

  correct_heights.py --lanelet lanelet2_map_2026_12_03.osm
"""
import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_traffic_lanes import read_ground, read_lanelets, read_obj, tags  # noqa: E402

MODELS = os.path.join(os.path.dirname(HERE), "models")
GROUND = "campus_gyor_ground/meshes/"
ASPHALT = "campus_gyor_road/meshes/asphalt.obj"
ON_ASPHALT = "campus_gyor_road/meshes/white.obj", "campus_gyor_sidewalks/meshes/sidewalks.obj"        # as far as they lie on it
DRAPED = [GROUND + f for f in ("ground.obj", "ground_colour.obj", "ground_colour_simple.obj")] + [
    ASPHALT, "campus_gyor_road/meshes/parking.obj", *ON_ASPHALT]
# solid bodies, what is seen of them (goes with the bodies), largest thing that moves as a whole [m]
STANDING = [(f"campus_gyor_{a}.obj", [f"campus_gyor_{b}.obj" for b in bs], size) for a, bs, size in (
    ("buildings/meshes/buildings_collision", ["buildings/meshes/buildings"], 999),
    ("detailed_buildings/meshes/collision", ["detailed_buildings/meshes/buildings"], 999),
    ("trees/meshes/trunks", ["trees/meshes/trees"], 999), ("borozo/meshes/collision", ["borozo/meshes/borozo"], 60),
    ("street_details/meshes/collision", ["street_details/meshes/street"], 12))]
MODELS_WITH_POSES = "campus_gyor_hooks", "campus_gyor_bridge_lamps"

# border between the parts of the PCD at the roundabout
SEAM = [(38, 8), (39, 25), (42, 40), (50, 53), (60, 57), (75, 56), (90, 54), (100, 53), (110, 50), (120, 46), (128, 42),
        (134, 37), (139, 28), (142, 12), (147, -3)]
# x, y, radius: a patch of the lower part beside the roundabout; a low roof that was taken for ground
PATCHES = (122.5, 56.0, 12.0), (-408.0, -545.0, 34.0)
CROSSINGS = [(-43, 10), (-41, 26), (-32, 28), (-28, 14)], [(0, 17), (17, 17)]       # the same border on the roads north of the campus road
LOW = [*SEAM, (136, -20), (132, -60), (90, -75), (30, -80), (0, -45), (-60, -30), (-125, -25), (-125, 2), (-60, 11), *CROSSINGS[0], *CROSSINGS[1]]
# lanelets whose elevation is wrong itself: passage of the laboratories, access and yard of the parking deck
DOUBTFUL = 102190, 102191, 102192, 102195, 102199, 106243, 106250
SMOOTH = 8.0         # [m] of the elevations along the road: the nodes are up to 0.1 m off


def lanelet_heights(path, grid):
    """Elevation of the lanelet surfaces on the grid (nan elsewhere), without DOUBTFUL."""
    x0, y0, shape = grid
    ele = {n.get("id"): float(tags(n).get("ele", "nan")) for n in ET.parse(path).getroot().findall("node")}
    total, count = np.zeros(shape), np.zeros(shape)
    for k, v in read_lanelets(path).items():
        if k in DOUBTFUL:
            continue
        sides = []
        for P, ids in ((v["L"], v["left"]), (v["R"], v["right"])):
            sides.append((np.c_[P, [ele[i] for i in ids]], np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]))
        n = int(max(s[-1] for _, s in sides) / 0.4) + 2
        a, b = (np.stack([np.interp(np.linspace(0, s[-1], n), s, P[:, i]) for i in range(3)], 1) for P, s in sides)
        for t in np.linspace(0, 1, int(np.hypot(*(a - b)[:, :2].T).max() / 0.4) + 2):
            q = a * (1 - t) + b * t
            i, j = np.floor(q[:, 1] - y0).astype(int), np.floor(q[:, 0] - x0).astype(int)
            np.add.at(total, (i, j), q[:, 2])
            np.add.at(count, (i, j), 1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def blur(a, sigma):
    """Gaussian mean of the cells that have a value."""
    m = np.isfinite(a)
    w = ndimage.gaussian_filter(m.astype(float), sigma)
    return np.where(m, ndimage.gaussian_filter(np.where(m, a, 0.0), sigma) / np.maximum(w, 1e-9), np.nan)


def correction(g, path):
    """Height difference on the grid of ground_grid.npz, and where the old shape of the ground is given up."""
    x0, y0, z = float(g["x0"]), float(g["y0"]), g["z"].astype(float)
    land, measured = np.isfinite(z), g["measured"]

    def cells(P, closed):
        m = np.zeros(z.shape, np.uint8)
        q = [np.round((np.array(P, float) - (x0 + 0.5, y0 + 0.5)) * 16).astype(np.int32)]
        cv2.fillPoly(m, q, 1, shift=4) if closed else cv2.polylines(m, q, False, 1, 9, shift=4)
        return m > 0
    low = cells(LOW, True)
    seam = cells(SEAM, False) | np.any([cells(q, False) for q in CROSSINGS], axis=0)
    yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    patch = np.any([np.hypot(xx + x0 + 0.5 - x, yy + y0 + 0.5 - y) < r for x, y, r in PATCHES], axis=0)
    # scanned: most of the neighbourhood is, not only a few far points
    scanned = ndimage.uniform_filter(measured.astype(float), 7) > 0.5

    lane = blur(lanelet_heights(path, (x0, y0, z.shape)), SMOOTH)
    good = land & scanned & ~low & np.isfinite(lane)
    offset = float(np.median((z - lane)[good]))
    print(f"  ground above the lanelet elevations where both are good: {offset:.2f} m ({good.sum()} m2)")
    wrong = land & np.isfinite(lane) & (low | ~scanned) & ~seam & ~patch
    target = np.where(wrong, lane + offset - z, 0.0)
    # the lower part rises as a whole and keeps its measured shape up to 8 cm; more than that are patches of the other part
    whole = blur(np.where(wrong & low, target, np.nan), 10.0)
    rest = target - whole
    target = np.where(wrong & low, whole + np.sign(rest) * np.maximum(np.abs(rest) - 0.08, 0.0), target)
    keep = land & scanned & ~low & ~seam & ~patch                # as measured
    water = land & ndimage.binary_dilation(g["river"] & ~g["deck"], iterations=4)
    weight = np.where(wrong, 1.0, np.where(keep, 0.01, 0.0)) + np.where(g["deck"] | water, 1.0, 0.0)
    target = np.where(g["deck"] | water, 0.0, target)

    # filled land beside such a road is filled anew between the road and what is known, but not the islands
    beside, _ = ndimage.label(land & ~np.isfinite(lane))
    island = np.append(False, np.bincount(beside.ravel())[1:] < 1500)[beside]
    anew = ndimage.binary_dilation(wrong & ~scanned & (abs(target) > 0.2), structure=np.ones((3, 3)), iterations=30)
    anew &= land & ~scanned & ~wrong & ~water & ~g["deck"] & ~island

    # least squares: smooth difference, the targets, no slope of the old ground in the seam and the new filling
    index = -np.ones(z.shape, int)
    index[land] = np.arange(land.sum())
    n, rows, cols, vals, b = land.sum(), [], [], [], (weight * target)[land]
    b = b.astype(float)
    level = seam | patch | anew | (wrong & ~scanned)
    for a, c in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        m = land[a] & land[c]
        i, j = index[a][m], index[c][m]
        flat = (level[a] | level[c]) & ~(island[a] | island[c])
        r = np.where(flat[m], (z[a] - z[c])[m], 0.0)                       # wanted difference c - a
        r = np.where((wrong[a] & wrong[c])[m], (target[c] - target[a])[m], r)
        rows += [i, j, i, j]
        cols += [i, j, j, i]
        one = np.ones(len(i))
        vals += [one, one, -one, -one]
        np.add.at(b, i, -r)
        np.add.at(b, j, r)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr()
    A = A + diags(weight[land] + 1e-7)
    dz = np.full(z.shape, np.nan)
    dz[land] = spsolve(A.tocsc(), b)
    return dz, level


def sampler(g, a):
    """Values of the grid at any position: bilinear between the cell centres, outside of the land from the nearest cell."""
    _, (i, j) = ndimage.distance_transform_edt(~np.isfinite(a), return_indices=True)
    full = a[i, j]
    x0, y0 = float(g["x0"]) + 0.5, float(g["y0"]) + 0.5
    return lambda x, y: ndimage.map_coordinates(full, [np.asarray(y) - y0, np.asarray(x) - x0], order=1, mode="nearest")


def parts(V, F):
    """Number of the connected part each vertex belongs to (corners at the same place are one)."""
    _, u = np.unique(V.round(3), axis=0, return_inverse=True)
    n = u.max() + 1
    i = np.concatenate([u[F[:, 0]], u[F[:, 1]]])
    j = np.concatenate([u[F[:, 1]], u[F[:, 2]]])
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1][u]


def bodies(V, F, d, ground, largest):
    """Parts with a level base that reaches the ground: vertices, points along the base, height difference."""
    part = parts(V, F)
    order = np.argsort(part, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(part))[:-1])
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges = np.split(E[np.argsort(part[E[:, 0]], kind="stable")], np.cumsum(np.bincount(part[E[:, 0]], minlength=len(groups)))[:-1])
    out = []
    for g, e in zip(groups, edges):
        z = V[g, 2]
        b = g[z < z.min() + 0.05]
        size, foot = np.hypot(*np.ptp(V[g, :2], axis=0)), np.hypot(*np.ptp(V[b, :2], axis=0))
        if z.min() - np.nanmax(ground[b]) > 0.5 or foot < 0.5 * size or np.ptp(z) < 0.05 or size > largest:
            continue
        was, now = ground[b], ground[b] + d[b]
        depth = min(0.15, np.nanmin(was) - z.min())            # what is in the ground stays in it
        if depth < -0.5 and np.ptp(was) > np.ptp(now) + 0.5:
            depth = 0.5                                        # it hung over a step that is gone
        e = V[e[(V[e, 2] < z.min() + 0.05).all(1)]][:, :, :2]    # along the walls, not only their corners
        n = 2 + int(np.hypot(*(e[:, 1] - e[:, 0]).T).max(initial=0) / 0.1)
        line = [e[:, 0] * (1 - t) + e[:, 1] * t for t in np.linspace(0, 1, n)] if len(e) else []
        out.append((g, np.concatenate([V[b, :2], *line]), d[b], np.nanmin(now) - depth - z.min()))

    # volumes that touch are one building
    corner = np.repeat(np.arange(len(out)), [len(q[2]) for q in out])
    pairs = cKDTree(np.concatenate([q[1][:len(q[2])] for q in out])).query_pairs(0.05, output_type="ndarray")
    i, j = corner[pairs[:, 0]], corner[pairs[:, 1]]
    house = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(out), len(out))), directed=False)[1]
    for h in range(house.max() + 1):
        k = np.flatnonzero(house == h)
        v = min(np.median(np.concatenate([out[i][2] for i in k])), min(out[i][3] for i in k))
        for i in k:
            out[i] = out[i][0], out[i][1], v
    return groups, out


def standing(V, F, move, below, largest, solid=None):
    """Difference of every vertex when things with a level base move as a whole.

    solid: result of this function for the solid bodies of the same things: (vertices, differences, bodies)."""
    d, ground = move(V[:, 0], V[:, 1]), below(V[:, 0], V[:, 1])
    groups, base = bodies(V, F, d, ground, largest)
    done = np.zeros(len(V), bool)
    if solid is None:
        for g, _, v in base:
            d[g], done[g] = v, True
        span = [(V[g, 2].min(), V[g, 2].max() + 0.5) for g, _, _ in base]
        same = None
    else:
        V0, d0, base, span = solid
        same = cKDTree(V0)
    trees = [cKDTree(q) for _, q, _ in base]
    everything = cKDTree(np.concatenate([q for _, q, _ in base]))
    owner = np.repeat(np.arange(len(base)), [len(q) for _, q, _ in base])
    for g in groups:
        if done[g[0]]:
            continue
        if same is not None:
            gap, i = same.query(V[g])
            hit = gap < 0.02
            if hit.any():                                      # corners of a body
                nearest = cKDTree(V[g[hit]]).query(V[g])[1] if np.ptp(d0[i[hit]]) > 0.01 else np.zeros(len(g), int)
                d[g] = d0[i[hit]][nearest]
                continue
        # window, roof or crown: goes with the nearest wall or trunk, best one that is as high;
        # what lies on the ground beside it keeps its distance to the ground at every corner
        low = np.nanmin(V[g, 2] - ground[g]) < 0.3 and (same is not None or largest < 999)
        if low and same is None:
            continue
        xy, z = V[g, :2], V[g, 2].mean()
        near = np.unique(owner[everything.query(np.vstack([xy, xy.mean(0)]), k=min(200, len(owner)))[1]])
        far = [trees[k].query(xy)[0].mean() + (0.0 if span[k][0] < z < span[k][1] else 0.5) for k in near]
        if min(far) < (0.3 if low else 10.0):
            d[g] = base[near[int(np.argmin(far))]][2]
    return d, (V, d, base, span)


def shaded(V, F, corners, normals, d):
    """New normals where the slope changed visibly: additional lines vn, and the index of every corner."""
    def face_normals(Z):
        a, b = V[F[:, 1], :2] - V[F[:, 0], :2], V[F[:, 2], :2] - V[F[:, 0], :2]
        p, q = Z[F[:, 1]] - Z[F[:, 0]], Z[F[:, 2]] - Z[F[:, 0]]
        n = np.stack([a[:, 1] * q - p * b[:, 1], p * b[:, 0] - a[:, 0] * q, a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)
        n[np.abs(n[:, 2]) < 1e-6] = 0.0                          # skirts: upright, they stay
        return n
    _, place = np.unique(V[:, :2], axis=0, return_inverse=True)

    def corner_normals(n):
        total = np.zeros((place.max() + 1, 3))
        for k in range(3):
            np.add.at(total, place[F[:, k]], n)
        return total[place[F]]

    def unit(n):
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    before, after = face_normals(V[:, 2]), face_normals(V[:, 2] + d)
    even = (corners == corners[:, :1]).all(1)[:, None, None]     # one normal for the face, otherwise smooth
    before, after = (unit(np.where(even, n[:, None], corner_normals(n))) for n in (before, after))
    changed = (np.linalg.norm(after - before, axis=2) > 0.02) & (np.abs(after[:, :, 2]) > 0)
    more, index = np.unique(np.round(after[changed], 3) + 0.0, axis=0, return_inverse=True)
    corners = corners.copy()
    corners[changed] = len(normals) + index
    return more, corners


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lanelet", required=True)
    p.add_argument("--models", default=MODELS)
    args = p.parse_args()

    def path(f):
        return os.path.join(args.models, f)
    grid = path(GROUND + "ground_grid.npz")
    g = dict(np.load(grid))
    dz, given_up = correction(g, args.lanelet)
    print(f"  ground moved by {np.nanmin(dz):.2f} .. {np.nanmax(dz):.2f} m, more than 5 cm on {(abs(dz) > 0.05).sum() / 1e4:.1f} ha")

    # the ground first: its corners take the difference from the grid, or its height where the old shape
    # is given up (the mesh cuts the corners of a step); everything else follows the new ground
    old, road = read_ground(path(DRAPED[0])), read_ground(path(ASPHALT))
    at, height, before = (sampler(g, a) for a in (dz, g["z"] + dz, g["z"]))
    inside = sampler(g, np.where(np.isfinite(dz), given_up, np.nan).astype(float))
    new = None

    def difference(V):
        if inside(V[:, 0], V[:, 1]).max() == 0:
            return at(V[:, 0], V[:, 1])
        _, one, same = np.unique(V[:, :2], axis=0, return_index=True, return_inverse=True)
        top = np.full(len(one), -np.inf)
        np.maximum.at(top, same, V[:, 2])                        # the skirts have a second corner below the edge
        return np.where(inside(V[:, 0], V[:, 1]) > 0.5, height(V[:, 0], V[:, 1]) - top[same], at(V[:, 0], V[:, 1]))

    def change(a, b, x, y):
        return np.ma.filled(np.ma.asarray(b(x, y)) - np.ma.asarray(a(x, y)), np.nan)

    def move(x, y):
        a = change(old, new, x, y)
        return np.where(np.isfinite(a), a, at(x, y))

    def below(x, y):
        a = np.ma.filled(np.ma.asarray(old(x, y)), np.nan)
        return np.where(np.isfinite(a), a, before(x, y))
    solid = None
    for f, first, largest in [(f, None, None) for f in DRAPED] + [q for a, bs, size in STANDING for q in ((a, True, size), *((b, False, size) for b in bs))]:
        with open(path(f)) as fh:
            lines = fh.readlines()
        V, F = read_obj(path(f))
        if new is None:
            d = difference(V)
        elif largest:
            d, solid = standing(V, F, move, below, largest, None if first else solid)
        else:
            d = move(V[:, 0], V[:, 1])
        if f in ON_ASPHALT:
            on = change(road, read_ground(path(ASPHALT)), V[:, 0], V[:, 1])
            d = np.where(np.isfinite(on), on + 0.01 * (np.abs(on) > 0.05), d)       # 1 cm more: the asphalt below has bent
        if f.startswith(GROUND):
            corners = np.array([[q.split("//")[1] for q in ln.split()[1:]] for ln in lines if ln.startswith("f ")], int) - 1
            normals = np.array([ln.split()[1:] for ln in lines if ln.startswith("vn ")], float)
            more, corners = shaded(V, F, corners, normals, d)
            faces = iter(np.stack([F, corners], 2) + 1)
            lines = [ln if not ln.startswith("f ") else "f %d//%d %d//%d %d//%d\n" % tuple(next(faces).ravel()) for ln in lines]
            last = max(i for i, ln in enumerate(lines) if ln.startswith("vn "))
            lines[last + 1:last + 1] = ["vn %.3f %.3f %.3f\n" % tuple(n) for n in more]
        moved = zip(V[:, 2], d)
        with open(path(f), "w") as fh:
            for ln in lines:
                z, up = next(moved) if ln.startswith("v ") else (0.0, 0.0)
                fh.write("v %s %s %.3f\n" % (*ln.split()[1:3], z + up) if abs(up) > 5e-4 else ln)
        print(f"  {f}: {(abs(d) > 0.005).sum()} of {len(V)} vertices, {d.min():+.2f} .. {d.max():+.2f} m")
        new = new or read_ground(path(f))
    for f in MODELS_WITH_POSES:
        with open(path(f + "/model.sdf")) as fh:
            text = fh.read()

        def pose(m):
            x, y, z = (float(q) for q in m.group(1).split()[:3])
            return f"<pose>{' '.join(m.group(1).split()[:2])} {z + float(move([x], [y])[0]):.2f} {' '.join(m.group(1).split()[3:])}</pose>"
        with open(path(f + "/model.sdf"), "w") as fh:
            fh.write(re.sub(r"<pose>(.*?)</pose>", pose, text))
    g["z"] = (g["z"] + dz).astype(np.float32)
    np.savez_compressed(grid, **g)


if __name__ == "__main__":
    main()
