#!/usr/bin/env python3
"""Moves the trees that stand on a sidewalk to the nearest free place beside it (model campus_gyor_trees).

The tree positions are the crown tops of the lidar map, not the trunks, and the
simulator's trees do not know the sidewalks. Run it after generate_sidewalks.py and
generate_trees.py; a second run changes nothing. Edits trees.csv, trees.obj and trunks.obj.
"""
import csv
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_traffic_lanes import read_ground, read_obj  # noqa: E402

MODELS = os.path.join(os.path.dirname(HERE), "models")
TREES = os.path.join(MODELS, "campus_gyor_trees")
RES = 0.1
CLEAR = {"campus_gyor_sidewalks/meshes/sidewalks.obj": 0.5, "campus_gyor_road/meshes/asphalt.obj": 0.5,
         "campus_gyor_road/meshes/parking.obj": 0.3, "campus_gyor_buildings/meshes/buildings_collision.obj": 1.2,
         "campus_gyor_detailed_buildings/meshes/collision.obj": 1.2, "campus_gyor_street_details/meshes/collision.obj": 0.5}
REACH = 7.0         # [m] a tree that would have to go further stays
SPACING = 1.5       # [m] between two trunks


def moves(P, tris):
    """Shift of every tree (n,2); zero where it stands well."""
    out = np.zeros_like(P)
    n = int(2 * (REACH + 2) / RES)
    yy, xx = np.mgrid[:n, :n]
    c = np.stack([xx, yy], -1) * RES + RES / 2 - (REACH + 2)       # cell centres seen from the tree
    d = np.hypot(c[..., 0], c[..., 1])
    for i, p in enumerate(P):
        taken = np.zeros((n, n), bool)
        for j, (name, clear) in enumerate(CLEAR.items()):
            T = tris[name]
            T = T[(np.abs(T - p).min(1) < REACH + 2).all(1) | ((T.min(1) < p) & (T.max(1) > p)).all(1)]
            m = np.zeros((n, n), np.uint8)
            for t in T:
                cv2.fillPoly(m, [np.round((t - p + REACH + 2) / RES).astype(np.int32)], 1)
            if j == 0 and not m[d < 0.35].any():
                break               # trunk not on a sidewalk
            taken |= ndimage.distance_transform_edt(m == 0) * RES < clear if m.any() else False
        else:
            for q in np.delete(P + out, i, 0):
                if np.abs(q - p).max() < REACH + 2:
                    taken |= np.hypot(*np.moveaxis(c - (q - p), -1, 0)) < SPACING
            free = np.where(taken, np.inf, d)
            k = np.unravel_index(free.argmin(), free.shape)
            if free[k] < REACH:
                out[i] = c[k]
            else:
                print(f"  no free place for the tree at {p}")
    return out


def shift_mesh(path, P, D, dz):
    """Moves the bodies of the mesh that stand at the trees P by D and dz."""
    lines = open(path).readlines()
    at = [i for i, x in enumerate(lines) if x.startswith("v ")]
    V = np.array([[float(t) for t in lines[i].split()[1:4]] for i in at])
    F = np.array([[int(t.split("/")[0]) - 1 for t in x.split()[1:4]] for x in lines if x.startswith("f ")])
    _, weld = np.unique(np.round(V, 2), axis=0, return_inverse=True)
    G = weld.reshape(-1)[F]
    m = weld.max() + 1
    _, body = connected_components(coo_matrix((np.ones(2 * len(G)), (G[:, [0, 1]].T.ravel(), G[:, [1, 2]].T.ravel())), (m, m)), directed=False)
    body = body[weld.reshape(-1)]
    moved = 0
    for b in np.unique(body):
        q = np.flatnonzero(body == b)
        c = (V[q, :2].min(0) + V[q, :2].max(0)) / 2
        k = np.hypot(*(P - c).T).argmin()
        if D[k].any() and np.hypot(*(P[k] - c)) < 0.4:
            moved += 1
            for i in q:
                x = V[i] + [*D[k], dz[k]]
                lines[at[i]] = "v %.2f %.2f %.2f\n" % tuple(x)
    with open(path, "w") as f:
        f.writelines(lines)
    return moved


def main():
    name = os.path.join(TREES, "trees.csv")
    rows = list(csv.reader(open(name)))
    P = np.array([[float(v) for v in r[:2]] for r in rows[1:]])
    tris = {}
    for k in CLEAR:
        V, F = read_obj(os.path.join(MODELS, k))
        tris[k] = V[F][:, :, :2]
    D = np.round(moves(P, tris), 2)
    on = D.any(1)
    if not on.any():
        return print("no tree on a sidewalk")
    ground = read_ground(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground.obj"))
    z = [np.ma.filled(ground(*q.T), np.nan) for q in (P, P + D)]
    dz = np.nan_to_num(z[1] - z[0])
    for m in ("trees.obj", "trunks.obj"):
        print(f"{m}: {shift_mesh(os.path.join(TREES, 'meshes', m), P, D, dz)} bodies moved")
    for r, p, d in zip(rows[1:], P, D):
        if d.any():
            print(f"  {p} -> {(p + d).round(2)}, {np.hypot(*d):.1f} m")
            r[:2] = ["%.2f" % v for v in p + d]
    with open(name, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
