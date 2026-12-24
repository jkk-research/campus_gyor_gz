#!/usr/bin/env python3
"""Ground meshes: holes for ramp, stair and bank, paved yard, fewer triangles.

The ground grid (1 m) smooths the steps of the terrain. At the entrance of Igazgatasi
epulet the ground would stick out of the ramp, so it sinks by 1 m along ENTRANCE_CUT
(generate_street_details.py). At Uveges it is left out along HOLE (uveges_yard.py), the
model campus_gyor_street_details closes the hole. The light coloured ground
(ground_colour_simple.obj) also gets the paving of the yard and the terrace there and of
the square at the Spar (SPAR_SQUARE), the car park at the dormitory (dorm_parking.py), and
neighbouring triangles are merged where the surface stays within TOL (outlines: EDGE).
Run it after generate_ground.py and generate_ground_colour.py; a mesh that is already
done is left alone.
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dorm_parking as D  # noqa: E402
import uveges_yard as Y  # noqa: E402
from generate_street_details import ENTRANCE_CUT, cut  # noqa: E402
from simplify_road import simplify  # noqa: E402

MESHES = os.path.join(os.path.dirname(HERE), "models", "campus_gyor_ground", "meshes")
MARK = "# cut: entrance of Igazgatasi epulet, yard at Uveges, car park at the dormitory\n"
DEPTH = 1.0
# paving between the footpath and the houses at the Spar (intensity of the ground returns), convex rings
SPAR_SQUARE = [[(122.5, -1.5), (121.2, -9.0), (138.4, -7.5), (148.5, -4.0), (135.5, 17.5), (130.5, 21.5), (127.5, 17.0)],
               [(121.2, -9.0), (118.5, -17.5), (122.7, -23.2), (128.0, -23.2), (138.4, -7.5)],
               [(122.7, -23.2), (128.6, -38.0), (131.5, -45.0), (136.0, -49.5), (128.0, -23.2)]]
COLOURS = {**Y.COLOURS, **D.COLOURS}
TOL, EDGE = 0.008, 0.02     # [m] height, outlines sideways


def fan(q):
    return [q[[0, i, i + 1]] for i in range(1, len(q) - 1)]


def carve(T, K, rings, action):
    """action(piece, kind) -> (piece, kind) or None for the pieces inside of the rings; T: (n, 3, 6)."""
    lo, hi = np.concatenate(rings).min(0), np.concatenate(rings).max(0)
    near = (T[:, :, :2].max(1) > lo).all(1) & (T[:, :, :2].min(1) < hi).all(1)
    t, k = [], []
    for i in np.flatnonzero(near):
        out, inner = cut(T[i], rings)
        if not inner:
            t.append(T[i])
            k.append(K[i])
            continue
        for q, m in [(q, K[i]) for q in out] + [r for r in (action(q, K[i]) for q in inner) if r]:
            for f in fan(q):
                a, b = f[1] - f[0], f[2] - f[0]
                if abs(a[0] * b[1] - a[1] * b[0]) > 1e-5:
                    t.append(f)
                    k.append(m)
    return np.concatenate([T[~near], np.array(t).reshape(-1, 3, 6)]), np.concatenate([K[~near], np.array(k, dtype=K.dtype)])


def weld(P, tol=0.002):
    """Points -> index of the first point within tol."""
    first = np.arange(len(P))
    for a, b in sorted(map(tuple, cKDTree(P).query_pairs(tol))):
        first[b] = first[a]
    return first


def paint(T, K):
    """Paving of the yard: islands keep their colour."""
    for name, rings in (("road", D.ROAD), ("lot", D.LOT), ("pavers", Y.PAVERS + SPAR_SQUARE + D.CONCRETE), ("terrace", Y.TERRACE), ("yard", Y.PAVED)):
        def action(q, k, name=name):
            return q, k if k in COLOURS else name
        if name != "yard":
            T, K = carve(T, K, rings, action)
            continue
        old = K.copy()
        T, K = carve(T, K, Y.ISLANDS, lambda q, k: (q, k if k in COLOURS else "+" + k))
        T, K = carve(T, K, rings, lambda q, k: (q, k if k in COLOURS or k[0] == "+" else name))
        K = np.array([k.lstrip("+") for k in K], dtype=old.dtype)
    return T, K


def main():
    for name in ("ground.obj", "ground_colour.obj", "ground_colour_simple.obj"):
        path = os.path.join(MESHES, name)
        lines = open(path).readlines()
        if MARK in lines:
            print(name, "is already done")
            continue
        if any(x.startswith("# cut:") for x in lines):
            raise SystemExit(f"{name} has an older cut: generate it again (or take it from git) first")
        V = np.array([[float(t) for t in x.split()[1:4]] for x in lines if x.startswith("v ")])
        N = np.array([[float(t) for t in x.split()[1:4]] for x in lines if x.startswith("vn ")])
        T, K, mat = [], [], ""
        for x in lines:
            if x.startswith("usemtl"):
                mat = x.split()[1]
            elif x.startswith("f "):
                c = [t.split("/") for t in x.split()[1:]]
                P = V[[int(t[0]) - 1 for t in c]]
                T.append(np.c_[P, N[[int(t[2]) - 1 for t in c]] if len(N) else np.zeros((3, 3))])
                K.append(mat)
        T, K = np.array(T), np.array(K, dtype="U16")
        n0 = len(T)
        T, K = carve(T, K, ENTRANCE_CUT, lambda q, k: (q - [0, 0, DEPTH, 0, 0, 0], k))
        T, K = carve(T, K, Y.HOLE, lambda q, k: None)
        if name == "ground_colour_simple.obj":
            T, K = paint(T, K)
            nz = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3])[:, 2]
            flat = np.abs(nz) > 1e-5
            P = T[flat].reshape(-1, 6)
            rep = weld(P[:, :3])
            used, F = np.unique(rep, return_inverse=True)
            F = F.reshape(-1, 3)
            F = np.where(nz[flat][:, None] < 0, F[:, [0, 2, 1]], F)
            ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
            F, k = F[ok], K[flat][ok]
            G, k = simplify(P[used, :3], F, TOL, EDGE, kind=k, dense=1.5)
            T, K = np.concatenate([T[~flat], P[used][G]]), np.concatenate([K[~flat], k])
        v, vn, body = {}, {}, []
        for m in dict.fromkeys(K.tolist()):
            body.append(f"usemtl {m}\n" if m else "")
            for t in T[K == m]:
                a = [v.setdefault("v %.3f %.3f %.3f\n" % tuple(q[:3]), len(v) + 1) for q in t]
                if len(set(a)) < 3:
                    continue
                if len(N):
                    b = [vn.setdefault("vn %.3f %.3f %.3f\n" % tuple(q[3:] / max(np.linalg.norm(q[3:]), 1e-9) + 0.0), len(vn) + 1) for q in t]
                    body.append("f " + " ".join(f"{i}//{j}" for i, j in zip(a, b)) + "\n")
                else:
                    body.append("f %d %d %d\n" % tuple(a))
        head = [x for x in lines if x.startswith(("#", "mtllib", "o "))]
        with open(path, "w") as f:
            f.writelines(head[:1] + [MARK] + head[1:] + list(v) + list(vn) + body)
        print(f"{name}: {n0} -> {len(T)} triangles, {os.path.getsize(path) / 1e6:.2f} MB")
    path = os.path.join(MESHES, "ground_colour_simple.mtl")
    text = open(path).read()
    with open(path, "a") as f:
        for k, (r, g, b) in COLOURS.items():
            if f"newmtl {k}\n" not in text:
                f.write(f"newmtl {k}\nKa {r} {g} {b}\nKd {r} {g} {b}\nKs 0 0 0\nNs 10\nd 1\nillum 1\n\n")


if __name__ == "__main__":
    main()
