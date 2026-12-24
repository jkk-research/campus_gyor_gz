#!/usr/bin/env python3
"""Fewer triangles for the road paint (campus_gyor_road), same outline and height.

generate_road.py cuts everything into pieces of at most 2.5 m, also where the ground is
flat. Here a vertex is merged into a neighbour as long as every removed vertex stays
within TOL of the new surface and the outline within EDGE. Then the asphalt is lifted
where a hump of the ground shows through, and the paint where the asphalt does.
Run it after generate_road.py.
"""
import argparse
import heapq
import os

import numpy as np

MESHES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "campus_gyor_road", "meshes")
TOL = 0.007         # [m] height
LIFT = {"asphalt": 0.008, "parking": 0.008, "white": 0.008}   # so that the ground does not show through
EDGE = 0.010        # [m] outline, sideways
GROUND = os.path.join(os.path.dirname(os.path.dirname(MESHES)), "campus_gyor_ground", "meshes", "ground_colour_simple.obj")
CLEAR = 0.015       # [m] a layer lies at least this much above the one below it
STEP = 0.2          # [m] where that is checked
WALL = 0.25         # [m] larger differences are walls and stairs, not humps


def simplify(V, F, tol=TOL, edge=EDGE, kind=None, dense=0):
    """Half-edge collapses, shortest edge first -> faces that are left (and their kinds).

    kind: one label per face; the border between two labels is kept like an outline.
    dense: also check points every so many metres along the old edges (large triangles)."""
    X, Y, Z = V.T.tolist()
    F = [tuple(f) for f in F.tolist()]
    alive = [True] * len(F)
    star = [set() for _ in X]
    for i, f in enumerate(F):
        for v in f:
            star[v].add(i)
    load = [[] for _ in F]              # removed vertices that must stay near this face

    if dense:
        seen = set()
        for i, f in enumerate(F):
            for a, b in zip(f, f[1:] + f[:1]):
                if (min(a, b), max(a, b)) not in seen:
                    seen.add((min(a, b), max(a, b)))
                    m = int(np.hypot(X[a] - X[b], Y[a] - Y[b]) / dense) + 2
                    for t in np.arange(1, m) / m:
                        load[i].append(len(X))
                        for q in (X, Y, Z):
                            q.append(q[a] + t * (q[b] - q[a]))

    def area(a, b, c):
        return (X[b] - X[a]) * (Y[c] - Y[a]) - (Y[b] - Y[a]) * (X[c] - X[a])

    def ring(v):
        """Neighbours of v -> (number of faces of the edge)."""
        n = {}
        for i in star[v]:
            for w in F[i]:
                if w != v:
                    n[w] = n.get(w, 0) + 1
        return n

    def border(v, n):
        """Neighbours of v along the outline or along the border between two kinds."""
        if kind is None or len({kind[i] for i in star[v]}) == 1:
            return [w for w, k in n.items() if k == 1]
        return [w for w, k in n.items() if k == 1 or len({kind[i] for i in star[v] if w in F[i]}) > 1]

    def attempt(v, u, n):
        rim = border(v, n)
        if rim:                         # outline: only along it, and only where it is straight
            if len(rim) != 2 or u not in rim:
                return None
            w = rim[0] if rim[1] == u else rim[1]
            L = np.hypot(X[u] - X[w], Y[u] - Y[w])
            if L < 1e-6 or abs(area(w, u, v)) / L > edge:
                return None
            t = ((X[v] - X[w]) * (X[u] - X[w]) + (Y[v] - Y[w]) * (Y[u] - Y[w])) / L ** 2
            if not 0 < t < 1 or abs(Z[w] + t * (Z[u] - Z[w]) - Z[v]) > tol:
                return None
        if any(k > 2 for k in n.values()):
            return None
        gone = [i for i in star[v] if u in F[i]]
        if len(gone) != n[u] or (n[u] == 1 and u not in rim):
            return None
        if len(set(n) & set(ring(u))) != len(gone):     # the surface would fold onto itself
            return None
        new = []
        for i in star[v]:
            if i in gone:
                continue
            f = tuple(u if w == v else w for w in F[i])
            a = area(*f)
            longest = max((X[f[k]] - X[f[k - 1]]) ** 2 + (Y[f[k]] - Y[f[k - 1]]) ** 2 for k in range(3))
            if a < 1e-5 or a < 0.01 * longest:
                return None
            new.append((i, f, a))
        if not new:
            return None
        pts = [v] + [p for i in star[v] for p in load[i]]
        place = {}
        for p in pts:
            best = None
            for i, (a, b, c), s in new:
                l0, l1, l2 = area(p, b, c) / s, area(a, p, c) / s, area(a, b, p) / s
                m = min(l0, l1, l2)
                if best is None or m > best[0]:
                    best = m, i, l0 * Z[a] + l1 * Z[b] + l2 * Z[c]
            if abs(best[2] - Z[p]) > tol:
                return None
            place.setdefault(best[1], []).append(p)
        return gone, new, place

    def cost(v, u):
        return (X[v] - X[u]) ** 2 + (Y[v] - Y[u]) ** 2

    stamp = [0] * len(X)
    heap = [(min(cost(v, u) for u in n), v, 0) for v in range(len(star)) if (n := ring(v))]
    heapq.heapify(heap)
    while heap:
        _, v, s = heapq.heappop(heap)
        if s != stamp[v] or not star[v]:
            continue
        n = ring(v)
        for u in sorted(n, key=lambda w: cost(v, w)):
            r = attempt(v, u, n)
            if r:
                gone, new, place = r
                for i in star[v]:
                    load[i] = place.get(i, [])
                for i in gone:
                    alive[i] = False
                    for w in F[i]:
                        if w != v:
                            star[w].discard(i)
                for i, f, _ in new:
                    F[i] = f
                    star[u].add(i)
                star[v] = set()
                for w in n:
                    if star[w]:
                        stamp[w] += 1
                        heapq.heappush(heap, (min(cost(w, q) for q in ring(w)), w, stamp[w]))
                break
    out = np.array([f for f, ok in zip(F, alive) if ok])
    return out if kind is None else (out, np.array([k for k, ok in zip(kind, alive) if ok]))


def read(path):
    """Triangles (n,3,3) of an OBJ."""
    lines = open(path).readlines()
    V = np.array([x.split()[1:4] for x in lines if x.startswith("v ")], float)
    return V[np.array([[int(t.split("/")[0]) - 1 for t in x.split()[1:4]] for x in lines if x.startswith("f ")])]


class Heights:
    """Highest surface per cell."""

    def __init__(self, tris):
        self.o = tris[:, :, :2].min((0, 1)) - 1
        n = np.ceil((tris[:, :, :2].max((0, 1)) + 1 - self.o) / STEP).astype(int)
        self.z = np.full((n[1], n[0]), -np.inf)
        self.add(tris)

    def cells(self, t):
        """Cells inside a triangle: rows, columns, barycentric weights."""
        a, b, c = t[:, :2]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        lo = np.maximum(np.ceil((t[:, :2].min(0) - self.o) / STEP - 0.5), 0).astype(int)
        hi = np.minimum(np.floor((t[:, :2].max(0) - self.o) / STEP - 0.5), (self.z.shape[1] - 1, self.z.shape[0] - 1)).astype(int)
        if abs(d) < 1e-7 or (hi < lo).any():
            return None
        i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        x, y = self.o[0] + (i + 0.5) * STEP - a[0], self.o[1] + (j + 0.5) * STEP - a[1]
        v = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / d
        w = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / d
        k = (v >= 0) & (w >= 0) & (v + w <= 1)
        return (j[k], i[k], np.c_[1 - v[k] - w[k], v[k], w[k]]) if k.any() else None

    def add(self, tris):
        for t in tris:
            q = self.cells(t)
            if q:
                self.z[q[0], q[1]] = np.maximum(self.z[q[0], q[1]], q[2] @ t[:, 2])

    def lift(self, V, F, rounds=6):
        """Raises the vertices of a mesh until it is CLEAR above this surface."""
        V, todo = V.copy(), [(f, q) for f in F if (q := self.cells(V[f]))]
        for _ in range(rounds):
            up, left = np.zeros(len(V)), []
            for f, q in todo:
                gap = self.z[q[0], q[1]] + CLEAR - q[2] @ V[f, 2]
                gap[gap > WALL] = 0
                k = gap.argmax()
                if gap[k] > 1e-4:
                    left.append((f, q))
                    up[f] = np.maximum(up[f], gap[k] * q[2][k] / (q[2][k] ** 2).sum())
            if not left:
                break
            V[:, 2] += up
        return V


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=MESHES)
    p.add_argument("--out", help="other folder for the result")
    p.add_argument("--ground", default=GROUND, help="visible ground, nothing of it may show through")
    a = p.parse_args()
    below = Heights(read(a.ground))
    for name in ("parking", "asphalt", "white"):
        path = os.path.join(a.dir, name + ".obj")
        lines = open(path).readlines()
        V = np.array([[float(t) for t in x.split()[1:4]] for x in lines if x.startswith("v ")])
        F = np.array([[int(t.split("/")[0]) - 1 for t in x.split()[1:4]] for x in lines if x.startswith("f ")])
        _, first, back = np.unique(np.round(V, 3), axis=0, return_index=True, return_inverse=True)
        V, F = V[first], back.reshape(-1)[F]
        d1, d2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        s = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        F = np.where(s[:, None] < 0, F[:, [0, 2, 1]], F)[np.abs(s) > 1e-7]
        G = simplify(V, F)
        used, G2 = np.unique(G, return_inverse=True)
        W = V[used] + [0, 0, LIFT[name]]
        T = G2.reshape(-1, 3)
        W = below.lift(W, T)
        if name != "white":
            below.add(W[T])
        out = os.path.join(a.out or a.dir, name + ".obj")
        with open(out, "w") as f:
            f.write(f"# {name}, generated by generate_road.py and simplify_road.py (map frame, metres)\no {name}\n")
            f.write("".join("v %.3f %.3f %.3f\n" % tuple(q) for q in W))
            f.write("vn 0 0 1\n" + "".join("f %d//1 %d//1 %d//1\n" % tuple(q + 1) for q in G2.reshape(-1, 3)))
        print(f"{name}: {len(F)} -> {len(G)} triangles, {os.path.getsize(path) / 1e6:.2f} MB" if a.out is None else
              f"{name}: {len(F)} -> {len(G)} triangles, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
