"""Common parts of convert_lexus3_mesh.py and convert_leaf_mesh.py: light, plain coloured car meshes."""

import os

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def panels(V, F):
    _, first, inv = np.unique(np.round(V * 1e4).astype(int), axis=0, return_index=True, return_inverse=True)
    V, F = V[first], inv.ravel()[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    e = np.r_[F[:, :2], F[:, 1:]]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(V),) * 2), directed=False)
    return V, F, lab[F[:, 0]]


def seen(V, F, n_dir=160):
    """Rays that leave each triangle on its front and on its back side (not steeply downwards)."""
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    k = np.arange(n_dir) + 0.5
    z = 1 - 1.25 * k / n_dir
    a = np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z], 1)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    out = np.zeros((2, len(F)), int)
    pts = [T.mean(1)] + [0.8 * T[:, i] + 0.1 * T.sum(1) - 0.1 * T[:, i] for i in range(3)]
    for d in D:
        s = np.where(n @ d > 0, 0, 1)
        ok = np.abs(n @ d) > 0.05
        free = np.zeros(len(F), bool)
        for c in pts:
            o = c + d * 5e-4
            r = np.c_[o, np.broadcast_to(d, o.shape)].astype(np.float32)
            free |= np.isinf(sc.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy())
        for side in (0, 1):
            out[side] += free & ok & (s == side)
    return out


def simplify(V, F, err):
    """Quadric decimation with the largest reduction whose surface stays within err of the original."""
    used, Fl = np.unique(F, return_inverse=True)
    V, F = V[used], Fl.reshape(-1, 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    T = V[F]
    P = np.r_[V, T.mean(1)]

    def dist(a_v, a_f, q):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(a_v.astype(np.float32)), o3d.core.Tensor(a_f.astype(np.uint32)))
        return sc.compute_distance(o3d.core.Tensor(q.astype(np.float32))).numpy()

    lo, hi, best = 2, len(F), (V, F)
    while hi - lo > max(2, 0.03 * hi):
        n = (lo + hi) // 2
        s = m.simplify_quadric_decimation(n, boundary_weight=3.0)
        s.remove_unreferenced_vertices()
        sv, sf = np.asarray(s.vertices), np.asarray(s.triangles)
        good = len(sf) > 0 and dist(sv, sf, P).max() < err and \
            dist(V, F, np.r_[sv, sv[sf].mean(1)]).max() < err
        if good:
            hi, best = n, (sv, sf)
        else:
            lo = n
    return best


class Mesh:
    """Triangle soups per material; normals are smoothed over edges flatter than the crease angle."""

    def __init__(self, materials, mtl):
        self.parts, self.materials, self.mtl = [], materials, mtl

    def add(self, mat, tris, crease=35.0):
        self.parts.append((mat, np.asarray(tris, float), crease))

    def box(self, mat, c, size, R=np.eye(3)):
        s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2 * size
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        P = s @ np.asarray(R).T + c
        self.add(mat, [P[list(t)] for a, b, c_, d in q for t in ((a, b, c_), (a, c_, d))], 1)

    def lathe(self, mat, profile, n, axis=2, at=(0, 0, 0)):
        """profile: (radius, height) from bottom to top, outside surface."""
        a = 2 * np.pi * np.arange(n + 1) / n
        tris = []
        for (r0, h0), (r1, h1) in zip(profile, profile[1:]):
            for i in range(n):
                p = [np.array([r * np.cos(t), r * np.sin(t), h]) for r, h, t in
                     ((r0, h0, a[i]), (r0, h0, a[i + 1]), (r1, h1, a[i + 1]), (r1, h1, a[i]))]
                tris += [(p[0], p[1], p[2])] * (r0 > 0) + [(p[0], p[2], p[3])] * (r1 > 0)
        T = np.array(tris)
        if axis == 1:
            T = T[..., [1, 2, 0]]
        self.add(mat, T + np.asarray(at))

    def bar(self, mat, a, b, w):
        a, b = np.asarray(a, float), np.asarray(b, float)
        z = (b - a) / np.linalg.norm(b - a)
        x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        self.box(mat, (a + b) / 2, (w, w, np.linalg.norm(b - a)), np.stack([x, np.cross(z, x), z], 1))

    def write(self, path, title):
        out, nv, total = [], 1, 0
        for mat in self.materials:
            lines = []
            for _, T, crease in [p for p in self.parts if p[0] == mat]:
                key = np.round(T.reshape(-1, 3) * 1e4).astype(int)
                P, inv = np.unique(key, axis=0, return_inverse=True)
                F = inv.reshape(-1, 3)
                P = P / 1e4
                n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
                ok = np.linalg.norm(n, axis=1) > 1e-10
                F, n = F[ok], n[ok]
                u = n / np.linalg.norm(n, axis=1, keepdims=True)
                at = [[] for _ in P]
                for f, t in enumerate(F):
                    for v in t:
                        at[v].append(f)
                # smoothing groups around every vertex: faces joined over flat edges share a normal
                cos, vs, ns, fs = np.cos(np.radians(crease)), [], [], F.copy()
                for v, faces in enumerate(at):
                    todo = np.array(faces)
                    while len(todo):
                        grp = np.zeros(len(todo), bool)
                        grp[0] = True
                        while True:
                            new = grp | ((u[todo] @ u[todo[grp]].T) >= cos - 1e-9).any(1)
                            if (new == grp).all():
                                break
                            grp = new
                        m = n[todo[grp]].sum(0)
                        ln = np.linalg.norm(m)
                        for f in todo[grp]:
                            fs[f][F[f] == v] = nv + len(vs)
                        vs.append(P[v])
                        ns.append(m / ln if ln > 0 else u[todo[0]])
                        todo = todo[~grp]
                lines += ["v %.4f %.4f %.4f" % tuple(p) for p in vs] + ["vn %.2f %.2f %.2f" % tuple(p) for p in ns]
                lines += [f"usemtl {mat}"] + ["f {0}//{0} {1}//{1} {2}//{2}".format(*c) for c in fs]
                nv += len(vs)
                total += len(fs)
            out += lines
        with open(path, "w") as f:
            f.write(f"# {title}\nmtllib {self.mtl}\n" + "\n".join(out) + "\n")
        print(f"wrote {path}: {nv - 1} vertices, {total} triangles, {os.path.getsize(path) / 1e6:.2f} MB")

    def write_mtl(self, folder, title):
        with open(os.path.join(folder, self.mtl), "w") as f:
            f.write(f"# {title}\n")
            for name, (c, ks) in self.materials.items():
                f.write("newmtl {0}\nKa {1:.3f} {2:.3f} {3:.3f}\nKd {1:.3f} {2:.3f} {3:.3f}\n"
                        "Ks {4:.2f} {4:.2f} {4:.2f}\nNs 10\nd 1\nillum 2\n\n".format(name, *c, ks))


def split(T, poly):
    """Cut triangles by a convex polygon (counter-clockwise in x, z): (inside, outside)."""
    outside, rest = [], list(T)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        nx, nz = -(b[1] - a[1]), b[0] - a[0]
        keep = []
        for t in rest:
            d = (t[:, 0] - a[0]) * nx + (t[:, 2] - a[1]) * nz
            for sign, dst in ((1, keep), (-1, outside)):
                p = []
                for i in range(3):
                    j = (i + 1) % 3
                    if sign * d[i] >= 0:
                        p.append(t[i])
                    if d[i] * d[j] < 0:
                        p.append(t[i] + (t[j] - t[i]) * d[i] / (d[i] - d[j]))
                dst += [np.array([p[0], p[i], p[i + 1]]) for i in range(1, len(p) - 1)]
        rest = keep
    return rest, outside


def paint(m, T, polys, mat="body", colour="teal", y_min=0.55):
    """Add panel triangles; what lies inside the polygons (x, z) on the car's sides gets the second colour."""
    side = np.abs(T[..., 1]).min(1) > y_min
    rest = list(T[side])
    for poly in polys:
        inside, rest = split(rest, poly)
        if len(inside):
            m.add(colour, inside)
    T = np.concatenate([T[~side], np.array(rest).reshape(-1, 3, 3)])
    if len(T):
        m.add(mat, T)


def ccw(polys):
    area = [np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) for q in polys]
    return [q if a > 0 else q[::-1] for q, a in zip(polys, area)]


def chevron(x, z, dx, h, w):
    """Two polygons of a "<" with its tip at (x, z), arms going back by dx and up / down by h, stroke w."""
    return [np.array([(x, z), (x - dx, z + s * h), (x - dx - w, z + s * h), (x - w, z)]) for s in (1, -1)]


def core(m, boxes, mat="grille"):
    """Dark inside of the car (its hidden parts are gone), so that the panel gaps show no daylight."""
    for x0, x1, low, high, dx in boxes:
        P = np.array([[x, y, z] for (z, w), d in ((low, 0), (high, dx)) for x, y in
                      ((x0 + d, -w), (x1 - d, -w), (x1 - d, w), (x0 + d, w))])
        q = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)]
        m.add(mat, [P[list(t)] for a, b, c, d in q for t in ((a, b, c), (a, c, d))], 1)
