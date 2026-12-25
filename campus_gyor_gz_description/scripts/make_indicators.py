#!/usr/bin/env python3
"""Turn signal lenses of the Lexus and the Leaf, cut out of the finished body meshes.

A lens is a copy of the triangles of a lamp (or mirror) within some planes, 5 mm in front of
it. Front, mirror and rear lens of one side are one mesh, so that one message switches them.
The model.sdf shows it fully transparent; the TriggeredPublishers there make it light up.

  python3 make_indicators.py        # after convert_lexus3_mesh.py / convert_leaf_mesh.py

Writes models/{lexus,leaf}/meshes/indicator_{left,right}.obj.
"""

import os

import numpy as np

from car_mesh import Mesh

OUT = 0.005
# material of the panel, planes (a, b, c, d): a x + b |y| + c z >= d, smallest x of the normal (mirrors: front only)
LENSES = {
    "lexus": ("lexus3", [("head", [(1, 0, 0, 3.12), (-1, 0, 0, -3.50), (-0.36, 0, -1, -1.749)], -1),
                         ("head", [(1, 0, 0, 3.50), (-0.17, 0, -1, -1.084)], -1),
                         ("tail", [(-1, 0, 0, 0), (0, 0, -1, -0.665), (0, 1, 0, 0.44)], -1),
                         ("body", [(1, 0, 0, 1.85), (-1, 0, 0, -2.06), (0, 1, 0, 0.975), (0, 0, 1, 0.835), (0, 0, -1, -0.865)], 0.1)]),
    "leaf": ("leaf", [("head", [(1, 0, 0, 2.80), (0, 0, 1, 0.30), (-0.305, 0, -1, -1.494)], -1),
                      ("tail", [(-1, 0, 0, 0), (0, 0, 1, 0.56), (0, 0, -1, -0.72)], -1),
                      ("body", [(1, 0, 0, 1.94), (-1, 0, 0, -2.07), (0, 1, 0, 0.89), (0, 0, 1, 0.715), (0, 0, -1, -0.745)], 0.1)])}


def load(path):
    """Material -> triangles (n, 3, 6): corners with their normals."""
    V, N, D, mat = [], [], {}, None
    with open(path) as f:
        for line in f:
            w = line.split()
            if w and w[0] in ("v", "vn"):
                (V if w[0] == "v" else N).append([float(c) for c in w[1:]])
            elif w and w[0] == "usemtl":
                mat = w[1]
            elif w and w[0] == "f":
                D.setdefault(mat, []).append([int(c.split("/")[0]) - 1 for c in w[1:]])
    P = np.c_[V, N]
    return {k: P[np.array(f)] for k, f in D.items()}


def clip(T, plane, side):
    """The part of the triangles in front of the plane."""
    n, out = np.array([plane[0], plane[1] * side, plane[2]]), []
    for t in T:
        d = t[:, :3] @ n - plane[3]
        p = []
        for i in range(3):
            j = (i + 1) % 3
            if d[i] >= 0:
                p.append(t[i])
            if d[i] * d[j] < 0:
                p.append(t[i] + (t[j] - t[i]) * d[i] / (d[i] - d[j]))
        out += [np.array([p[0], p[i], p[i + 1]]) for i in range(1, len(p) - 1)]
    return out


def main():
    models = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    for car, (body, lenses) in LENSES.items():
        folder = os.path.join(models, car, "meshes")
        panels = load(os.path.join(folder, body + ".obj"))
        for name, side in (("left", 1), ("right", -1)):
            m = Mesh({"tail": None}, body + ".mtl")        # the colour comes from the model.sdf
            for mat, planes, nx in lenses:
                T = panels[mat]
                T = T[(T[..., 1].mean(1) * side > 0) & (T[..., 3].mean(1) > nx)]
                for plane in planes:
                    T = clip(T, plane, side)
                T = np.array(T).reshape(-1, 3, 6)
                area = np.linalg.norm(np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]), axis=1).sum() / 2
                print(f"{car} {name} {mat}: {len(T)} triangles, {area * 1e4:.0f} cm2")
                m.add("tail", T[..., :3] + OUT * T[..., 3:])
            m.write(os.path.join(folder, f"indicator_{name}.obj"), f"{name} turn signal lenses by make_indicators.py")


if __name__ == "__main__":
    main()
