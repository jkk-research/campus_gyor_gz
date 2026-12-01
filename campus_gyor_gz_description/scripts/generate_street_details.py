#!/usr/bin/env python3
"""Planted mounds in front of the library, bus shelters, stair and wall at Uveges.

Mounds: four elongated heaps of the library forecourt, measured in the PCD
(position, axes, height above the plane of the forecourt), as low-poly domes.
Bus shelters: the two shelters of the stop "Szechenyi Istvan Egyetem",
position, length and roof heights from the PCD (springing 2.1 m, crown 2.7 m
above the pavement); row of barrel arches, posts, glass back wall, poster
panels and seats after a photo.
Stair and retaining wall east of Uveges: lines, width and wall top from the
PCD, railings after a photo. The 1 m ground grid smooths the slope and the wall
edge, so the stair is a little longer than the real one (its steps stay above
the ground mesh), and a grass strip joins the wall top to the ground behind it.

Writes models/campus_gyor_street_details/ (one OBJ + MTL, collision OBJ).
"""

import argparse
import os

import numpy as np
from scipy import ndimage

# x, y, half length, half width, height, yaw [deg]
MOUNDS = [(18.9, -53.8, 3.6, 1.7, 0.75, -47.0), (18.5, -64.8, 4.7, 2.0, 0.85, -57.0),
          (24.7, -58.7, 4.9, 2.1, 0.85, 84.0), (25.3, -48.7, 4.4, 2.1, 0.75, 0.0)]
# centre x, y, yaw of the long axis [deg], arches, side of the back wall (+1: left of the axis)
SHELTERS = [(2.5, -110.05, 63.4, 6, 1), (22.8, -110.1, 66.5, 5, -1)]
# stair: origin (middle), direction down the stair [deg], s at the top / bottom, inner width, offset across, steps
STAIR = dict(o=(-133.5, -10.1), yaw=6.5, top=-2.6, bottom=3.0, width=2.55, off=0.1, steps=12)
# retaining wall: centre line, top z, thickness, width of the grass strip behind it
WALL = dict(line=[(-132.4, -15.85), (-120.75, -14.85), (-119.3, -28.5), (-118.4, -38.0), (-117.8, -45.0)],
            top=-0.92, thick=0.28, strip=3.2)
BAY, WIDTH, SPRING, CROWN = 1.53, 2.0, 2.1, 2.7
COLOURS = {"grass": (0.40, 0.58, 0.28), "lawn": (0.561, 0.667, 0.458), "concrete": (0.58, 0.57, 0.54), "roof": (0.42, 0.41, 0.39), "frame": (0.27, 0.32, 0.37),
           "glass": (0.62, 0.70, 0.72), "seat": (0.85, 0.85, 0.85), "poster_a": (0.75, 0.33, 0.20),
           "poster_b": (0.16, 0.35, 0.60), "poster_c": (0.85, 0.83, 0.76)}


def box(c, s):
    h = np.array(s) / 2
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h + c
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [v[[a, b, c_]] for a, b, c_, _ in q] + [v[[a, c_, d]] for a, _, c_, d in q]


def dome(a, b, h, n=14, rings=4):
    r = np.linspace(1.0, 0.0, rings + 1)
    th = np.arange(n + 1) / n * 2 * np.pi
    P = np.array([[[a * q * np.cos(t), b * q * np.sin(t), h * np.cos(q * np.pi / 2) - 0.15 * (q == 1)] for t in th] for q in r])
    out = []
    for i in range(rings):
        for k in range(n):
            out.append([P[i, k], P[i, k + 1], P[i + 1, k + 1]])
            if i < rings - 1:
                out.append([P[i, k], P[i + 1, k + 1], P[i + 1, k]])
    return out


def shelter(n, side):
    """Long axis x, pavement z = 0, back wall at y = side * WIDTH / 2."""
    out = {k: [] for k in COLOURS}
    L, yb = n * BAY, side * WIDTH / 2
    xs = np.linspace(-L / 2, L / 2, n + 1)
    for x0 in xs[:-1]:
        t = np.linspace(np.pi, 0, 7)
        arc = np.c_[x0 + BAY / 2 * (1 + np.cos(t)), SPRING + (CROWN - SPRING) * np.sin(t)]
        for p, q in zip(arc[:-1], arc[1:]):
            c = [[p[0], -WIDTH / 2 - 0.1, p[1]], [q[0], -WIDTH / 2 - 0.1, q[1]],
                 [q[0], WIDTH / 2 + 0.1, q[1]], [p[0], WIDTH / 2 + 0.1, p[1]]]
            for f in ([0, 1, 2], [0, 2, 3]):
                out["roof"] += [[c[k] for k in f], [c[k] for k in f[::-1]]]
    for y in (-WIDTH / 2, WIDTH / 2):
        out["frame"] += box((0, y, SPRING), (L, 0.08, 0.1))
    for x in xs:
        out["frame"] += box((x, yb, SPRING / 2), (0.08, 0.08, SPRING))
    for x in (xs[0], xs[-1]):
        out["frame"] += box((x, -yb, SPRING / 2), (0.08, 0.08, SPRING)) + box((x, 0, SPRING), (0.08, WIDTH, 0.1))
    for k, x0 in enumerate(xs[:-1]):
        x = x0 + BAY / 2
        if k % 2 == 0:  # poster panel
            out["frame"] += box((x, yb, 1.1), (1.3, 0.14, 1.9))
            out["poster_" + "abc"[k // 2 % 3]] += box((x, yb, 1.1), (1.15, 0.16, 1.7))
        else:
            out["glass"] += box((x, yb, 1.1), (BAY - 0.1, 0.03, 1.8))
            out["seat"] += box((x, yb - side * 0.3, 0.45), (1.3, 0.38, 0.06))
            out["frame"] += box((x, yb - side * 0.3, 0.21), (0.08, 0.08, 0.42))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground-grid", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_street_details"))
    args = p.parse_args()
    g = np.load(args.ground_grid)
    gz = g["z"]
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]

    def ground(xy):
        xy = np.atleast_2d(xy)
        return ndimage.map_coordinates(zf, [(xy[:, 1] - float(g["y0"])) / float(g["res"]) - 0.5,
                                            (xy[:, 0] - float(g["x0"])) / float(g["res"]) - 0.5], order=1)

    def place(tris, x, y, z, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.asarray(tris, float).reshape(-1, 3, 3) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [x, y, z]

    parts, col = {k: [] for k in COLOURS}, []
    for x, y, a, b, h, yaw in MOUNDS:
        yaw = np.radians(yaw)
        th = np.linspace(0, 2 * np.pi, 24)
        ring = np.c_[1.4 * a * np.cos(th), 1.6 * b * np.sin(th)] @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]).T
        z = float(np.percentile(ground(ring + [x, y]), 25))
        t = place(dome(a, b, h), x, y, z, yaw)
        parts["grass"].append(t)
        col.append(t)
        print(f"  mound   {x:7.2f} {y:8.2f} base {z:.2f} top +{h} (ground mesh there {float(ground((x, y))[0]) - z:+.2f})")
    # stair
    q, c, s = STAIR, np.cos(np.radians(STAIR["yaw"])), np.sin(np.radians(STAIR["yaw"]))

    def world(u, w):
        return np.array([q["o"][0] + c * u - s * w, q["o"][1] + s * u + c * w])

    run = (q["bottom"] - q["top"]) / q["steps"]
    z0, z1 = float(ground(world(q["bottom"], q["off"]))[0]), float(ground(world(q["top"] - 0.3, q["off"]))[0])
    us = q["bottom"] - run * (np.arange(q["steps"]) + 0.5)
    zt = z0 + (z1 - z0) * (np.arange(q["steps"]) + 1) / q["steps"]
    lift = max(0.0, max(float(ground(world(u + e, q["off"] + w))[0]) + 0.03 - z for u, z in zip(us, zt)
                        for e in (-run / 2, 0, run / 2) for w in (-1.2, 0, 1.2)))
    zt, zb = zt + lift, z0 - 0.6
    t = []
    for u, z in zip(us, zt):
        t += box((u, q["off"], (z + zb) / 2), (run, q["width"], z - zb))
    t = place(t, *q["o"], 0.0, np.radians(q["yaw"]))
    parts["concrete"].append(t)
    col.append(t)
    cheek, rail = [], []
    slope = (zt[-1] - zt[0]) / (us[-1] - us[0])
    for side in (-1, 1):
        w = q["off"] + side * (q["width"] / 2 + 0.12)
        a, b = q["bottom"] + 0.1, q["top"] - 0.1
        za, zbt = zt[0] + slope * (a - us[0]) + 0.22, zt[-1] + slope * (b - us[-1]) + 0.22
        v = np.array([[u, w + d, z] for u, zz in ((a, za), (b, zbt)) for d in (-0.12, 0.12) for z in (zb, zz)])
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3)):
            cheek += [v[[f[0], f[2], f[1]]], v[[f[0], f[3], f[2]]], v[[f[0], f[1], f[2]]], v[[f[0], f[2], f[3]]]]
        for u in np.linspace(a - 0.2, b + 0.2, 4):
            zz = za + (zbt - za) * (u - a) / (b - a)
            rail += box((u, w, zz + 0.4), (0.05, 0.05, 0.85))
        for h in (0.45, 0.82):
            r = np.array([[u, w + d, zz + h + e] for u, zz in ((a - 0.2, za), (b + 0.2, zbt)) for d, e in ((-0.025, -0.025), (0.025, -0.025), (0.025, 0.025), (-0.025, 0.025))])
            for k in range(4):
                i, j = k, (k + 1) % 4
                for f in ((i, j, 4 + j), (i, 4 + j, 4 + i)):
                    rail += [r[list(f)], r[list(f[::-1])]]
    for k, tt in (("concrete", cheek), ("frame", rail)):
        parts[k].append(place(tt, *q["o"], 0.0, np.radians(q["yaw"])))
    col.append(parts["concrete"][-1])
    print(f"  stair   {q['steps']} steps {run:.2f} m, {(zt[-1] - zt[0]) / (q['steps'] - 1):.3f} m high, lift {lift:.2f}, z {z0:.2f} ... {zt[-1]:.2f}")

    # retaining wall with the grass strip behind it (right of the line)
    L = np.array(WALL["line"])
    seg = np.diff(L, axis=0)
    nrm = np.c_[seg[:, 1], -seg[:, 0]] / np.linalg.norm(seg, axis=1)[:, None]
    vn = np.vstack([nrm[:1], (nrm[:-1] + nrm[1:]), nrm[-1:]])
    vn[1:-1] /= (1 + np.einsum("ij,ij->i", nrm[:-1], nrm[1:]))[:, None]  # mitre
    for p0, p1, n0, n1 in zip(L[:-1], L[1:], vn[:-1], vn[1:]):
        h = WALL["thick"] / 2
        base = min(float(ground(p0 - n0)[0]), float(ground(p1 - n1)[0])) - 0.4
        v = np.array([[*(p + e * h * n), z] for p, n in ((p0, n0), (p1, n1)) for e in (-1, 1) for z in (base, WALL["top"])])
        t = []
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3)):
            t += [v[[f[0], f[2], f[1]]], v[[f[0], f[3], f[2]]], v[[f[0], f[1], f[2]]], v[[f[0], f[2], f[3]]]]
        parts["concrete"].append(np.array(t))
        col.append(np.array(t))
        m = max(2, int(np.linalg.norm(p1 - p0)) + 1)
        f = np.linspace(0, 1, m)[:, None]
        inner = p0 + (p1 - p0) * f + (n0 + (n1 - n0) * f) * h
        nn_ = n0 + (n1 - n0) * f
        rows_ = [np.c_[inner, np.full(m, WALL["top"] - 0.05)]]
        for d in (WALL["strip"] / 2, WALL["strip"]):
            xy = inner + nn_ * d
            zg = ground(xy)
            rows_.append(np.c_[xy, np.maximum(zg + 0.02, WALL["top"] - 0.05) if d < WALL["strip"] else zg - 0.02])
        for r0, r1 in zip(rows_[:-1], rows_[1:]):
            t = []
            for k in range(m - 1):
                t += [[r0[k], r1[k + 1], r0[k + 1]], [r0[k], r1[k], r1[k + 1]]]
            t = np.array(t)
            up = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] < 0
            t[up] = t[up][:, [0, 2, 1]]
            parts["lawn"].append(t)
            col.append(t)
        print(f"  wall    {p0} -> {p1}: {WALL['top'] - float(ground((p0 + p1) / 2 - (n0 + n1) / 2)[0]):.2f} m above the ground in front")
    for x, y, yaw, n, side in SHELTERS:
        z = float(ground((x, y))[0])
        s = shelter(n, side)
        for k, t in s.items():
            if t:
                parts[k].append(place(t, x, y, z, np.radians(yaw)))
        L = n * BAY
        for c in (box((0, side * WIDTH / 2, SPRING / 2), (L, 0.16, SPRING)), box((0, 0, (SPRING + CROWN) / 2), (L, WIDTH + 0.2, CROWN - SPRING)),
                  box((-L / 2, -side * WIDTH / 2, SPRING / 2), (0.08, 0.08, SPRING)), box((L / 2, -side * WIDTH / 2, SPRING / 2), (0.08, 0.08, SPRING))):
            col.append(place(c, x, y, z, np.radians(yaw)))
        print(f"  shelter {x:7.2f} {y:8.2f} pavement {z:.2f}, {L:.1f} m")

    def write(path, groups, mtl=None):
        nv = nn = 0
        with open(path, "w") as f:
            f.write("# generated by generate_street_details.py (map frame, metres)\n" + (f"mtllib {mtl}\n" if mtl else "") + "o street\n")
            for k, T in groups:
                n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
                ok = np.linalg.norm(n, axis=1) > 1e-9
                T, n = T[ok], n[ok] / np.linalg.norm(n[ok], axis=1, keepdims=True)
                f.write("".join(f"v {a:.3f} {b:.3f} {c:.3f}\n" for a, b, c in T.reshape(-1, 3)))
                f.write("".join(f"vn {a:.3f} {b:.3f} {c:.3f}\n" for a, b, c in n))
                f.write(f"usemtl {k}\n" if mtl else "")
                f.write("".join(f"f {nv + 3 * j + 1}//{nn + j + 1} {nv + 3 * j + 2}//{nn + j + 1} {nv + 3 * j + 3}//{nn + j + 1}\n"
                                for j in range(len(T))))
                nv, nn = nv + 3 * len(T), nn + len(T)
        return nn

    mesh = os.path.join(args.out_dir, "meshes")
    os.makedirs(mesh, exist_ok=True)
    nt = write(os.path.join(mesh, "street.obj"), [(k, np.concatenate(v)) for k, v in parts.items() if v], "street.mtl")
    nc = write(os.path.join(mesh, "collision.obj"), [("c", np.concatenate(col))])
    with open(os.path.join(mesh, "street.mtl"), "w") as f:
        for k, (r, g_, b) in COLOURS.items():
            f.write(f"newmtl {k}\nKa {r} {g_} {b}\nKd {r} {g_} {b}\nKs 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n")
    uri = "<geometry><mesh><uri>model://campus_gyor_street_details/meshes/%s.obj</uri></mesh></geometry>"
    with open(os.path.join(args.out_dir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_street_details.py - do not edit by hand. -->
<sdf version="1.9">
  <model name="campus_gyor_street_details">
    <static>true</static>
    <link name="link">
      <visual name="visual">{uri % "street"}</visual>
      <collision name="collision">{uri % "collision"}</collision>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(args.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_street_details</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Mounds in front of the library, bus shelters, stair and wall at Uveges.</description>
</model>
""")
    print(f"wrote {args.out_dir}: {nt} triangles, collision {nc}")


if __name__ == "__main__":
    main()
