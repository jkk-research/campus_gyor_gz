#!/usr/bin/env python3
"""Lexus visual of the Gazebo model from the Autoware / JKK Lexus mesh (Apache-2.0).

Source: mesh/lexus.dae of sample_vehicle_description (Autoware) or lexus3_vehicle_description
(jkk-research/lexus3_vehicle_launch), the same file: 144 k triangles, Y up, one texture,
placed by the xacro at xyz (wheel_base / 2, 0, 0), rpy (pi/2, 0, pi) relative to
lexus3/base_link (on the ground below the rear axle). Gazebo Fortress (ogre2) cannot load
the DAE (it aborts on the mesh import) and image textures lose their mipmaps under
ogre2 / Mesa here, so the car is rebuilt with plain colours:

  1. the mesh falls apart into its panels (connected components); every panel gets one
     material (PANELS), so no colour border runs through a panel. The logos of the texture
     are left out, the colours follow the real car (titanium body, black cladding);
  2. triangles that cannot be seen from outside are dropped (ray casting), the others are
     turned outwards, and every panel is simplified by itself down to --error;
  3. the 12-sided wheels are replaced by one wheel mesh (wheel.obj) that hangs on the wheel
     links of model.sdf: it rolls and steers;
     The grille (over 1000 triangles) becomes one curved dark panel with a few bars;
  4. the body is stretched onto the JKK drawing JKK_RX450H_AUT (2025-11-06): in the source
     the wheel arches are 8.5 cm too far in front at the back, the wheel base is 6 cm short
     and the roof 10 cm low;
  5. the roof rack is rebuilt with the sensor positions of that drawing (SENSORS). Number
     plates and teal stripes follow a photo of the car.

  python3 convert_lexus3_mesh.py <directory of lexus.dae>        # needs open3d

Writes models/lexus/meshes/{lexus3,wheel}.obj and lexus3.mtl.
"""

import argparse
import hashlib
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d

from car_mesh import Mesh, ccw, chevron, core, paint, panels, seen, simplify

MTL = "lexus3.mtl"
MD5 = "32c1c8a088edabce15be2cd299e8de23"
# JKK_RX450H_AUT: origin = middle of the rear axle, AXLE above the road; x forward, z up
WHEEL_BASE, AXLE, WHEEL_W = 2.789, 0.386, 0.235
SENSORS = {"luminar": (1.6095, 0, 1.4621), "zed": (1.7057, 0, 1.39515),
           "c2_left": (1.652, 0.4325, 1.3549), "c2_right": (1.652, -0.4325, 1.3549),
           "ouster_right": (1.54225, -0.495, 1.4805), "ouster_left": (0.82175, 0.491, 1.4805),
           "ouster_center": (0.7748, 0, 2.023),
           "swift_front": (1.58225, -0.2755, 1.4435), "swift_rear": (-0.0588, 0.1228, 1.4435)}

# colour, specular: matte like the rest of the world, a stronger Ks glares under the ogre2 sun
MATERIALS = {
    "body": ((0.62, 0.60, 0.56), 0.10), "glass": ((0.07, 0.08, 0.09), 0.25),
    "plastic": ((0.09, 0.09, 0.095), 0.04), "grille": ((0.05, 0.05, 0.055), 0.04),
    "chrome": ((0.78, 0.79, 0.80), 0.15), "head": ((0.86, 0.89, 0.92), 0.20),
    "tail": ((0.60, 0.05, 0.06), 0.10), "teal": ((0.13, 0.52, 0.55), 0.06),
    "white": ((0.90, 0.90, 0.90), 0.05), "tyre": ((0.06, 0.06, 0.06), 0.02),
    "rim": ((0.72, 0.73, 0.74), 0.15), "alu": ((0.50, 0.51, 0.52), 0.10)}
# panel number (components in the order of their lowest vertex, see panels()) -> material;
# all others are body, None = left out
PANELS = {
    "glass": [16, 105, 106, 121, 122, 127, 28, 29, 110],
    "plastic": [4, 26, 27, 70, 71, 92, 93, 97, 98, 103, 104, 107, 108, 111, 112, 113, 114, 123, 124,
                138, 139, 146, 147, 148, 149, 155, 160, 161, 162, 163, 0, 17],
    "head": [156, 157],
    "tail": [9, 10, 11, 12, 20, 21, 22],
    "chrome": [193, 198],
    None: [89, 90, 153, 154],      # wheels
}
# everything of the front between the headlights is the grille and its parts, replaced by grille()
GRILLE = [(3.45, -0.62, 0.20), (3.90, 0.62, 0.83)]
# dark boxes inside: x from, to; bottom (z, half width); top (z, half width); how much shorter the top is
CORE = [(-0.78, 3.50, (0.0, 0.60), (0.48, 0.58), 0.0), (0.43, 2.33, (-0.06, 0.84), (0.72, 0.80), 0.0),
        (-0.35, 1.75, (0.70, 0.74), (1.20, 0.56), 0.45)]
BUMPER = [150, 156, 157, 158, 159]     # with wing, bonnet and headlights
LAMP, REAR = 20, 1         # left rear lamp on the wing; the right one is part of the panel REAR
# height, half width, x in the middle and at the edge (source coordinates)
GRILLE_ROWS = [(0.225, 0.60, 3.862, 3.760), (0.37, 0.58, 3.835, 3.735), (0.50, 0.52, 3.842, 3.745),
               (0.62, 0.40, 3.852, 3.790), (0.68, 0.37, 3.850, 3.790), (0.74, 0.40, 3.820, 3.760),
               (0.81, 0.45, 3.775, 3.690)]


def fit(V):
    """Source mesh -> drawing: wheel arches on the axles, length, width, height of roof and sill."""
    x = 1.022 * V[..., 0] - 0.0869
    x = np.where(x < 0, 0.955 * x, x)
    return np.stack([x, 1.02 * (V[..., 1] + 0.010), 1.033 * (V[..., 2] - 0.355) + 0.058], -1)


def load(path):
    if hashlib.md5(open(path, "rb").read()).hexdigest() != MD5:
        raise SystemExit(f"{path} is not the known lexus.dae: the panel numbers would not fit")
    root = ET.parse(path).getroot()
    ns = {"c": re.match(r"\{(.*)\}", root.tag).group(1)}
    pos = next(np.array(a.text.split(), float) for a in root.iter(f"{{{ns['c']}}}float_array")
               if "position" in a.get("id")).reshape(-1, 3)
    tri = root.find(".//c:triangles", ns)
    offs = {i.get("semantic"): int(i.get("offset")) for i in tri.findall("c:input", ns)}
    idx = np.array(tri.find("c:p", ns).text.split(), int).reshape(-1, 3, max(offs.values()) + 1)
    # xacro placement Rz(pi) Rx(pi/2): (x, y, z) -> (-x, z, y)
    V = np.stack([-pos[:, 0], pos[:, 2], pos[:, 1]], 1) + [1.395, 0, 0]
    return V, idx[..., offs["VERTEX"]]


def stripes():
    """Teal chevrons of the front wings and the bands over the rear corner, x, z."""
    out = chevron(3.20, 0.47, 0.09, 0.09, 0.06) + chevron(3.09, 0.47, 0.09, 0.09, 0.06)
    for x in (-0.24, 0.06):
        out.append(np.array([(x, 0.70), (x - 0.42, 1.30), (x - 0.26, 1.30), (x + 0.16, 0.70)]))
        out.append(np.array([(x, 0.70), (x + 0.16, 0.70), (x + 0.10, 0.43), (x - 0.06, 0.43)]))
    return ccw(out)


def grille(m):
    y = np.linspace(-1, 1, 7)
    rows = [fit(np.stack([xc + (xe - xc) * y ** 2, w * y, np.full(7, z)], 1)) for z, w, xc, xe in GRILLE_ROWS]

    def strip(mat, lo, hi):
        m.add(mat, [t for i in range(6) for t in ((lo[i], lo[i + 1], hi[i + 1]), (lo[i], hi[i + 1], hi[i]))])
    for lo, hi in zip(rows, rows[1:]):
        strip("grille", lo, hi)
        for t in (0.25, 0.75):
            c = lo + (hi - lo) * t + [0.012, 0, 0]
            strip("plastic", c - [0, 0, 0.007], c + [0, 0, 0.007])
    # dark flaps behind the bumper and the bonnet, against looking through the edge of the opening
    strip("grille", rows[-1], rows[-1] + [-0.15, 0, 0.03])
    for i, out in ((0, -0.05), (-1, 0.05)):
        for lo, hi in zip(rows, rows[1:]):
            a, b = (lo[i], hi[i]) if i else (hi[i], lo[i])
            back = [-0.16, out, 0]
            m.add("grille", [(a, a + back, b + back), (a, b + back, b)])


def rack(m):
    """Aluminium frame on two roof bars, lidars, cameras and antennas."""
    z0, z1 = 1.376, 1.421
    zm, h = (z0 + z1) / 2, z1 - z0
    for y in (-0.53, 0.53):
        m.box("alu", (0.766, y, zm), (1.683, 0.04, h))
    for x in (-0.056, 0.465, 1.090, 1.587):
        m.box("alu", (x, 0, zm), (0.04, 1.02, h))
    for y in (-0.18, 0.18):
        m.box("alu", (1.34, y, zm), (0.46, 0.04, h))
    for x in (0.40, 1.16):
        m.box("plastic", (x, 0, z0 - 0.015), (0.045, 1.10, 0.03))
        for y in (-0.55, 0.55):
            m.box("plastic", (x, y, 1.30), (0.10, 0.07, 0.13))
    c = np.array(SENSORS["ouster_center"])
    for x in (0.465, 1.090):
        for y in (-0.50, 0.50):
            m.bar("alu", (x, y, z1), (c[0] + 0.04 * np.sign(x - c[0]), 0.04 * np.sign(y), 1.955), 0.035)
    m.box("alu", (c[0], 0, 1.960), (0.142, 0.142, 0.010))

    def ouster(at, r=0.045):
        for mat, lo, hi in (("alu", -0.058, -0.030), ("grille", -0.030, 0.030), ("alu", 0.030, 0.054)):
            top = [(0, hi)] if hi > 0.05 else []
            m.lathe(mat, [(r, lo), (r, hi)] + top, 16, at=at)
    ouster(c)
    for k in ("ouster_left", "ouster_right"):
        at = np.array(SENSORS[k])
        ouster(at - [0, 0, 0.030])
        m.lathe("alu", [(0, 0), (0.099, 0), (0.099, 0.006), (0, 0.006)], 20, at=at + [0, 0, 0.022])
    for k in ("swift_front", "swift_rear"):
        m.lathe("white", [(0, -0.02), (0.078, -0.02), (0.078, 0.008), (0.05, 0.020), (0, 0.022)], 16, at=SENSORS[k])
    x, y, z = SENSORS["luminar"]
    m.box("alu", (x - 0.09, y, z), (0.23, 0.29, 0.075))
    m.box("glass", (x + 0.027, y, z + 0.004), (0.008, 0.25, 0.04))
    m.box("alu", SENSORS["zed"], (0.033, 0.196, 0.035))
    m.box("plastic", np.array(SENSORS["zed"]) - [0.06, 0, 0], (0.09, 0.04, 0.02))
    for k, s in (("c2_left", 1), ("c2_right", -1)):
        a = np.radians(15 * s)
        m.box("plastic", SENSORS[k], (0.085, 0.055, 0.050), [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    for x, y in ((0.262, 0.51), (0.252, -0.508), (-0.038, -0.28)):
        m.box("plastic", (x, y, z1 + 0.09), (0.012, 0.012, 0.18))


def wheel():
    """One wheel, axis y, outer side +y; five double spokes over a dark dish."""
    m, r, w, n = Mesh(MATERIALS, MTL), AXLE, WHEEL_W / 2, 36
    ri = 0.270
    m.lathe("tyre", [(ri, -w), (r - 0.03, -w), (r, -w + 0.035), (r, w - 0.035), (r - 0.03, w), (ri + 0.01, w)], n, axis=1)
    m.lathe("rim", [(ri + 0.01, w), (ri - 0.006, w - 0.008), (ri - 0.014, w - 0.035)], n, axis=1)
    m.lathe("grille", [(ri - 0.014, w - 0.035), (ri - 0.02, w - 0.075), (0, w - 0.075)], n, axis=1)
    m.lathe("grille", [(0, -w + 0.02), (ri, -w)], n, axis=1)
    m.lathe("rim", [(0.066, w - 0.06), (0.058, w - 0.022), (0, w - 0.018)], 15, axis=1)
    for k in range(5):
        for s in (-1, 1):
            a0, a1 = 2 * np.pi * k / 5 + s * 0.40, 2 * np.pi * k / 5 + s * 0.17
            p0 = 0.045 * np.array([np.cos(a0), np.sin(a0)])
            p1 = (ri - 0.010) * np.array([np.cos(a1), np.sin(a1)])
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            q = np.array([-d[1], d[0]])
            P = [np.array([c[0], y, c[1]]) for y0, y1, p, h in
                 ((w - 0.028, w - 0.06, p0, 0.014), (w - 0.012, w - 0.05, p1, 0.021))
                 for y, c in ((y1, p - q * h), (y0, p - q * h), (y0, p + q * h), (y1, p + q * h))]
            tr = np.array([t for i in range(3) for t in ((P[i], P[i + 1], P[i + 5]), (P[i], P[i + 5], P[i + 4]))])
            face = np.cross(tr[2][1] - tr[2][0], tr[2][2] - tr[2][0])
            m.add("rim", tr if face[1] > 0 else tr[:, ::-1], 1)
    return m


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mesh_dir", help="directory with lexus.dae")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(here), "models", "lexus", "meshes"))
    p.add_argument("--error", type=float, default=0.008, help="largest deviation of the simplified panels [m]")
    args = p.parse_args()

    V, F, lab = panels(*load(os.path.join(args.mesh_dir, "lexus.dae")))
    # cut the right lamp out of the rear panel: the mirror image of the left one (middle at y = -0.010)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor((V * [1, -1, 1] - [0, 0.020, 0]).astype(np.float32)),
                     o3d.core.Tensor(F[lab == LAMP].astype(np.uint32)))
    near = sc.compute_distance(o3d.core.Tensor(V[F].astype(np.float32))).numpy().max(1) < 0.004
    lab[near & (lab == REAR)] = lab.max() + 1
    PANELS["tail"].append(lab.max())
    print(f"right rear lamp: {(near & (lab == lab.max())).sum()} of {(lab == LAMP).sum()} triangles")
    mat = np.full(lab.max() + 1, "body", object)
    for k in range(len(mat)):
        P = V[F[lab == k]].reshape(-1, 3)
        if (P.min(0) > GRILLE[0]).all() and (P.max(0) < GRILLE[1]).all():
            mat[k] = None
    for name, ks in PANELS.items():
        mat[ks] = name
    keep = np.array([mat[k] is not None for k in lab])
    F, lab = F[keep], lab[keep]
    front, back = seen(V, F)
    vis = front + back > 1
    F = np.where((back > front)[:, None], F[:, ::-1], F)
    print(f"{len(vis)} triangles, {vis.sum()} visible")
    F, lab = F[vis], lab[vis]
    V = fit(V)

    m = Mesh(MATERIALS, MTL)
    bands = stripes()
    for k in np.unique(lab):
        q = lab == k
        T = V[F[q]]
        if np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2 < 1e-3:
            continue
        v, f = simplify(V, F[q], 0.003 if mat[k] == "chrome" else args.error)
        T = v[f]
        paint(m, T, bands if mat[k] == "body" else [], mat[k])
        if k in BUMPER:             # dark back side, seen through the edge of the grille
            B = T[(T[..., 0].min(1) > 3.45) & (np.abs(T[..., 1]).min(1) < 0.75)]
            m.add("grille", B[:, ::-1] - [0.004, 0, 0])
    m.box("white", (3.860, 0, 0.13), (0.012, 0.52, 0.11))
    m.box("white", (-0.925, 0, 0.515), (0.012, 0.52, 0.11))
    grille(m)
    core(m, CORE)
    rack(m)
    os.makedirs(args.out_dir, exist_ok=True)
    m.write_mtl(args.out_dir, "lexus3 colours, written by convert_lexus3_mesh.py")
    src = "from the Autoware / jkk-research lexus.dae (Apache-2.0) by convert_lexus3_mesh.py"
    m.write(os.path.join(args.out_dir, "lexus3.obj"),
            f"lexus3 body {src}; origin = middle of the rear axle, x forward, z up")
    wheel().write(os.path.join(args.out_dir, "wheel.obj"), "lexus3 wheel, axis y, outer side +y")


if __name__ == "__main__":
    main()
