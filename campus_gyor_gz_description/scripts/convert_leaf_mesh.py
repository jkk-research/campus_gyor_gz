#!/usr/bin/env python3
"""Nissan Leaf visual of the Gazebo model from the nissan_bringup mesh (171 k triangles).

The body fits the JKK drawing Nissan_Leaf_Sensor_Main_2026 as it is and has only about 10 k
triangles: bodywork, windows and lamps are kept, panels are simplified to --error. The rest
is rebuilt:

  * the wheels (16.5 k triangles, too large) become one wheel mesh (wheel.obj) that hangs on
    the wheel links of model.sdf: it rolls and steers; black steel rims as on the real car;
  * roof rack, sensors and screws (over 140 k triangles) become plain bars and cylinders at the
    positions of the drawing (SENSORS);
  * colours, number plate and teal stripes follow a photo of the car.

The source is the leaf.obj of the first commits of this repository:

  git show 471f263:campus_gyor_gz_description/models/leaf/meshes/leaf.obj > leaf_source.obj
  python3 convert_leaf_mesh.py leaf_source.obj        # needs open3d

Writes models/leaf/meshes/{leaf,wheel}.obj and leaf.mtl.
"""

import argparse
import os

import numpy as np

from car_mesh import Mesh, ccw, chevron, core, paint, panels, seen, simplify

MTL = "leaf.mtl"
# Nissan_Leaf_Sensor_Main_2026: origin = middle of the rear axle, AXLE above the road; x forward, z up
AXLE, WHEEL_W = 0.300, 0.205
SENSORS = {"novatel_back": (0.637, 0.412, 1.361), "novatel_front": (1.426, -0.405, 1.349),
           "duro": (-0.163, 0, 1.167), "ouster": (1.832, 0.580, 1.286),
           "fixposition": (1.809, -0.371, 1.294), "c2": (1.990, 0, 1.255)}
MATERIALS = {
    "body": ((0.86, 0.87, 0.87), 0.08), "glass": ((0.07, 0.08, 0.09), 0.25),
    "plastic": ((0.07, 0.07, 0.075), 0.04), "head": ((0.80, 0.84, 0.88), 0.20),
    "tail": ((0.60, 0.05, 0.06), 0.10), "teal": ((0.13, 0.52, 0.55), 0.06),
    "badge": ((0.10, 0.25, 0.50), 0.10), "plate": ((0.25, 0.62, 0.28), 0.04),
    "white": ((0.90, 0.90, 0.90), 0.05), "alu": ((0.50, 0.51, 0.52), 0.10),
    "tyre": ((0.06, 0.06, 0.06), 0.02), "rim": ((0.13, 0.13, 0.14), 0.08), "hub": ((0.45, 0.45, 0.46), 0.10)}
# dark boxes inside: x from, to; bottom (z, half width); top (z, half width); how much shorter the top is
CORE = [(-0.60, 3.25, (0.0, 0.55), (0.42, 0.52), 0.0), (0.42, 2.28, (-0.08, 0.78), (0.60, 0.72), 0.0),
        (-0.25, 2.00, (0.60, 0.70), (1.10, 0.52), 0.55)]
# material of the source -> material here; the others are wheels, rack and sensors
KEEP = {"02___karosszeria": "body", "wire_134110008": "body", "03___muanyag": "plastic", "07___uveg": "glass",
        "14___elsolampa": "head", "13___Default": "tail", "08___nissan_jel": "badge"}


def load(path):
    V, F, mat, m = [], [], [], None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(c) for c in line.split()[1:4]])
            elif line.startswith("usemtl"):
                m = KEEP.get(line.split()[1])
            elif line.startswith("f ") and m:
                q = [int(c.split("/")[0]) - 1 for c in line.split()[1:]]
                F += [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]
                mat += [m] * (len(q) - 2)
    return np.array(V), np.array(F), np.array(mat)


def stripes():
    """Teal chevrons behind the front bumper and the bands over the rear corner, x, z."""
    out = chevron(3.33, 0.13, 0.08, 0.10, 0.05) + chevron(3.23, 0.13, 0.08, 0.10, 0.05)
    for x in (-0.12, 0.12):
        out.append(np.array([(x, 0.62), (x - 0.10, 0.92), (x + 0.02, 0.92), (x + 0.12, 0.62)]))
        out.append(np.array([(x, 0.62), (x + 0.12, 0.62), (x - 0.06, 0.30), (x - 0.18, 0.30)]))
    return ccw(out)


def rack(m):
    """Two roof bars, the aluminium frame, antennas, lidar, camera."""
    for x in (0.687, 1.375):
        m.box("plastic", (x, 0, 1.287), (0.045, 1.30, 0.030))
        for y in (-0.53, 0.53):
            m.box("plastic", (x, y, 1.20), (0.10, 0.06, 0.15))
    m.box("alu", (1.33, 0, 1.250), (1.27, 0.07, 0.040))
    m.box("alu", (1.60, 0.363, 1.250), (0.44, 0.04, 0.040))
    m.box("alu", (1.62, -0.371, 1.250), (0.40, 0.04, 0.040))
    m.box("alu", (1.81, 0, 1.215), (0.08, 1.27, 0.040))
    for k in ("novatel_back", "novatel_front"):
        x, y, z = SENSORS[k]
        m.lathe("alu", [(0.02, -0.075), (0.02, -0.02)], 8, at=(x, y, z))
        m.lathe("white", [(0, -0.025), (0.045, -0.025), (0.088, 0.0), (0.080, 0.018), (0, 0.022)], 16, at=(x, y, z))
    m.lathe("white", [(0, -0.03), (0.078, -0.03), (0.078, 0.005), (0.05, 0.014), (0, 0.016)], 16, at=SENSORS["duro"])
    at = np.array(SENSORS["ouster"])
    m.box("alu", at - [0, 0, 0.048], (0.10, 0.10, 0.012))
    for mat, prof in (("alu", [(0.043, -0.042), (0.043, -0.024)]), ("plastic", [(0.043, -0.024), (0.043, 0.024)]),
                      ("alu", [(0.043, 0.024), (0.043, 0.040), (0, 0.040)])):
        m.lathe(mat, prof, 16, at=at)
    m.box("plastic", np.array(SENSORS["fixposition"]) - [0, 0, 0.022], (0.11, 0.11, 0.050))
    m.box("plastic", SENSORS["c2"], (0.085, 0.055, 0.050))


def wheel():
    """One wheel, axis y, outer side +y: black steel rim with a ring of holes and five nuts."""
    m, r, w, n = Mesh(MATERIALS, MTL), AXLE, WHEEL_W / 2, 32
    ri = 0.205
    m.lathe("tyre", [(ri, -w), (r - 0.025, -w), (r, -w + 0.03), (r, w - 0.03), (r - 0.025, w), (ri + 0.012, w - 0.004)], n, axis=1)
    m.lathe("rim", [(ri + 0.012, w - 0.004), (ri - 0.006, w - 0.010), (ri - 0.012, w - 0.055), (0.135, w - 0.050),
                    (0.085, w - 0.022), (0, w - 0.022)], n, axis=1)
    m.lathe("tyre", [(0, -w + 0.02), (ri, -w)], n, axis=1)
    m.lathe("hub", [(0.030, w - 0.022), (0.028, w - 0.006), (0, w - 0.006)], 10, axis=1)

    def disc(mat, c, y, a, r0, r1, k):
        """Flat ellipse, r0 along the radius, r1 across."""
        e, t = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        P = [c * e + r0 * np.cos(b) * e + r1 * np.sin(b) * t for b in 2 * np.pi * np.arange(k) / k]
        P = [np.array([p[0], y(np.hypot(*p)), p[1]]) for p in P]
        m.add(mat, [(P[0], P[i + 1], P[i]) for i in range(1, k - 1)], 1)
    for i in range(12):
        disc("tyre", 0.158, lambda q: w - 0.045, 2 * np.pi * i / 12, 0.020, 0.024, 6)
    for i in range(5):
        disc("hub", 0.057, lambda q: w - 0.019, 2 * np.pi * i / 5, 0.011, 0.011, 6)
    return m


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="leaf.obj of commit 471f263")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(here), "models", "leaf", "meshes"))
    p.add_argument("--error", type=float, default=0.003, help="largest deviation of the simplified panels [m]")
    args = p.parse_args()

    V, F, mat = load(args.source)
    parts = []                               # panels are made per material: colours may touch
    for k in np.unique(mat):
        v, f, lab = panels(V, F[mat == k])
        for i in np.unique(lab):
            q = f[lab == i]
            lo, hi = v[q].reshape(-1, 3).min(0), v[q].reshape(-1, 3).max(0)
            rack_part = lo[2] > 1.10 and lo[0] > 0.5
            bumper_part = lo[0] > 3.6 and hi[2] < 0.35      # number plate, sensors in front of the bumper
            if not (k in ("body", "plastic") and (rack_part or bumper_part)):
                parts.append((k, v, q))
    AV, AF, off = [], [], 0
    for k, v, q in parts:
        used, fl = np.unique(q, return_inverse=True)
        AV.append(v[used])
        AF.append(fl.reshape(-1, 3) + off)
        off += len(used)
    AV, owner = np.concatenate(AV), np.repeat(np.arange(len(parts)), [len(f) for f in AF])
    AF = np.concatenate(AF)
    front, back = seen(AV, AF)
    AF = np.where((back > front)[:, None], AF[:, ::-1], AF)
    vis = front + back > 1
    print(f"{len(AF)} triangles without wheels, rack and sensors, {vis.sum()} visible")

    m = Mesh(MATERIALS, MTL)
    bands = stripes()
    for i, (k, _, _) in enumerate(parts):
        q = AF[vis & (owner == i)]
        T = AV[q]
        if len(q) == 0 or np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2 < 5e-4:
            continue
        v, f = simplify(AV, q, args.error)
        paint(m, v[f], bands if k == "body" else [], k)
    m.box("plate", (3.665, 0, 0.10), (0.012, 0.52, 0.11))
    m.box("plastic", (3.655, 0, 0.10), (0.012, 0.56, 0.13))
    y = np.linspace(-0.40, 0.40, 9)              # dark air intake behind and beside the plate
    lo, hi = (np.stack([3.655 - 0.32 * y ** 2, y, np.full(9, z)], 1) for z in (0.03, 0.10))
    m.add("plastic", [t for i in range(8) for t in ((lo[i], lo[i + 1], hi[i + 1]), (lo[i], hi[i + 1], hi[i]))])
    core(m, CORE, "plastic")
    rack(m)
    os.makedirs(args.out_dir, exist_ok=True)
    m.write_mtl(args.out_dir, "Nissan Leaf colours, written by convert_leaf_mesh.py")
    m.write(os.path.join(args.out_dir, "leaf.obj"),
            "Nissan Leaf body from nissan_bringup by convert_leaf_mesh.py; origin = middle of the rear axle, x forward, z up")
    wheel().write(os.path.join(args.out_dir, "wheel.obj"), "Nissan Leaf wheel, axis y, outer side +y")


if __name__ == "__main__":
    main()
