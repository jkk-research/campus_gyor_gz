#!/usr/bin/env python3
"""Low-poly people of the traffic: models/traffic_pedestrian and models/traffic_cyclist.

As with the cars (generate_traffic_cars.py) body.obj has one colour, set by the SDF material (the clothes),
and trim.obj the rest (skin, trousers, hair, bicycle): three materials for each person, because the materials
are what a picture or a lidar scan costs. The figures are rigid, the pedestrian in the middle of a step.
Origin: on the ground below the middle of the body or of the bicycle, x forward, z up.
"""
import os

import numpy as np

from generate_traffic_cars import Mesh

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MTL = {"skin": (0.80, 0.60, 0.48), "dark": (0.13, 0.14, 0.19)}


def ring(x, y, z, rx, ry, n):
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    return np.c_[x + rx * np.cos(a), y + ry * np.sin(a), np.full(n, z)]


def tube(m, material, rings, bottom=True, top=True):
    """Skin over rings of corners that lie above each other."""
    for a, b in zip(rings, rings[1:]):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            m.add(material, a[i], a[j], b[j], b[i])
    if bottom:
        m.add(material, *rings[0][::-1])
    if top:
        m.add(material, *rings[-1])


def limb(m, material, points, radii, n=4):
    """Bent rod with n sides through the points."""
    P, rings = np.array(points, float), []
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1] + np.pi / n
    for k, r in enumerate(radii):
        t = P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]
        t /= np.linalg.norm(t)
        u = np.cross([0, 1, 0] if abs(t[1]) < 0.9 else [1, 0, 0], t)
        u /= np.linalg.norm(u)
        rings.append(P[k] + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(t, u)))
    tube(m, material, rings)


def head(m, x, z):
    tube(m, "skin", [ring(x - 0.01, 0, z - 0.19, 0.055, 0.055, 6), ring(x + 0.005, 0, z - 0.12, 0.05, 0.05, 6), ring(x + 0.015, 0, z - 0.06, 0.085, 0.07, 6),
                     ring(x, 0, z + 0.02, 0.095, 0.08, 6)], False, False)
    tube(m, "dark", [ring(x, 0, z + 0.02, 0.098, 0.083, 6), ring(x - 0.012, 0, z + 0.085, 0.085, 0.072, 6),
                     ring(x - 0.02, 0, z + 0.12, 0.04, 0.035, 6)], False)


def pedestrian():
    body, trim = Mesh(), Mesh()
    tube(body, "body", [ring(0, 0, 0.80, 0.12, 0.165, 8), ring(0, 0, 1.10, 0.115, 0.165, 8), ring(0, 0, 1.36, 0.12, 0.205, 8),
                        ring(-0.01, 0, 1.47, 0.06, 0.09, 8)])
    for s in (1, -1):               # left leg in front, the arms swing against the legs
        y = s * 0.085
        limb(body, "body", [(0, s * 0.215, 1.38), (-s * 0.07, s * 0.25, 1.12), (0.08 if s < 0 else -0.05, s * 0.245, 0.90)], (0.055, 0.045, 0.038))
        x = 0.22 if s > 0 else -0.19
        limb(trim, "dark", [(0, y, 0.84), (s * 0.13 + 0.04, y, 0.46), (x, y, 0.07)], (0.10, 0.072, 0.05))
        a, b = [(x - 0.08, y + q, 0.0) for q in (-0.045, 0.045)], [(x + 0.17, y + q, 0.0) for q in (0.04, -0.04)]       # shoe
        c, d = [(x - 0.06, y + q, 0.10) for q in (-0.04, 0.04)], [(x + 0.17, y + q, 0.03) for q in (0.04, -0.04)]
        trim.add("dark", c[0], d[1], d[0], c[1])
        trim.add("dark", a[0], b[1], d[1], c[0])
        trim.add("dark", b[0], a[1], c[1], d[0])
    head(trim, 0.0, 1.62)
    return body, trim


def cyclist():
    body, trim = Mesh(), Mesh()
    radius, base = 0.34, 0.53
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    for x in (base, -base):         # wheels: flat rings
        for t, u in zip(a, np.roll(a, -1)):
            q = [(x + r * np.cos(v), radius + r * np.sin(v)) for r, v in ((radius, t), (radius, u), (radius - 0.055, u), (radius - 0.055, t))]
            trim.add("dark", *[(p[0], 0.02, p[1]) for p in q[::-1]])
            trim.add("dark", *[(p[0], -0.02, p[1]) for p in q])
            trim.add("dark", (q[0][0], -0.02, q[0][1]), (q[0][0], 0.02, q[0][1]), (q[1][0], 0.02, q[1][1]), (q[1][0], -0.02, q[1][1]))
    seat, crank, neck, top = (-0.24, 0, 0.92), (-0.06, 0, 0.30), (0.36, 0, 0.82), (-0.20, 0, 0.78)
    for p, q in ((seat, crank), (crank, neck), (top, neck), (crank, (-base, 0, radius)), (top, (-base, 0, radius)), ((0.34, 0, 1.02), (base, 0, radius))):
        limb(trim, "dark", [p, q], (0.024, 0.024), n=3)
    limb(trim, "dark", [(0.36, -0.27, 1.02), (0.36, 0.27, 1.02)], (0.018, 0.018), n=3)
    limb(body, "body", [(-0.24, 0, 0.93), (-0.10, 0, 1.16), (0.06, 0, 1.38), (0.12, 0, 1.46)], (0.15, 0.155, 0.17, 0.09), n=8)
    for s in (1, -1):
        limb(body, "body", [(0.05, s * 0.17, 1.37), (0.20, s * 0.24, 1.16), (0.36, s * 0.22, 1.05)], (0.052, 0.045, 0.036))
        knee, foot = ((0.17, 0.10, 0.86), (0.05, 0.11, 0.48)) if s > 0 else ((0.10, -0.10, 0.62), (-0.10, -0.11, 0.16))
        limb(trim, "dark", [(-0.18, s * 0.08, 0.95), knee, foot], (0.09, 0.068, 0.045))
        limb(trim, "dark", [(foot[0] - 0.08, foot[1], foot[2] - 0.05), (foot[0] + 0.16, foot[1], foot[2] - 0.06)], (0.045, 0.035))
    head(trim, 0.17, 1.60)
    return body, trim


SDF = """<?xml version="1.0"?>
<!-- Low-poly {kind} of the traffic, generated by scripts/generate_people.py.
     campus_gyor_gz_application/launch/application.launch.py puts copies into the world, with their own name and colour.
     Static and without collision: the physics has nothing to do with it, the traffic node puts all people where they are
     with one message (pose_bridge). -->
<sdf version="1.9">
  <model name="traffic_{kind}">
    <static>true</static>
    <link name="base_link">
      <visual name="body"><laser_retro>35</laser_retro>
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>model://traffic_{kind}/meshes/body.obj</uri></mesh></geometry>
        <material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse><specular>0.05 0.05 0.05 1</specular></material>
      </visual>
      <visual name="trim"><laser_retro>25</laser_retro>
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>model://traffic_{kind}/meshes/trim.obj</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
"""
CONFIG = """<?xml version="1.0"?>
<model>
  <name>traffic_{kind}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Low-poly {kind} of the campus traffic.</description>
</model>
"""


def main():
    for kind, (body, trim) in (("pedestrian", pedestrian()), ("cyclist", cyclist())):
        folder = os.path.join(MODELS, f"traffic_{kind}")
        meshes = os.path.join(folder, "meshes")
        os.makedirs(meshes, exist_ok=True)
        body.write(os.path.join(meshes, "body.obj"))
        trim.write(os.path.join(meshes, "trim.obj"), "trim.mtl")
        for name in ("body.obj", "trim.obj"):
            path = os.path.join(meshes, name)
            text = open(path).read().replace("generate_traffic_cars.py", "generate_people.py")
            open(path, "w").write(text)
        with open(os.path.join(meshes, "trim.mtl"), "w") as fh:
            for name, c in MTL.items():
                fh.write("newmtl {0}\nKa {1} {2} {3}\nKd {1} {2} {3}\nKs 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n".format(name, *c))
        open(os.path.join(folder, "model.sdf"), "w").write(SDF.format(kind=kind))
        open(os.path.join(folder, "model.config"), "w").write(CONFIG.format(kind=kind))
        P = np.vstack([p for m in (body, trim) for _, p in m.faces])
        size = sum(os.path.getsize(os.path.join(meshes, f)) for f in os.listdir(meshes))
        print(f"{kind}: {sum(len(p) - 2 for m in (body, trim) for _, p in m.faces)} triangles, {size / 1000:.0f} kB, "
              f"x {P[:, 0].min():.2f}..{P[:, 0].max():.2f}, y {P[:, 1].min():.2f}..{P[:, 1].max():.2f}, z {P[:, 2].min():.2f}..{P[:, 2].max():.2f}")


if __name__ == "__main__":
    main()
