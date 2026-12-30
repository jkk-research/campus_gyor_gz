#!/usr/bin/env python3
"""Barriers (raised) and road signs of the campus (model campus_gyor_gates_signs).

Barriers: the lift gates of the campus roads known to OpenStreetMap ((c) OpenStreetMap
contributors, ODbL). Post, direction and length of the arm are measured in the PCD, which
shows the arms and at three of them even the sweep of the moving arm (GATES). All stand open;
static, no joint. Left out: the two gates in the doorways of the car park under Igazgatasi
epulet (closed walls in the building model, no arm in the PCD).

Signs, derived from the lanelet2 map:
  * STOP and give way: the traffic_sign lines of the map, with their position and height;
  * pedestrian crossing: at every crosswalk lanelet, for every direction of the road;
  * give way + roundabout: at the entries of the roundabouts (rings of traffic_lanes.json).
They stand on the right of the road. Where the PCD shows a sign close by (the film reflects strongly), they
get its place. No speed limits: the lower speed_limit of a lanelet is mostly that of a turn, not of a sign.

Low poly: arms are one striped bar, posts have four sides, signs are flat plates with the
symbol as a few polygons in front. Visual + collision (posts, cabinets, arms).

  generate_gates_signs.py --lanelet lanelet2_map_2026_12_28.osm --pcd pointcloud_map_2026_07_20.pcd
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_street_details import box  # noqa: E402
from generate_traffic_lanes import read_ground, read_lanelets, read_obj, tags  # noqa: E402

MODELS = os.path.join(os.path.dirname(HERE), "models")
LANES = os.path.join(HERE, "..", "..", "campus_gyor_gz_application", "config", "traffic_lanes.json")
OBSTACLES = ("campus_gyor_buildings/meshes/buildings_collision.obj", "campus_gyor_detailed_buildings/meshes/collision.obj",
             "campus_gyor_street_details/meshes/collision.obj", "campus_gyor_trees/meshes/trunks.obj")
# post x, y; direction of the closed arm [deg]; its length [m]
GATES = [(-164.60, -173.83, 28.6, 4.3),    # car park west of Igazgatasi epulet
         (-86.10, -170.86, 2.1, 4.1), (-85.30, -175.53, 178.4, 3.9),    # car park east of it, both directions
         (-83.00, 116.70, 92.0, 4.2), (-124.85, 116.90, -89.0, 4.0),    # passage of the laboratories, both ends
         (-51.10, 131.10, 183.4, 4.5), (-135.70, 106.28, 183.4, 4.0),   # its access roads
         (44.84, 6.30, -90.0, 5.0),        # Management Campus
         (-133.60, 47.95, -5.0, 4.5)]      # campus road (seen open)
ARM_Z, OPEN = 1.05, 86.0                   # height of the arm's axis, opening angle [deg]
POST, BOTTOM = 0.06, 2.1                   # width of the sign posts, lower edge of the signs
COLOURS = {"white": (0.92, 0.92, 0.92), "red": (0.78, 0.08, 0.10), "blue": (0.05, 0.27, 0.62), "black": (0.06, 0.06, 0.06),
           "steel": (0.55, 0.57, 0.59), "cabinet": (0.86, 0.86, 0.84)}


def ngon(n, r, turn=0.0):
    a = 2 * np.pi * (np.arange(n) + turn) / n
    return np.c_[r * np.cos(a), r * np.sin(a)]


def rect(u, v, w, h):
    return np.array([(u, v), (u + w, v), (u + w, v + h), (u, v + h)])


def letters():
    """STOP, height 0.24."""
    h, w, t, u, out = 0.24, 0.115, 0.036, -0.275, []
    m = (h - t) / 2
    full = {"S": [(0, h - t, w, t), (0, m, w, t), (0, 0, w, t), (0, h / 2, t, h / 2), (w - t, 0, t, h / 2)],
            "T": [(0, h - t, w, t), ((w - t) / 2, 0, t, h - t)], "O": [(0, h - t, w, t), (0, 0, w, t), (0, t, t, h - 2 * t), (w - t, t, t, h - 2 * t)],
            "P": [(0, 0, t, h), (t, h - t, w - t, t), (t, m, w - t, t), (w - t, m, t, h / 2)]}
    for c in "STOP":
        out += [rect(u + x, y - h / 2, a, b) for x, y, a, b in full[c]]
        u += w + 0.030
    return out


def symbol(kind):
    """Layers from the back to the front: (colour, polygons (u to the right, v up)), and the height of the plate."""
    if kind == "stop":
        return [("white", [ngon(8, 0.42, 0.5)]), ("red", [ngon(8, 0.385, 0.5)]), ("white", letters())], 0.78
    if kind == "crossing":
        man = [ngon(6, 0.035) + (0.0, 0.125), np.array([(-0.035, -0.01), (0.03, -0.01), (0.035, 0.085), (-0.03, 0.085)]),
               np.array([(-0.115, -0.135), (-0.075, -0.135), (0.0, -0.01), (-0.035, -0.01)]),
               np.array([(0.065, -0.135), (0.105, -0.135), (0.03, -0.01), (-0.005, -0.01)])]
        return [("blue", [rect(-0.3, -0.3, 0.6, 0.6)]), ("white", [np.array([(-0.26, -0.21), (0.26, -0.21), (0, 0.25)])]), ("black", man)], 0.6
    if kind == "yield":
        t = np.array([(0, -0.40), (0.45, 0.38), (-0.45, 0.38)])
        return [("red", [t]), ("white", [t * 0.68 + (0, 0.04)])], 0.78
    arrows = []                                          # roundabout
    for k in range(3):
        a = np.radians(90 + 120 * k)
        p = [np.array([(r * np.cos(b), r * np.sin(b)) for r, b in ((0.13, a), (0.20, a), (0.20, a - 0.55), (0.13, a - 0.55))]),
             np.array([(r * np.cos(b), r * np.sin(b)) for r, b in ((0.13, a - 0.55), (0.20, a - 0.55), (0.20, a - 1.1), (0.13, a - 1.1))]),
             np.array([(r * np.cos(b), r * np.sin(b)) for r, b in ((0.085, a - 1.1), (0.245, a - 1.1), (0.165, a - 1.65))])]
        arrows += [q * (-1, 1) for q in p]           # counter-clockwise
    return [("blue", [ngon(12, 0.30, 0.5)]), ("white", arrows)], 0.6


def sign(kinds, x, y, z, heading, bottom=BOTTOM):
    """Post with plates one above the other, facing the traffic that comes along the heading: colour -> triangles."""
    d = np.array([np.cos(heading), np.sin(heading), 0])
    right, up, out, v = np.array([d[1], -d[0], 0]), np.array([0, 0, 1.0]), {}, bottom
    for kind in reversed(kinds):
        layers, h = symbol(kind)
        c = np.array([x, y, z + v + h / 2]) - d * (0.71 * POST + 0.01)
        for i, (colour, polys) in enumerate(layers):
            for q in polys:
                P = c - d * 0.012 * i + q[:, :1] * right + q[:, 1:] * up
                t = np.array([[P[0], P[k], P[k + 1]] for k in range(1, len(P) - 1)])
                if np.cross(t[0, 1] - t[0, 0], t[0, 2] - t[0, 0]) @ d > 0:
                    t = t[:, ::-1]
                out.setdefault(colour, []).append(t)
                if i == 0:
                    out.setdefault("steel", []).append(t[:, ::-1] + d * 0.004)        # back of the plate
        v += h + 0.04
    out.setdefault("steel", []).append(np.array(box((x, y, z + (v - 0.2) / 2 - 0.1), (POST, POST, v))))
    return out


def gate(x, y, z, deg, length):
    a, o = np.radians(deg), np.radians(OPEN)
    f, side = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])

    def turned(t):
        t = np.asarray(t, float)
        return t[..., :1] * f + t[..., 1:2] * side + t[..., 2:] * [0, 0, 1] + [x, y, z]
    out = {"cabinet": [turned(box((0, 0, 0.45), (0.32, 0.34, 1.1)))], "red": [turned(box((0, 0, 1.04), (0.34, 0.36, 0.08)))]}
    # the arm turns in front of the cabinet, stripes of about half a metre
    n = int(round(length / 0.5))
    s = np.linspace(-0.25, length, n + 1)
    e, up = np.array([np.cos(o), 0, np.sin(o)]), np.array([-np.sin(o), 0, np.cos(o)])
    sec = [(-0.025, -0.05), (0.025, -0.05), (0.025, 0.05), (-0.025, 0.05)]
    ring = turned([[t * e + c * up + [0, 0.21 + b, ARM_Z] for b, c in sec] for t in s])
    for i in range(n):
        t = []
        for k in range(4):
            p, q, r, w = ring[i, k], ring[i, (k + 1) % 4], ring[i + 1, (k + 1) % 4], ring[i + 1, k]
            t += [(p, r, q), (p, w, r)]
        for cap, ends in ((0, (0, 1, 2, 3)), (n - 1, (3, 2, 1, 0))):
            if i == cap:
                c = ring[0 if cap == 0 else n][list(ends)]
                t += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]
        out.setdefault("red" if i % 2 else "white", []).append(np.array(t))
    return out


class Line:
    """Polyline with arc length."""

    def __init__(self, P):
        self.P = np.asarray(P, float)
        self.s = np.r_[0, np.cumsum(np.hypot(*np.diff(self.P, axis=0).T))]
        self.length = self.s[-1]

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.P[:, i]) for i in (0, 1)], -1)

    def project(self, q):
        s = np.linspace(0, self.length, max(2, int(self.length / 0.05)))
        return s[np.hypot(*(self.at(s) - q).T).argmin()]


class Road:
    """Distance to the nearest lanelet, 0 on it; raster of RES m."""
    RES = 0.1

    def __init__(self, polys):
        self.o = np.min([q.min(0) for q in polys], 0) - 10
        n = np.ceil((np.max([q.max(0) for q in polys], 0) + 10 - self.o) / self.RES).astype(int)
        m = np.full((n[1], n[0]), 255, np.uint8)
        for q in polys:
            cv2.fillPoly(m, [np.round((q - self.o) / self.RES).astype(np.int32)], 0)
        self.d = cv2.distanceTransform(m, cv2.DIST_L2, 5) * self.RES

    def distance(self, x, y):
        i, j = np.round((np.array([y, x]) - self.o[::-1]) / self.RES).astype(int)
        return float(self.d[i, j]) if 0 <= i < self.d.shape[0] and 0 <= j < self.d.shape[1] else 99.0


def near_triangle(t, q):
    """Distance of q to the triangle t (n,2), 0 inside."""
    a, e = t, np.roll(t, -1, 0) - t
    u = np.clip(((q - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
    c = e[:, 0] * (q - a)[:, 1] - e[:, 1] * (q - a)[:, 0]
    return 0.0 if (c > 0).all() or (c < 0).all() else np.hypot(*(a + u[:, None] * e - q).T).min()


class Cloud:
    """Signs in the lidar map: their film reflects over ten times more than anything else at that height."""
    BRIGHT, HEIGHT = 700, (1.6, 3.8)

    def __init__(self, path, ground):
        with open(path, "rb") as f:
            for line in iter(f.readline, b""):
                if line.startswith(b"POINTS"):
                    n = int(line.split()[1])
                if line.startswith(b"DATA"):
                    break
            P = np.fromfile(f, "<f4").reshape(n, -1)
        P = P[P[:, 3] > self.BRIGHT].astype(float)
        h = P[:, 2] - np.ma.filled(ground(P[:, 0], P[:, 1]), np.nan)
        self.P = P[(h > self.HEIGHT[0]) & (h < self.HEIGHT[1]), :2]

    def sign(self, x, y, r):
        """Middle of the nearest sign within r, or None."""
        P = self.P[np.hypot(*(self.P - (x, y)).T) < r + 1]
        best = None
        while len(P):
            m = np.hypot(*(P - P[0]).T) < 0.6
            for _ in range(5):
                m = np.hypot(*(P - np.median(P[m], 0)).T) < 0.6
                if not m.any():
                    break
            if m.sum() >= 10:
                c = np.median(P[m], 0)
                d = np.hypot(*(c - (x, y)))
                if d < r and (best is None or d < best[1]):
                    best = c, d
            m[0] = True
            P = P[~m]
        return best and best[0]


def crosswalks(osm):
    root = ET.parse(osm).getroot()
    node = {n.get("id"): (float(t["local_x"]), float(t["local_y"]), float(t.get("ele", 0)))
            for n in root.findall("node") for t in [tags(n)] if "local_x" in t}
    way = {w.get("id"): ([node[x.get("ref")] for x in w.findall("nd")], tags(w)) for w in root.findall("way")}
    walks = [cv2.convexHull(np.float32([p[:2] for x in r.findall("member") if x.get("type") == "way" for p in way[x.get("ref")][0]]))[:, 0]
             for r in root.findall("relation") if tags(r).get("subtype") == "crosswalk"]
    signs = []
    for r in root.findall("relation"):
        if tags(r).get("type") == "regulatory_element" and tags(r).get("subtype") == "traffic_sign":
            m = {x.get("role"): way[x.get("ref")] for x in r.findall("member")}
            signs.append((np.array(m["refers"][0]), np.array(m["ref_line"][0]), m["refers"][1]["subtype"].split("_")[0]))
    return walks, signs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lanelet", required=True)
    p.add_argument("--pcd", required=True)
    p.add_argument("--lanes", default=LANES, help="traffic_lanes.json (rings of the roundabouts)")
    p.add_argument("--out-dir", default=os.path.join(MODELS, "campus_gyor_gates_signs"))
    args = p.parse_args()

    ground = read_ground(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground.obj"))
    cloud = Cloud(args.pcd, ground)
    LL = read_lanelets(args.lanelet)
    ring = {int(k) for k, v in json.load(open(args.lanes))["lanes"].items() if v["ring"]}
    walks, signs = crosswalks(args.lanelet)
    road = Road([v["poly"] for v in LL.values()])
    begin = {}
    for k, v in LL.items():
        begin.setdefault((v["left"][0], v["right"][0]), []).append(k)
    follow = {k: begin.get((v["left"][-1], v["right"][-1]), []) for k, v in LL.items()}
    tri = np.concatenate([V[F] for V, F in (read_obj(os.path.join(MODELS, o)) for o in OBSTACLES)])

    def height(x, y):
        z = np.ma.filled(ground(x, y), np.nan)
        return float(z)

    def blocked(x, y):
        z = height(x, y)
        if np.isnan(z):
            return True
        near = (tri[:, :, :2].min(1) < (x + 0.4, y + 0.4)).all(1) & (tri[:, :, :2].max(1) > (x - 0.4, y - 0.4)).all(1) \
            & (tri[:, :, 2].max(1) > z + 0.3) & (tri[:, :, 2].min(1) < z + 2.8)
        return any(near_triangle(t[:, :2], np.array([x, y])) < 0.4 for t in tri[near])
    placed = []     # kinds, x, y, heading, bottom

    def put(kinds, k, s, back, same=9.0):
        """Sign beside lanelet k at the length s of its right bound; moves away from the road and backwards if it must."""
        line = Line(LL[k]["R"])
        for ds in np.arange(0, back + 0.1, 0.5):
            u = s - ds
            if u < 0:
                break
            a, b = line.at(np.clip(u + np.array([-0.6, 0.6]), 0, line.length))
            d = (b - a) / np.linalg.norm(b - a)
            for off in np.arange(0.7, 5.1, 0.4):
                x, y = (a + b) / 2 + off * np.array([d[1], -d[0]])
                if road.distance(x, y) < 0.45 or blocked(x, y):
                    continue
                yaw = np.arctan2(d[1], d[0])
                if any(q[0] == kinds and np.hypot(q[1] - x, q[2] - y) < same and np.cos(q[3] - yaw) > 0.3 for q in placed):
                    return
                if any(np.hypot(q[1] - x, q[2] - y) < 1.3 for q in placed):
                    break
                seen = cloud.sign(x, y, 4.5)
                if seen is not None and road.distance(*seen) > 0.3 and not blocked(*seen) and \
                        not any(np.hypot(q[1] - seen[0], q[2] - seen[1]) < 1.0 for q in placed) and (seen - a) @ [d[1], -d[0]] > 0:
                    placed.append((kinds, *seen, yaw, BOTTOM, True))
                else:
                    placed.append((kinds, x, y, yaw, BOTTOM, False))
                return
        print(f"  no room for {kinds} at lanelet {k}")

    for plate, line, kind in signs:
        c, q = plate[:, :2].mean(0), line[:, :2]
        k = min(LL, key=lambda i: np.hypot(*(np.r_[Line(LL[i]["L"]).at(Line(LL[i]["L"]).project(q.mean(0))), Line(LL[i]["R"]).at(Line(LL[i]["R"]).project(q.mean(0)))].reshape(2, 2).mean(0) - q.mean(0))))
        R = LL[k]["R"]
        i = np.hypot(*(R - q.mean(0)).T).argmin()
        run = R[min(i + 1, len(R) - 1)] - R[max(i - 1, 0)]
        n = np.array([-(q[1] - q[0])[1], (q[1] - q[0])[0]])
        n = n if n @ run > 0 else -n
        placed.append(((kind,), *c, np.arctan2(n[1], n[0]), float(plate[:, 2].mean()) - height(*c), False))
    for k, v in LL.items():
        if k not in ring and any(j in ring for j in follow[k]):
            put(("yield", "roundabout"), k, Line(v["R"]).length - 0.5, 8.0)
    for w in walks:
        for k, v in LL.items():
            left, right, f = Line(v["L"]), Line(v["R"]), np.linspace(0, 1, 200)
            inside = Path(w).contains_points((left.at(f * left.length) + right.at(f * right.length)) / 2)
            if inside.sum() * right.length / 200 > 1.0:
                s = f[inside.argmax()] * right.length
                if s < 1.0:                                   # the crossing begins with the lanelet: stand beside the one before it
                    before = [j for j in LL if k in follow[j]]
                    if before:
                        put(("crossing",), before[0], Line(LL[before[0]]["R"]).length - 0.6, 6.0)
                        continue
                put(("crossing",), k, max(s - 0.6, 0.3), 6.0)

    parts, col = {k: [] for k in COLOURS}, []
    for x, y, deg, length in GATES:
        z = height(x, y)
        for k, t in gate(x, y, z, deg, length).items():
            parts[k] += t
        a, r = np.radians(deg), np.array([-np.sin(np.radians(deg)), np.cos(np.radians(deg))]) * 0.21
        col += [np.array(box((x, y, z + 0.5), (0.36, 0.36, 1.1))),
                np.array(box((x + r[0] + 0.15 * np.cos(a), y + r[1] + 0.15 * np.sin(a), z + ARM_Z + length / 2), (0.3, 0.3, length)))]
        print(f"  gate {x:8.2f} {y:8.2f} z {z:.2f}, {road.distance(x, y):.2f} m from the lanes")
    for kinds, x, y, yaw, bottom, seen in placed:
        z = height(x, y)
        for k, t in sign(kinds, x, y, z, yaw, bottom).items():
            parts[k] += t
        col.append(np.array(box((x, y, z + 1.0), (POST, POST, 2.2))))
        print(f"  sign {'+'.join(kinds):18s} {x:8.2f} {y:8.2f} z {z:.2f} heading {np.degrees(yaw):6.1f}{'  seen in the PCD' if seen else ''}")

    def write(path, groups, mtl=None):
        """OBJ with shared vertices and flat normals."""
        v, vn, faces, count = {}, {}, [], 0
        for k, T in groups:
            faces.append(f"usemtl {k}\n" if mtl else "")
            for t in np.round(T, 3) + 0.0:
                m = np.cross(t[1] - t[0], t[2] - t[0])
                if np.linalg.norm(m) < 1e-7:
                    continue
                j = vn.setdefault(tuple(np.round(m / np.linalg.norm(m), 3) + 0.0), len(vn) + 1)
                faces.append("f " + " ".join(f"{v.setdefault(tuple(q), len(v) + 1)}//{j}" for q in t) + "\n")
                count += 1
        with open(path, "w") as f:
            f.write("# generated by generate_gates_signs.py (map frame, metres)\n" + (f"mtllib {mtl}\n" if mtl else "") + "o gates_signs\n")
            f.write("".join("v %g %g %g\n" % q for q in v) + "".join("vn %g %g %g\n" % q for q in vn) + "".join(faces))
        return count
    mesh = os.path.join(args.out_dir, "meshes")
    os.makedirs(mesh, exist_ok=True)
    nt = write(os.path.join(mesh, "gates_signs.obj"), [(k, np.concatenate(v)) for k, v in parts.items() if v], "gates_signs.mtl")
    nc = write(os.path.join(mesh, "collision.obj"), [("c", np.concatenate(col))])
    with open(os.path.join(mesh, "gates_signs.mtl"), "w") as f:
        for k, (r, g, b) in COLOURS.items():
            f.write(f"newmtl {k}\nKa {r} {g} {b}\nKd {r} {g} {b}\nKs 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n")
    uri = "<geometry><mesh><uri>model://campus_gyor_gates_signs/meshes/%s.obj</uri></mesh></geometry>"
    with open(os.path.join(args.out_dir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_gates_signs.py - do not edit by hand. -->
<sdf version="1.9">
  <model name="campus_gyor_gates_signs">
    <static>true</static>
    <link name="link">
      <visual name="visual">{uri % "gates_signs"}</visual>
      <collision name="collision">{uri % "collision"}</collision>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(args.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_gates_signs</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Open barriers and road signs of the campus.</description>
</model>
""")
    print(f"{len(GATES)} gates, {len(placed)} signs ({sum(q[5] for q in placed)} at signs seen in the PCD): {nt} triangles, "
          f"{os.path.getsize(os.path.join(mesh, 'gates_signs.obj')) / 1e6:.2f} MB, collision {nc}")


if __name__ == "__main__":
    main()
