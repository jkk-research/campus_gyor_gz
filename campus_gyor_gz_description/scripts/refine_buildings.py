#!/usr/bin/env python3
"""Buildings from data/buildings.json: lighter facades, looks after Street View, shapes after the lidar.

generate_buildings.py needs the simulator's data.js and the full point cloud. This
step needs neither: its input is the small table of outlines, heights and colours
(data/buildings.json), its settings are LOOKS / DEFAULTS / HEIGHTS below, its output
is models/campus_gyor_buildings/meshes (visual and collision).

  refine_buildings.py             # write the meshes
  refine_buildings.py --import    # data/buildings.json anew from the meshes of generate_buildings.py

Low poly: one quad per window, one quad per ribbon and wall, nothing on walls that
stand against another building, shared vertices, no textures.
The looks (colours, storeys, ground floors) were set by eye from Street View; the
shapes that differ from the outline (parking deck, sports hall, terraces of the
dormitories, heights) are measured in pointcloud_map_2026_07_20.pcd.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sp2_facades import hexrgb  # noqa: E402

ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "models", "campus_gyor_buildings")
MESHES = os.path.join(MODEL, "meshes")
DATA = os.path.join(ROOT, "data", "buildings.json")

GLASS, DARK = "#44505d", "#33383f"
# pattern of a facade style: bay and storey [m], window width, height and sill [m]
# (w = 0: one ribbon over the whole wall)
DEFAULTS = {
    "house": dict(bay=3.6, storey=3.0, w=1.15, h=1.35, sill=0.95),
    "block": dict(bay=3.3, storey=3.1, w=1.5, h=1.5, sill=0.9),
    "panel": dict(bay=3.3, storey=2.8, w=1.7, h=1.4, sill=0.9),
    "ribbon": dict(bay=6.0, storey=3.3, w=0, h=1.45, sill=1.0),
    "modern": dict(bay=4.0, storey=3.7, w=3.2, h=2.5, sill=0.7),
    "hall": dict(bay=6.0, storey=6.0, w=0, h=0.85, sill=4.6),
    "mesh": dict(bay=4.0, storey=4.2, w=3.6, h=3.0, sill=0.6),
    "church": dict(bay=5.0, storey=9.0, w=1.25, h=5.0, sill=2.0),
}
# index (fit_report.csv) -> what differs. base: ground floor (colour, height, glass colour or None)
LOOKS = {
    # campus
    3027: dict(wall="#cf4f2c", bay=1.9, storey=4.1, w=1.0, h=2.7, sill=1.0, glass="#4a5560"),
    3032: dict(wall="#e6e5e0"),
    4063: dict(wall="#e2e0da"),
    3025: dict(wall="#a9abaa", storey=4.0, w=0, h=2.2, sill=1.2, glass="#4b5f74", plain=[(0.08, -1.0), (1.0, 0.08)]),
    2464: dict(wall="#e3e3e0", w=2.2, h=1.6),
    4022: dict(wall="#d9d3bf", storey=3.0, h=1.6, sill=0.7, glass="#474e5c", base=("#8d9092", 5.2, GLASS)),
    4026: dict(wall="#d9d7d0", roof="#8f9090", plain=[(0.995, 0.1), (0.14, -0.99)]),
    4025: dict(wall="#a19b8a", roof="#8a8a88", plain=[(0.995, 0.1), (0.14, -0.99), (0.08, -1.0)]),
    3029: dict(wall="#8f959a", roof="#7d8082", storey=99),
    4014: dict(wall="#c3c5c6", storey=2.8, h=1.3, base=("#8f9294", 3.4, DARK)),
    4017: dict(wall="#c3c5c6", storey=2.8, h=1.3, base=("#8f9294", 3.4, DARK)),
    4021: dict(wall="#c3c5c6", storey=2.8, h=1.3, base=("#8f9294", 3.4, DARK)),
    4058: dict(wall="#dedcd6", roof="#75865a"),        # green roof (campus map)
    # Ronay Jacint utca, west side
    1929: dict(wall="#d5d3cc", bay=3.4, roof="#9a4f3c"),
    2042: dict(wall="#d9d0bd", bay=3.4, roof="#9a4f3c"),
    2044: dict(wall="#d8a47c", base=("#b9a68c", 3.0, DARK)),
    1930: dict(wall="#cfc7b4", base=("#a8a294", 3.0, DARK)),
    2052: dict(wall="#a69c8c", base=("#6f9469", 3.0, DARK)),
    2029: dict(wall="#a69c8c", base=("#6f9469", 3.0, DARK)),
    2031: dict(wall="#d6cfc6", base=("#cbb7b0", 3.2, "#3f6a50")),
    2038: dict(wall="#d5cbab", bay=3.0, h=1.7),
    2027: dict(wall="#d9ab55", base=("#a3463a", 3.4, GLASS), storey=3.6, h=1.8),
    # east side
    2461: dict(wall="#e4e1d8", w=1.4, plain=[(-0.94, -0.33), (-0.51, 0.86)]),        # Spar
    2460: dict(wall="#e4e1d8", base=("#4a4b4d", 3.2, DARK)),
    2433: dict(wall="#dcdcd8", base=("#6c6e70", 3.3, DARK)),
    2111: dict(wall="#d6c6a6", base=("#c0a87f", 3.4, DARK), roof="#93573f"),
    1937: dict(wall="#d3d1cb", base=("#8d8b88", 3.4, DARK), roof="#6f6a66"),
    1939: dict(wall="#d3d3cf", storey=3.4, h=1.7),
    2462: dict(wall="#dcd8cd"),
    # Hedervari ut, Kaloczy ter
    2524: dict(wall="#d9d6cc", base=("#c3a066", 3.2, "#5f93a8")),
    2773: dict(wall="#d3b27c", roof="#7a5a48"),
    2530: dict(wall="#dcbd84", roof="#5f5650"),
    2772: dict(wall="#d3b27c", roof="#7a5a48"),
    2050: dict(wall="#e5d7a8", roof="#b25a3c"),
    2036: dict(wall="#e8e2d2", roof="#8f5a45"),
    2035: dict(wall="#d9cfba", roof="#a0624a"),
    2039: dict(wall="#c9a861", base=("#a9a294", 1.6, None)),
    2047: dict(wall="#e0dfda", base=("#46494d", 3.0, "#d8d8d4")),
    2469: dict(wall="#e3e2de"),                       # Tesco Expressz
    2474: dict(wall="#e6dfc6", roof="#c4533a"),
    # Sziget
    1310: dict(wall="#d0c5ab", storey=3.3, base=("#b8ac92", 3.6, GLASS)),
    1308: dict(wall="#dadad6", base=("#6a6d70", 3.6, "#d0713f")),
    1309: dict(wall="#e0dcd2", base=("#54575b", 3.2, DARK), roof="#a5563f"),
    1289: dict(wall="#e2e1dc", w=2.2, h=2.0, sill=0.4),
    1177: dict(wall="#74767a", glass="#565a60"),
    1223: dict(wall="#d9d9d5", storey=5.0, w=0, h=1.0, sill=3.2),
    1196: dict(wall="#d9cfae", roof="#a7573e", storey=3.3, base=("#b7ad94", 1.4, None)),
    1188: dict(wall="#e4e5e4"),
}
# top of the walls [m, map frame] from the cloud, where the table had an estimate
HEIGHTS = {3027: 11.5, 1180: 11.5, 1929: 13.0, 2042: 13.0, 2461: 14.0, 2460: 2.0, 2469: 2.45, 2474: 2.9, 2462: 13.5, 2473: 13.5, 1223: 6.0, 4024: 7.2,
           3025: 12.6, 4022: 30.3, 4025: 5.55, 4026: 6.6}
# outlines corrected after the cloud: Management Campus (front line, 1 m off), post office, the concrete
# building west of the yard (1.7 m off), Uveges, corner tower of the laboratories, upper storeys of the
# Spar (they stand out over the pavement), house beside the Tesco
RINGS = {3025: [(25.24, 73.88), (26.49, 56.86), (79.01, 61.92), (77.59, 78.31)],
         2464: [(13.4, 12.6), (39.0, 15.2), (37.5, 29.4), (36.2, 29.3), (35.8, 33.9), (11.9, 31.3)],
         4026: [(-145.29, 37.63), (-149.7, 37.51), (-149.83, 41.42), (-169.04, 40.95), (-169.0, 37.14), (-173.31, 37.01),
                (-171.4, -2.6), (-141.4, -0.3)],
         4025: [(-163.3, -9.9), (-145.3, -8.6), (-146.2, -0.7), (-162.5, -2.0)],
         3029: [(-117.15, -2.8), (-115.6, -3.72), (-111.2, -3.2), (-111.9, 11.4), (-113.5, 11.3), (-117.0, 10.9), (-118.4, 9.65),
                (-117.9, 4.85), (-114.3, 5.0), (-114.1, 2.95), (-117.65, 2.25)],
         2461: [(120.4, -11.2), (135.3, -49.6), (153.0, -44.1), (135.4, -2.5)],
         2474: [(117.6, 123.0), (119.15, 112.85), (129.4, 114.9), (128.4, 125.1)]}
SPECIAL = {1314, 4024}

# parking deck (1314): open lower level, upper level at road height, open to the road in the south-west
DECK = dict(ring=[(-144.2, -166.6), (-141.6, -189.7), (-133.2, -195.3), (-121.7, -200.9), (-107.8, -206.9), (-92.1, -211.1),
                  (-96.6, -161.2), (-109.0, -161.9), (-121.5, -162.6), (-134.0, -164.4)],
            top=1.65, thick=0.5, foot=-1.5, parapet=2.4, rails=(0, 5, 6, 7, 8, 9),
            columns=[(-138, -172), (-128, -170), (-118, -170), (-108, -169), (-100, -168), (-137, -183), (-126, -184),
                     (-115, -184), (-103, -184), (-121, -195), (-109, -198), (-98, -200)])
# sports hall (4024): barrel roof between the south and the north edge, entrance block in front
HALL = dict(south=[(-187.6, 44.2), (-135.6, 49.5)], north=[(-194.0, 106.3), (-141.9, 111.0)], inset=1.8, spring=7.2, rise=9.6, n=8,
            block=[(-179.8, 107.6), (-156.0, 109.8), (-153.6, 126.4), (-181.9, 123.8)], block_top=9.4)
# stepped terraces at the west ends of the dormitories: north and south end of the wall, how far they stand out
TERRACES = [((-193.7, -94.7), (-192.8, -103.7)), ((-214.7, -58.5), (-213.8, -67.3)), ((-238.0, -22.0), (-237.0, -31.0))]
TERRACE = dict(z0=4.9, storey=2.8, h=1.25, out=(3.9, 3.9, 3.9, 2.4, 1.0))
# Management Campus (3025), south front, along the line p -> q in front of the glass: louvres between steel fins
CAMPUS = dict(p=(26.27, 55.80), q=(79.15, 60.82), bays=18, depth=1.05, louvre=(0.2, 11.5, 0.5, 0.17), foot=-2.6, top=12.6,
              stone=(4, 9), sign=(43.3, 45.8, 8.8, 11.9), penthouse=(1.0, 42.0, 4.5, 14.0, 14.5))
SOLAR = dict(corners=[(-122.3, 106.5), (-57.2, 113.0), (-112.6, 14.5)], z=5.16)
FRAMES = [("#c8a13a", 6.0, 13.0, 3), ("#b03434", 22.0, 33.0, 5)]    # coloured frames on the west wall of 4022
# ... and on the parts of its east wall south and north of the blue tower: colour, y from, y to, storey
FRAMES_EAST = [("#d9a63a", -12.5, -2.0, 4), ("#3f8f4c", 12.0, 21.5, 7), ("#b83a34", 6.5, 10.0, 2),
               ("#b83a34", 51.0, 60.0, 7), ("#d9a63a", 82.5, 90.5, 5), ("#3f8f4c", 69.0, 78.5, 3)]
TOWER = dict(ring=[(-217.4, 27.7), (-207.68, 28.68), (-210.17, 48.95), (-219.9, 48.0)], top=33.1)
# concrete building (4026): passage under its upper storey, windows along the east wall between s0 and s1 (from the south-east corner)
PASSAGE = dict(cut=[(-142.38, 9.2), (-143.86, 23.7), (-148.7, 23.25), (-147.25, 8.8)], z=1.15)
YARD_WALL = dict(concrete=9.6, windows=(10.0, 37.2, 3.0, 4.75), bay=1.95)
# glass pavilion in front of Uveges: walls, roof edge
PAVILION = dict(ring=[(-163.9, -12.2), (-145.75, -10.4), (-145.35, -8.6), (-163.3, -9.9)], glass=(-0.1, 4.2), top=4.95, out=0.45)

# Spar (2461): shop under the upper storeys. ground: outline of the shop; west and north wall: openings (from, to) along
# the wall, their panels and windows; columns: distance from the north-east corner; sign: panel with the name
SPAR = dict(ground=[(123.4, -13.6), (135.5, -49.6), (152.8, -44.1), (138.4, -7.0)], floor=0.9, z=1.7, storey=3.0, h=2.3,
            west=(0.7, 29.9), panels=[(2.9, 4.1), (6.9, 8.8), (11.6, 13.4), (15.4, 16.6), (18.6, 19.5), (21.0, 22.0), (24.6, 26.0)],
            west_windows=(32.3, 37.6), north=(0.9, 7.4), north_windows=(10.7, 13.3), columns=(2.0, 5.2, 8.5, 11.8, 15.0),
            red="#f0262f", green="#22a552")
# Tesco Expressz (2469): shop front between p and q, blue band with the name, canopy over the entrance, higher part of the hall
TESCO = dict(p=(107.93, 145.89), q=(114.7, 124.88), band=(1.1, 2.45), blue="#1f68de", canopy=(15.3, 22.0), out=1.7, posts=(15.6, 18.3, 21.7),
             terrace=-2.05, upper=[(118.2, 161.2), (121.9, 150.1), (130.9, 153.1), (127.2, 164.2)], top=5.95)
# house beside it (2474): height of the ridge and its distance from the west wall; gable over the west wall
HOUSE = dict(ridge=7.7, mid=4.9, gable=(0.2, 4.6), peak=6.5, annex=(6.0, 1.9))
# block letters: strokes (x0, x1, y0, y1[, shift of the lower edge]) in a cell of 3 x 5
FONT = {"S": [(0, 3, 4, 5), (0, 1, 3, 4), (0, 3, 2, 3), (2, 3, 1, 2), (0, 3, 0, 1)], "P": [(0, 1, 0, 5), (1, 3, 4, 5), (2, 3, 3, 4), (1, 3, 2, 3)],
        "A": [(0, 1, 0, 5), (2, 3, 0, 5), (1, 2, 4, 5), (1, 2, 2, 3)], "R": [(0, 1, 0, 5), (1, 3, 4, 5), (2, 3, 3, 4), (1, 3, 2, 3), (1, 2, 0, 2, 1.2)],
        "T": [(0, 3, 4, 5), (1, 2, 0, 4)], "E": [(0, 1, 0, 5), (1, 3, 4, 5), (1, 3, 2, 3), (1, 3, 0, 1)],
        "C": [(0, 1, 0, 5), (1, 3, 4, 5), (1, 3, 0, 1)], "O": [(0, 1, 0, 5), (2, 3, 0, 5), (1, 2, 4, 5), (1, 2, 0, 1)]}


def read(path):
    V, F, cur = [], [], None
    for line in open(path):
        if line.startswith("v "):
            V.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("usemtl"):
            cur = line.split()[1]
        elif line.startswith("f "):
            F.append((cur, [int(t.split("/")[0]) - 1 for t in line.split()[1:4]]))
    return np.array(V), F


def inside(R, X):
    """Points X (n,2) in the ring R (open or closed)."""
    R = np.asarray(R, float)
    a, b = R, np.roll(R, -1, axis=0)
    x, y = np.asarray(X, float).reshape(-1, 2).T
    c = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(a, b):
        if ay != by:
            c ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return c


def extract():
    """Meshes of generate_buildings.py -> data/buildings.json."""
    V, F = read(os.path.join(MESHES, "buildings_collision.obj"))
    if F[0][0] is None:
        raise SystemExit("these meshes are already refined: run generate_buildings.py first")
    rows = list(csv.DictReader(open(os.path.join(MODEL, "fit_report.csv"))))
    P = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    B, cur, i, rest = [], None, 0, []
    T = [(m, V[f]) for m, f in F]
    while i < len(T):
        m, A = T[i]
        if m.startswith("wall") and i + 1 < len(T) and A[0][2] == A[1][2] and np.allclose(T[i + 1][1][0], A[0]):
            a, b = A[0], A[1]
            if cur is None or cur["m"] != m or not np.allclose(cur["ring"][-1], a[:2]):
                cur = dict(m=m, ring=[a[:2]], z0=a[2], z1=A[2][2])
                B.append(cur)
            cur["ring"].append(b[:2])
            if np.allclose(cur["ring"][0], b[:2]):
                cur["ring"].pop()
                cur = None
            i += 2
        else:
            rest.append((m, A))
            i += 1
    church = [k for k, r in enumerate(rows) if r["index"] == "1933"][0]
    out, raw = [], []
    for b in B:
        R = np.array(b["ring"])
        w = R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]
        c = ((R + np.roll(R, -1, axis=0)) * w[:, None]).sum(0) / (3 * w.sum())
        k = int(np.argmin(np.hypot(*(P - c).T)))
        if np.hypot(*(P[church] - c)) < 14 and rows[k]["index"] in ("1933",):
            continue
        r = rows[k]
        e = dict(i=int(r["index"]), fs=r["fs"], ring=[round(float(v), 2) for v in R.ravel()], z0=round(b["z0"], 2), z1=round(b["z1"], 2),
                 wall=b["m"][5:])
        roof = [(m, t) for m, t in rest if m.startswith("roof") and inside(R, t[:, :2].mean(0))[0]]
        if roof:
            e["roof"] = roof[0][0][5:]
            e["top"] = round(max(t[:, 2].max() for _, t in roof), 2)
        if roof and e["top"] > e["z1"] + 0.2:
            q = {tuple(np.round(t[0][:2], 3)): t[2][:2] for _, t in roof if abs(t[0][2] - t[1][2]) < 1e-6 and abs(t[0][2] - b["z1"]) < 0.01}
            q = [q.get(tuple(np.round(p, 3))) for p in np.roll(R, 1, axis=0)]
            q = q[1:] + q[:1]
            if all(v is not None for v in q):   # upper ring: the point above the end of each eave
                q = np.array(q)
                e["inset"] = [round(float(v), 2) for v in np.roll(q, 1, axis=0).ravel()]
        floor = [t for m, t in rest if m.startswith("roof") and np.ptp(t[:, 2]) < 1e-6 and abs(t[0][2] - b["z0"]) < 1e-3
                 and inside(R, t[:, :2].mean(0))[0]]
        if floor:
            e["under"] = 1
        out.append(e)
    V, F = read(os.path.join(MESHES, "buildings.obj"))
    for m, f in F:                      # the church with its tower stays as it is
        c = V[f].mean(0)
        if np.hypot(*(c[:2] - P[church])) < 22 and not any(inside(np.array(e["ring"]).reshape(-1, 2), c[:2])[0] for e in out):
            raw.append([m] + [round(float(v), 2) for v in V[f].ravel()])
    with open(DATA, "w") as f:
        f.write('{"buildings": [\n' + ",\n".join(json.dumps(e, separators=(",", ":")) for e in out)
                + '\n],\n"church": [\n' + ",\n".join(json.dumps(e, separators=(",", ":")) for e in raw) + "\n]}\n")
    print(f"wrote {DATA}: {len(out)} parts, church {len(raw)} triangles, "
          f"{sum('inset' in e for e in out)} pitched roofs")


def cap(R, z):
    """Ear clipping of a ccw ring -> triangles facing up."""
    R = [tuple(p) for p in R]
    idx, out = list(range(len(R))), []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])  # noqa: E731
    while len(idx) > 3:
        best = None
        for k in range(len(idx)):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = R[i], R[j], R[l]
            s = cr(a, b, c)
            if s < -1e-9:
                continue
            if any(cr(a, b, R[m]) > 1e-9 and cr(b, c, R[m]) > 1e-9 and cr(c, a, R[m]) > 1e-9 for m in idx if m not in (i, j, l)):
                continue
            d = np.hypot(a[0] - c[0], a[1] - c[1])
            if best is None or d < best[0]:
                best = d, k, (i, j, l), s
        if best is None:
            break
        _, k, t, s = best
        if s > 1e-9:
            out.append(t)
        idx.pop(k)
    if len(idx) == 3:
        out.append(tuple(idx))
    return [[(*R[i], z) for i in t] for t in out]


class Mesh:
    def __init__(self):
        self.g = {}

    def add(self, colour, tris):
        c = hexrgb(colour) if isinstance(colour, str) else colour
        q = tuple(int(round(min(max(v, 0), 1) * 255)) for v in c)
        self.g.setdefault("c_%02x%02x%02x" % q, []).extend(tris)

    def quad(self, colour, a, b, c, d):
        self.add(colour, [[a, b, c], [a, c, d]])

    def wall(self, colour, a, b, z0, z1, off=0.0):
        """Vertical quad, outside on the right of a -> b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        e = (b - a) / np.hypot(*(b - a))
        o = np.array([e[1], -e[0]]) * off
        a, b = a + o, b + o
        self.quad(colour, (*a, z0), (*b, z0), (*b, z1), (*a, z1))

    def prism(self, colour, R, z0, z1, under=False):
        R = ccw(R)
        for a, b in zip(R, np.roll(R, -1, axis=0)):
            self.wall(colour, a, b, z0, z1)
        self.add(colour, cap(R, z1))
        if under:
            self.add(colour, [t[::-1] for t in cap(R, z0)])

    def write(self, name, colours=True, folder=MESHES, script="refine_buildings.py", part="buildings"):
        head = f"# generated by {script} (map frame, metres)\n"
        v, n, body = {}, {}, []
        nt = 0
        for k in sorted(self.g):
            if colours:
                body.append(f"usemtl {k}\n")
            for t in self.g[k]:
                t = np.round(np.asarray(t, float), 2)
                m = np.cross(t[1] - t[0], t[2] - t[0])
                L = np.linalg.norm(m)
                if L < 1e-5:
                    continue
                ni = n.setdefault(tuple(np.round(m / L, 3) + 0.0), len(n) + 1)
                body.append("f " + " ".join(f"{v.setdefault(tuple(p), len(v) + 1)}//{ni}" for p in t) + "\n")
                nt += 1
        with open(os.path.join(folder, name + ".obj"), "w") as f:
            f.write(head + (f"mtllib {name}.mtl\n" if colours else "") + f"o {part}\n")
            f.write("".join("v %.2f %.2f %.2f\n" % p for p in v) + "".join("vn %g %g %g\n" % p for p in n) + "".join(body))
        mtl = os.path.join(folder, name + ".mtl")
        if colours:
            with open(mtl, "w") as f:
                for k in sorted(self.g):
                    c = "%.3f %.3f %.3f" % tuple(int(k[i:i + 2], 16) / 255 for i in (2, 4, 6))
                    f.write(f"newmtl {k}\nKa {c}\nKd {c}\nKs 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n")
        elif os.path.exists(mtl):
            os.remove(mtl)
        return nt, os.path.getsize(os.path.join(folder, name + ".obj")) / 1e6


def ccw(R):
    R = np.asarray(R, float)
    return R if (R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]).sum() > 0 else R[::-1]


def hip(R, z0, z1):
    """Hip roof with a ridge over a nearly rectangular ring -> triangles; None for other shapes."""
    area = 0.5 * (R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]).sum()
    best = None
    for d in np.roll(R, -1, axis=0) - R:
        L = np.hypot(*d)
        if L < 1:
            continue
        u = d / L
        v = np.array([-u[1], u[0]])
        a, b = R @ u, R @ v
        s = np.ptp(a) * np.ptp(b)
        if best is None or s < best[0]:
            best = s, u, v, a.min(), a.max(), b.min(), b.max()
    s, u, v, a0, a1, b0, b1 = best
    if area < 0.8 * s:
        return None
    if a1 - a0 < b1 - b0:
        u, v, a0, a1, b0, b1 = v, -u, b0, b1, -a1, -a0
    w = (b1 - b0) / 2
    at = lambda x, y, z: (*(u * x + v * y), z)  # noqa: E731
    p, q = at(min(a0 + w * 0.8, (a0 + a1) / 2), b0 + w, z1), at(max(a1 - w * 0.8, (a0 + a1) / 2), b0 + w, z1)
    A, B_, C_, D_ = at(a0, b0, z0), at(a1, b0, z0), at(a1, b1, z0), at(a0, b1, z0)
    return [[A, B_, q], [A, q, p], [B_, C_, q], [C_, D_, p], [C_, p, q], [D_, A, p]]


def short(c):
    return tuple(int(v) / 15 for v in c.split("_"))


def facade(M, R, look, wall, z, z1, hidden):
    """Windows of all walls of a ring; z: ground outside, hidden(points, z): behind another building."""
    glass = look.get("glass", GLASS)
    base = look.get("base")
    zb = z + (base[1] if base else 0.0)
    for a, b in zip(R, np.roll(R, -1, axis=0)):
        L = float(np.hypot(*(b - a)))
        if L < 1.0:
            continue
        e = (b - a) / L
        o = np.array([e[1], -e[0]])
        if any(o @ d > 0.95 for d in look.get("plain", ())):
            continue
        free = lambda t, h: ~hidden(a + e * np.atleast_1d(t)[:, None] + o * 0.5, h)  # noqa: E731
        if base and base[1] > 0 and free([L * 0.2, L / 2, L * 0.8], z + 1).any():
            M.wall(base[0], a, b, z - 0.4, zb, 0.03)
            if base[2] and L > 4:
                n = max(1, int(L / 5.0))
                for j in range(n):
                    c = (j + 0.5) * L / n
                    if free(c, z + 1)[0]:
                        w = min(1.9, L / n * 0.4)
                        M.wall(base[2], a + e * (c - w), a + e * (c + w), z + 0.4, zb - 0.5, 0.06)
        for k in range(int((z1 - zb - 0.25) / look["storey"])):
            z0 = zb + k * look["storey"] + look["sill"]
            zt = min(z0 + look["h"], z1 - 0.15)
            if look["w"] == 0:
                if L < 2.5:
                    continue
                t = np.linspace(0.5, L - 0.5, max(2, int(L / 2)))
                f = np.r_[False, free(t, z0), False]
                s, q = np.flatnonzero(f[1:] & ~f[:-1]), np.flatnonzero(f[:-1] & ~f[1:]) - 1
                for i, j in zip(s, q):
                    lo, hi = max(t[i] - 0.1, 0.4), min(t[j] + 0.1, L - 0.4)
                    if hi - lo > 1.5:
                        M.wall(glass, a + e * lo, a + e * hi, z0, zt, 0.04)
                continue
            n = int(round(L / look["bay"]))
            if n < 1 or L < look["w"] + 0.6:
                continue
            c = (np.arange(n) + 0.5) * L / n
            for t in c[free(c, z0)]:
                M.wall(glass, a + e * (t - look["w"] / 2), a + e * (t + look["w"] / 2), z0, zt, 0.04)


def deck(meshes):
    R = np.array(DECK["ring"])
    top, z0 = DECK["top"], DECK["top"] - DECK["thick"]
    for M in meshes:
        M.prism("#a9a8a4", R, z0, top, under=True)
        for i in DECK["rails"]:         # concrete parapet and the rail on it (outside and inside)
            a, b = R[i], R[(i + 1) % len(R)]
            for p, q in ((a, b), (b, a)):
                M.wall("#b9b7b0", p, q, top, top + 0.45)
                M.wall("#6f8f72", p, q, top + 0.8, top + 0.95)
        for x, y in DECK["columns"]:
            c = [(x - .25, y - .25), (x + .25, y - .25), (x + .25, y + .25), (x - .25, y + .25)]
            for p, q in zip(c, c[1:] + c[:1]):
                M.wall("#9d9c98", p, q, DECK["foot"], z0)


def hall(M, C, wall):
    """Barrel roof and entrance block of the sports hall (4024)."""
    ang = np.linspace(np.pi, 0, HALL["n"] + 1)

    def arc(e):
        a, b = np.array(e[0]), np.array(e[1])
        L = np.hypot(*(b - a))
        u, r = (b - a) / L, L / 2 - HALL["inset"]
        return [(*(a + u * (L / 2 + r * np.cos(t))), HALL["spring"] + HALL["rise"] * np.sin(t)) for t in ang]
    S, N = arc(HALL["south"]), arc(HALL["north"])
    for m in (M, C):
        for i in range(HALL["n"]):
            m.quad("#dfe2e3", S[i], S[i + 1], N[i + 1], N[i])
            for A, sg in ((S, 1), (N, -1)):
                mid = (*((np.array(A[0]) + A[-1]) / 2)[:2], HALL["spring"])
                m.add(wall, [[mid, A[i + 1], A[i]][::sg]])
        m.prism(wall, HALL["block"], -1.9, HALL["block_top"])


def campus(M, C):
    """South front of the Management Campus: glass behind louvres, fins, bank, name, sign; flat quads only."""
    Q = CAMPUS
    p, q = np.array(Q["p"]), np.array(Q["q"])
    L = np.hypot(*(q - p))
    e = (q - p) / L
    o = np.array([e[1], -e[0]])
    bay, D, foot, top = L / Q["bays"], Q["depth"], Q["foot"], Q["top"]
    z0, z1, pitch, slat = Q["louvre"]

    def panel(colour, s0, s1, a, b, d, m=(M,)):
        """Quad between s0 and s1, heights a and b, d in front of the louvre line."""
        for x in m:
            x.wall(colour, p + e * s0 + o * d, p + e * s1 + o * d, a, b)
    # behind the louvres: light wall with two rows of windows
    panel("#a7a497", 0, L, z0 - 0.2, top - 1, -D + 0.03)
    for z in (3.0, 7.1):
        panel("#59636d", 0.4, L - 0.4, z - 0.55, z + 1.75, -D + 0.05)
        for i in range(Q["bays"]):
            panel("#2f3338", (i + 0.3) * bay, (i + 0.7) * bay, z - 0.2, z + 1.2, -D + 0.07)
    for z in np.arange(z0, z1, pitch):
        panel("#6a6e71", 0.1, L - 0.1, z, z + slat, -0.12)
    for i in range(1, Q["bays"]):           # fins: front and both sides
        a, b = p + e * (i * bay - 0.07), p + e * (i * bay + 0.07)
        M.wall("#c9ccce", a, b, z0 - 0.4, top - 1)
        M.wall("#c9ccce", a - o * 0.35, a, z0 - 0.4, top - 1)
        M.wall("#c9ccce", b, b - o * 0.35, z0 - 0.4, top - 1)
    # frame: roof edge and both ends
    a, b = p - e * 0.3, q + e * 0.3
    back = -o * (D + 0.3)
    for m in (M, C):
        m.prism("#c4c6c7", [a + o * 0.4, b + o * 0.4, b + back, a + back], top - 1.0, top, under=True)
        for c in (a, b - e * 0.35):
            m.prism("#c4c6c7", [c, c + e * 0.35, c + e * 0.35 + back, c + back], foot, top - 1.0)
    # ground floor: bank, stone wall with the name, glass
    s0, s1 = (k * bay for k in Q["stone"])
    d = -D + 0.05
    panel("#c9cfa2", 0, s0, foot, z0, d)
    for i in range(5):
        panel("#e4e6e2", max(i * s0 / 4 - 0.05, 0), i * s0 / 4 + 0.05, foot, -0.4, d + 0.02)
    panel("#3f9a3c", 0, s0, -0.4, -0.15, d + 0.03)
    panel("#3f9a3c", 0.62 * s0, 0.86 * s0, -0.45, 0.1, d + 0.05)
    panel("#ffffff", 0.66 * s0, 0.82 * s0, -0.27, -0.08, d + 0.07)
    panel("#bdbcb8", s0, s1, foot, z0, d)
    for k, (u0, u1, z, h) in enumerate(((0.52, 0.93, -0.42, 0.3), (0.52, 0.87, -0.8, 0.2), (0.52, 0.8, -1.12, 0.08), (0.52, 0.78, -1.32, 0.08))):
        panel("#33363c" if k < 2 else "#f2f2f0", s0 + u0 * (s1 - s0), s0 + u1 * (s1 - s0), z, z + h, d + 0.02)
    panel("#2c343c", s1, L, foot, z0, d)
    for i in range(2 * (Q["bays"] - Q["stone"][1])):
        s = s1 + i * bay / 2
        panel("#8a9094", s, s + 0.08, foot, z0, d + 0.02)
    panel("#3566d6", L - 5.2, L - 1.8, -0.35, 0.0, d + 0.04)
    # university sign in front of the louvres
    a, b, u, v = Q["sign"]
    panel("#f2f2f0", a - 0.08, b + 0.08, u - 0.08, v + 0.08, 0.10)
    panel("#1f2a44", a, b, u, v, 0.12)
    for x0, x1, y0, y1 in ((.2, .6, .5, .54), (.2, .6, .58, .62), (.2, .5, .66, .7), (.7, .82, .5, .92), (.2, .75, .3, .38), (.2, .62, .17, .25)):
        panel("#f2f2f0", a + x0 * (b - a), a + x1 * (b - a), u + y0 * (v - u), u + y1 * (v - u), 0.14)
    # east end: one tall window
    r = ccw(np.array(RINGS[3025]))
    i = int(np.argmax([(np.roll(r, -1, axis=0)[k] - r[k])[1] for k in range(4)]))
    a, b = r[i], r[(i + 1) % 4]
    M.wall("#3b5273", a + (b - a) * 0.4, a + (b - a) * 0.52, 2.0, 10.0, 0.05)
    # upper storey, set back
    s0, s1, d0, d1, z = Q["penthouse"]
    for m in (M, C):
        m.prism("#b4b6b6", [p + e * s0 - o * d0, p + e * s1 - o * d0, p + e * s1 - o * d1, p + e * s0 - o * d1], top, z)


def uveges(M, C, b):
    """Concrete building with the passage (4026), glass pavilion of Uveges: east and south side after photos."""
    R = b["R"]
    k = int(np.argmin(np.hypot(*(R - [-141.4, -0.3]).T)))
    a, n = R[k], R[(k + 1) % len(R)]            # east wall, northwards
    e = (n - a) / np.hypot(*(n - a))
    zc, z1, z0 = PASSAGE["z"], b["z1"], b["z0"]
    q = np.array(PASSAGE["cut"])
    foot = np.array([*R[:k + 1], *q[[0, 3, 2, 1]], *R[k + 1:]])
    roof = hexrgb(LOOKS[4026]["roof"])
    wall, concrete, white = LOOKS[4026]["wall"], "#a19b8a", "#efeeea"
    for m in (M, C):
        for p, r, lo in [(p, r, zc) for p, r in zip(R, np.roll(R, -1, axis=0))]:
            m.wall(wall, p, r, lo, z1)
        for p, r in zip(foot, np.roll(foot, -1, axis=0)):
            if np.allclose(p, q[0]) or not np.allclose(r, q[1]):
                m.wall("#6b6a66" if any(np.allclose(p, x) for x in q[[0, 3, 2]]) else wall, p, r, z0, zc)
        m.add(roof, cap(R, z1))
        m.add("#8a8984", [t[::-1] for t in cap(q, zc)])
    M.wall(concrete, a, a + e * YARD_WALL["concrete"], z0, z1 + 0.02, 0.03)
    s = R[k - 1]                                # south wall
    M.wall(concrete, s, a, z0, z1 + 0.02, 0.03)
    for t in (3.2, 6.4):                        # joints of the formwork
        M.wall("#7f7a6c", a + e * t, a + e * (t + 0.06), -1.9, z1, 0.05)
    M.wall("#4c5054", a + e * 5.3, a + e * 5.5, -1.9, z1 - 0.3, 0.09)      # drain
    s0, s1, lo, hi = YARD_WALL["windows"]
    M.wall("#3a4148", a + e * s0, a + e * s1, lo, hi, 0.04)
    for t in np.linspace(s0, s1, int((s1 - s0) / YARD_WALL["bay"]) + 1):
        M.wall(white, a + e * (t - 0.07), a + e * (t + 0.07), lo, hi, 0.07)
    # pavilion: glass, posts, blue roof edge
    P = ccw(np.array(PAVILION["ring"]))
    g0, g1 = PAVILION["glass"]
    for m in (M, C):
        m.wall("#4d5a62", P[0], P[1], g0, g1)
        m.wall("#4d5a62", P[1], P[2], g0, g1)
        o = PAVILION["out"]
        u = (P[1] - P[0]) / np.hypot(*(P[1] - P[0]))
        v = np.array([u[1], -u[0]]) * o
        m.prism("#2f4d78", [P[0] + v - u * o, P[1] + v + u * o, P[2] + u * o, P[3] - u * o], g1, PAVILION["top"], under=True)
    for p, r, c in ((P[0], P[1], 10), (P[1], P[2], 1)):
        u = (r - p) / np.hypot(*(r - p))
        for t in np.linspace(0.05, np.hypot(*(r - p)) - 0.05, c + 1):
            M.wall("#b9bec0", p + u * (t - 0.05), p + u * (t + 0.05), g0, g1, 0.03)
    # door in the concrete wall behind the low walls
    p, r = np.array([-145.3, -8.6]), np.array([-146.2, -0.7])
    u = (r - p) / np.hypot(*(r - p))
    M.wall("#2f3a36", p + u * 5.6, p + u * 6.7, 0.4, 3.3, 0.04)
    M.wall("#4c5054", p + u * 3.3, p + u * 3.5, 0.4, 5.3, 0.06)


def dormitory(M, C, b):
    """Blue tower and coloured frames on the east side of 4022."""
    T = ccw(np.array(TOWER["ring"]))
    top = TOWER["top"]
    for m in (M, C):
        m.prism("#33415f", T, b["z1"] - 0.1, top)
    for p, r in zip(T[:3], T[1:]):
        M.wall("#33415f", p, r, b["z0"], b["z1"], 0.08)
    p, r = T[1], T[2]                           # glass strip of the staircase, storeys in front of it
    u = (r - p) / np.hypot(*(r - p))
    M.wall("#5a6c86", p + u * 0.8, p + u * 8.5, 5.0, top - 1.0, 0.12)
    for z in np.arange(7.6, top - 1.5, 3.0):
        M.wall("#33415f", p + u * 0.8, p + u * 8.5, z, z + 0.7, 0.15)
    u = (T[1] - T[0]) / np.hypot(*(T[1] - T[0]))
    M.wall("#5a6c86", T[0] + u * 5.2, T[0] + u * 6.0, 14.0, top - 4.0, 0.12)
    R = b["R"]
    for col, y0, y1, st in FRAMES_EAST:
        for p, r in zip(R, np.roll(R, -1, axis=0)):
            if r[1] - p[1] > 40 and p[1] < y0 and r[1] > y1:
                at = lambda y: p + (r - p) * (y - p[1]) / (r[1] - p[1])  # noqa: B023,E731
                z0 = b["ground"] + 5.2 + (st - 1) * 3.0 + 0.1
                z1 = z0 + 2.8
                for a, c, lo, hi in ((y0, y1, z0, z0 + .65), (y0, y1, z1 - .65, z1), (y0, y0 + .8, z0, z1), (y1 - .8, y1, z0, z1)):
                    M.wall(col, at(a), at(c), lo, hi, 0.12)


def along(a, b):
    """Point at the distance t along a -> b and d outside of it (outside on the right)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    e = (b - a) / np.hypot(*(b - a))
    return lambda t, d=0.0: a + e * t + np.array([e[1], -e[0]]) * d


def text(M, colour, word, at, s, z, h, off):
    """Block letters of height h from s on, 'at' as from along(); returns the end."""
    u = h / 5
    for ch in word:
        for x0, x1, y0, y1, *k in FONT[ch]:
            k = k[0] if k else 0.0
            M.quad(colour, *((*at(s + x * u, off), z + y * u) for x, y in ((x0 + k, y0), (x1 + k, y0), (x1, y1), (x0, y1))))
        s += 4 * u
    return s - u


def spar(M, C, b, wall):
    """Upper storeys over the pavement, glass shop with red portals and signs, columns."""
    Q, R, G, zf, foot = SPAR, b["R"], ccw(np.array(SPAR["ground"])), SPAR["floor"], b["z0"]
    for m in (M, C):
        m.prism(wall, R, zf, b["z1"], under=True)
        for p, q in zip(G, np.roll(G, -1, axis=0)):
            m.wall("#3a4148", p, q, foot, zf)
    corner = lambda P, x, y: int(np.argmin(np.hypot(*(P - [x, y]).T)))  # noqa: E731
    i, j = corner(R, 120.4, -11.2), corner(G, 123.4, -13.6)
    west, north = along(R[i], R[(i + 1) % 4]), along(R[i - 1], R[i])
    gw, gn = along(G[j], G[(j + 1) % 4]), along(G[j - 1], G[j])
    z0, z1, white = Q["z"], Q["z"] + 3 * Q["storey"] + Q["h"], "#dedbd2"
    bands = [(z0 + k * Q["storey"] + Q["h"], z0 + (k + 1) * Q["storey"]) for k in range(3)]
    for at, (s0, s1) in ((west, Q["west"]), (north, Q["north"])):      # one dark field, storeys in front of it
        M.wall("#4c545c", at(s0), at(s1), z0, z1, 0.04)
        for lo, hi in bands:
            M.wall(white, at(s0), at(s1), lo, hi, 0.10)
        r1 = Q["panels"][0][0] if at is west else s1
        for k in range(4):                                             # glass rails of the balconies
            M.wall("#8fa3b3", at(s0), at(r1), z0 + k * Q["storey"], z0 + k * Q["storey"] + 0.9, 0.08)
    for s0, s1 in Q["panels"]:
        M.wall("#dfae8c", west(s0), west(s1), z0, z1, 0.07)
    for at, ts in ((west, Q["west_windows"]), (north, Q["north_windows"])):
        for t in ts:
            for k in range(4):
                M.wall(GLASS, at(t - 0.75), at(t + 0.75), z0 + 0.4 + k * Q["storey"], z0 + 2.1 + k * Q["storey"], 0.04)
    for t in Q["columns"]:
        c = north(t, -1.3)
        r = [c + np.array(d) * 0.22 for d in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for m in (M, C):
            for p, q in zip(r, r[1:] + r[:1]):
                m.wall("#a3a5a4", p, q, foot, zf)
    # portals at the corner and signs on the glass: s from the corner of the shop
    L = np.hypot(*(G[j] - G[j - 1]))
    for at, s, sign in ((gw, 0.5, 13.0), (gn, L - 3.3, 1.2)):
        for m in (M, C):
            m.prism(Q["red"], [at(s), at(s, 0.5), at(s + 2.8, 0.5), at(s + 2.8)], foot, zf - 0.02)
        M.wall("#2c3238", at(s + 0.45), at(s + 2.35), foot, -0.05, 0.53)
        e = text(M, "#ffffff", "SPAR", at, s + 0.3, 0.17, 0.5, 0.53)
        M.add(Q["green"], [[(*at(e + 0.12, 0.53), 0.17), (*at(e + 0.52, 0.53), 0.17), (*at(e + 0.32, 0.53), 0.67)]])
        M.wall(Q["red"], at(sign), at(sign + 6.2), -1.7, 0.3, 0.05)
        e = text(M, "#ffffff", "SPAR", at, sign + 0.4, -1.3, 1.2, 0.08)
        M.add(Q["green"], [[(*at(e + 0.35, 0.08), -1.3), (*at(e + 1.35, 0.08), -1.3), (*at(e + 0.85, 0.08), -0.1)]])


def tesco(M, C, b):
    """Shop front of the Tesco with the blue band, canopy, terrace; the higher part of the hall."""
    Q = TESCO
    at = along(Q["p"], Q["q"])
    L = np.hypot(*(np.array(Q["q"]) - Q["p"]))
    lo, hi = Q["band"]
    M.wall(GLASS, at(0.4), at(L - 0.4), Q["terrace"] + 0.3, lo, 0.08)
    for t in (3.9, 7.6, 11.3, 15.0):
        M.wall("#b9babb", at(t), at(t + 0.35), Q["terrace"], lo, 0.11)
    M.wall("#8fa3b3", at(17.3), at(19.7), Q["terrace"], 0.4, 0.11)            # door
    M.wall(GLASS, at(-30.0), at(-2.0), -0.9, 0.8, 0.08)                       # rest of the hall
    c0, c1 = Q["canopy"]
    for m in (M, C):
        m.prism(Q["blue"], [at(-0.2), at(-0.2, 0.25), at(L, 0.25), at(L)], lo, hi + 0.02, under=True)
        m.prism("#8b9299", [at(c0, 0.25), at(c0, Q["out"]), at(c1, Q["out"]), at(c1, 0.25)], hi - 0.2, hi, under=True)
        m.prism("#b5b1a6", [at(0), at(0, Q["out"] + 0.2), at(L, Q["out"] + 0.2), at(L)], b["z0"], Q["terrace"])
        for t in Q["posts"]:
            r = [at(t - 0.06, Q["out"] - 0.14), at(t - 0.06, Q["out"] - 0.02), at(t + 0.06, Q["out"] - 0.02), at(t + 0.06, Q["out"] - 0.14)]
            for p, q in zip(r, r[1:] + r[:1]):
                m.wall("#8b9299", p, q, Q["terrace"], hi - 0.2)
        m.prism("#d9d8d3", Q["upper"], b["z1"], Q["top"])
    text(M, "#ffffff", "TESCO", at, 10.7, lo + 0.2, 0.95, 0.28)


def house(M, C, b, wall, roof):
    """House beside the Tesco (2474): saddle roof along the west wall with a gable on it."""
    Q, R, z = HOUSE, b["R"], b["z1"]
    i = int(np.argmin(np.hypot(*(R - [117.6, 123.0]).T)))
    nw, sw, se, ne = (R[(i + k) % 4] for k in range(4))
    at = along(nw, sw)
    L, top = np.hypot(*(sw - nw)), Q["ridge"]
    slope, o = (top - z) / Q["mid"], 0.4                            # eaves and gables stand out by o
    un, us = (ne - nw) / np.hypot(*(ne - nw)), (se - sw) / np.hypot(*(se - sw))
    e = at(1) - at(0)
    rn, rs = nw + un * Q["mid"], sw + us * Q["mid"]
    for m in (M, C):
        for p, q in ((nw, sw), (sw, se), (se, ne), (ne, nw)):
            m.wall(wall, p, q, b["z0"], z)
        m.add(wall, [[(*sw, z), (*se, z), (*rs, top)], [(*ne, z), (*nw, z), (*rn, top)]])
        a, c = (*(rn - e * o), top), (*(rs + e * o), top)
        m.quad(roof, (*(nw - (un + e) * o), z - slope * o), (*(sw - (us - e) * o), z - slope * o), c, a)
        dn, ds = np.hypot(*(ne - rn)), np.hypot(*(se - rs))
        m.quad(roof, (*(se + (us + e) * o), z - (top - z) / ds * o), (*(ne + (un - e) * o), z - (top - z) / dn * o), a, c)
        s0, s1 = Q["gable"]
        mid, h = (s0 + s1) / 2, Q["peak"] - z
        k = 1 + 0.6 / (s1 - s0)                                     # its roof stands out too
        m.add(wall, [[(*at(s0, 0.05), z), (*at(s1, 0.05), z), (*at(mid, 0.05), Q["peak"] - 0.1)]])
        p, back = (*at(mid, o), Q["peak"]), (*at(mid, -h / slope), Q["peak"])
        f0, f1 = (*at(mid - (mid - s0) * k, o), Q["peak"] - h * k), (*at(mid + (s1 - mid) * k, o), Q["peak"] - h * k)
        m.add(roof, [[f0, p, back], [p, f1, back], [p, f0, back], [f1, p, back]])
        w, h1 = Q["annex"]
        m.prism(wall, [ne, se, se + us * w, ne + un * w], b["z0"], h1)
    M.wall(GLASS, at(mid - 0.5), at(mid + 0.5), z + 0.4, z + 1.9, 0.09)


def solar(M):
    """Solar panels and skylights on the three halls of the laboratories (L1 - L3), after the campus map."""
    nw, ne, sw = (np.array(p) for p in SOLAR["corners"])
    P = lambda u, t: (*(nw + (ne - nw) * u + (sw - nw) * t), SOLAR["z"])  # noqa: E731
    for hall in range(3):
        for k in range(4):              # four rows of panels per hall, broken by two cross aisles
            u = (hall + 0.08 + 0.22 * k) / 3
            for t0, t1 in ((0.24, 0.45), (0.47, 0.70), (0.72, 0.95)):
                M.quad("#3a5f8c", P(u, t1), P(u + 0.055, t1), P(u + 0.055, t0), P(u, t0))
        M.quad("#d5d8d8", P((hall + 0.965) / 3, 0.98), P((hall + 1.0) / 3 - 0.002, 0.98), P((hall + 1.0) / 3 - 0.002, 0.22), P((hall + 0.965) / 3, 0.22))


def terraces(meshes):
    for (a, b) in TERRACES:
        a, b = np.array(a), np.array(b)
        e = (b - a) / np.hypot(*(b - a))
        o = np.array([e[1], -e[0]])
        o = o if o[0] < 0 else -o       # to the west
        for k, d in enumerate(TERRACE["out"]):
            z = TERRACE["z0"] + k * TERRACE["storey"]
            for M in meshes:
                M.prism("#c9c8c3", [a - o * 0.5, b - o * 0.5, b + o * d, a + o * d], z, z + TERRACE["h"], under=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--import", dest="extract", action="store_true", help="read data/buildings.json back from the meshes")
    if p.parse_args().extract:
        return extract()
    D = json.load(open(DATA))
    rows = {int(r["index"]): r for r in csv.DictReader(open(os.path.join(MODEL, "fit_report.csv")))}
    B = [b for b in D["buildings"]]
    for b in B:
        if b["i"] in RINGS:
            b["ring"] = list(np.ravel(RINGS[b["i"]]))
        b["R"] = ccw(np.array(b["ring"]).reshape(-1, 2))
        dz = HEIGHTS[b["i"]] - b["z1"] if b["i"] in HEIGHTS else 0.0
        b["ground"] = b["z1"] - float(rows[b["i"]]["height"]) if rows[b["i"]]["roof"] == "flat" and "under" not in b else b["z0"] + 0.5
        b["z1"] += dz
        b["top"] = b.get("top", b["z1"]) + dz
    for b in B:                         # pitched roofs that generate_buildings.py had to leave flat
        if rows[b["i"]]["roof"] == "pitched" and "inset" not in b:
            side = np.sqrt(float(rows[b["i"]]["area"]))
            rise = min(0.3 * side, 3.5, b["z1"] - b["ground"] - 2.8)
            tris = hip(b["R"], b["z1"] - rise, b["z1"]) if rise > 0.8 else None
            if tris:
                b["hip"], b["z1"] = tris, b["z1"] - rise
    solid = [(b["R"], b["R"].min(0), b["R"].max(0), b["z0"], b["z1"], b["i"]) for b in B if b["i"] != 1314]
    det = os.path.join(ROOT, "models", "campus_gyor_detailed_buildings", "meshes", "collision.obj")
    V, F = read(det)                    # the detailed buildings hide walls too (their roofs from above)
    T = V[[f for _, f in F]]
    nz = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    up = T[np.abs(nz[:, 2]) > 0.5 * np.linalg.norm(nz, axis=1)]
    solid += [(t[:, :2], t[:, :2].min(0), t[:, :2].max(0), -9.0, t[:, 2].max(), -1) for t in up]
    T = np.array(TOWER["ring"])         # no windows behind the blue tower
    solid.append((T, T.min(0) - 1, T.max(0) + 1, -9.0, TOWER["top"], -1))
    T = np.array(PAVILION["ring"])
    solid.append((T, T.min(0), T.max(0), -1.0, PAVILION["top"], -1))
    M, C = Mesh(), Mesh()
    for b in B:
        i, R = b["i"], b["R"]
        if i == 1314:
            continue
        look = {**DEFAULTS[b["fs"]], **LOOKS.get(i, {})}
        wall = hexrgb(look["wall"]) if "wall" in look else short(b["wall"])
        roof = hexrgb(look["roof"]) if "roof" in look else short(b["roof"]) if "roof" in b else (0.5, 0.5, 0.5)
        lo, hi = R.min(0) - 1, R.max(0) + 1
        near = [s for s in solid if s[5] != i and (s[1] < hi).all() and (s[2] > lo).all()]

        def hidden(X, z, near=near):
            h = np.zeros(len(X), bool)
            for r, _, _, z0, z1, _ in near:
                if z0 < z < z1:
                    h |= inside(r, X)
            return h
        for m in (M, C) if i not in (4026, 2461, 2474) else ():
            for p_, q_ in zip(R, np.roll(R, -1, axis=0)):
                m.wall(wall, p_, q_, b["z0"], b["z1"])
            if "inset" in b:
                Q = np.array(b["inset"]).reshape(-1, 2)
                Q = Q if np.allclose(R[0], np.array(b["ring"][:2])) else Q[::-1]
                n = len(R)
                for j in range(n):
                    k = (j + 1) % n
                    m.quad(roof, (*R[j], b["z1"]), (*R[k], b["z1"]), (*Q[k], b["top"]), (*Q[j], b["top"]))
                m.add(roof, cap(Q, b["top"]))
            else:
                m.add(roof, b.get("hip") or cap(R, b["z1"]))
            if "under" in b:
                m.add(roof, [t[::-1] for t in cap(R, b["z0"])])
        facade(M, R, look, wall, SPAR["floor"] if i == 2461 else b["ground"], b["z1"], hidden)
        if i == 3025:
            campus(M, C)
        if i == 4026:
            uveges(M, C, b)
        if i == 2461:
            spar(M, C, b, wall)
        if i == 2469:
            tesco(M, C, b)
        if i == 2474:
            house(M, C, b, wall, roof)
        if i == 4024:
            hall(M, C, wall)
            facade(M, ccw(HALL["block"]), dict(bay=6, storey=2.6, w=0, h=0.8, sill=1.2, base=(wall, 2.6, GLASS)), wall, -1.4,
                   HALL["block_top"], lambda X, z, R=R: inside(R, X) & (z < b["z1"]))
        if i == 4022:
            dormitory(M, C, b)
        if i == 4022:                   # coloured frames on the long west wall
            a, c = max(((p_, q_) for p_, q_ in zip(R, np.roll(R, -1, axis=0)) if q_[1] < p_[1]), key=lambda s: np.hypot(*(s[1] - s[0])))
            u = (c - a) / np.hypot(*(c - a))
            for col, s0, s1, st in FRAMES:
                z0 = b["ground"] + 5.2 + (st - 1) * 3.0
                z1 = z0 + 3.0
                for t0, t1, y0, y1 in ((s0, s1, z0, z0 + .4), (s0, s1, z1 - .4, z1), (s0, s0 + .5, z0, z1), (s1 - .5, s1, z0, z1)):
                    M.wall(col, a + u * t0, a + u * t1, y0, y1, 0.12)
    deck((M, C))
    terraces((M, C))
    solar(M)
    for m, *v in D["church"]:
        t = np.array(v).reshape(3, 3)
        M.add(short(m.split("_", 1)[1]), [t])
        if not m.startswith("win"):
            C.add((0, 0, 0), [t])
    for name, m, col in (("buildings", M, True), ("buildings_collision", C, False)):
        print(name, "%d triangles, %.2f MB" % m.write(name, col), len(m.g), "materials")


if __name__ == "__main__":
    main()
