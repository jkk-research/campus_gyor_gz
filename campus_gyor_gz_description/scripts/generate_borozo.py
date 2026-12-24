#!/usr/bin/env python3
"""Hid borozo and the street to it (model campus_gyor_borozo): scenery beyond the edge of the map.

Neither the point cloud nor the lanelet map reaches this place, so nothing here is measured:
  * street lines and the outline of the house: OpenStreetMap ((c) OpenStreetMap contributors, ODbL)
  * height, windows, terrace: estimated from Street View, looked at only
  * ground: a flat piece at the height of the edge of campus_gyor_ground (0.23 - 0.24 m there)
The road is paint on the ground like campus_gyor_road, without lanelets: the traffic does not use it.

Needs only numpy. After a change of the outline of campus_gyor_ground at Lazaret utca
and Szarvas utca, EDGE has to follow it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refine_buildings import Mesh, along, cap, ccw  # noqa: E402

MODELS = os.path.join(os.path.dirname(HERE), "models")
OUT = os.path.join(MODELS, "campus_gyor_borozo")

Z = 0.236                       # [m] ground
ROAD, PAVING = 0.036, 0.075     # height of the paint above it
FOOT = -5.5                     # lower end of the outer edge, as campus_gyor_ground
SZARVAS = [(-725.9, -409.3), (-731.6, -393.7), (-776.3, -302.3), (-781.7, -289.4)]
HAJOS = [(-766.0, -282.5), (-781.7, -289.4), (-843.7, -315.7), (-849.0, -318.2)]
WIDTH, WIDTH_HAJOS, SIDEWALK = 6.0, 8.0, 1.5
# new ground, x y z. EDGE lies 0.5 m inside of campus_gyor_ground and a little below it (no gap), from the houses at
# Lazaret utca to the bend; the first ring is the street with the yard, the second one fills the land east of it
EDGE = [(-653.0, -326.3, 0.13), (-660.0, -329.6, 0.13), (-664.4, -335.0, 0.14), (-666.4, -340.5, 0.145), (-668.8, -350.6, 0.155),
        (-671.7, -355.2, 0.165), (-687.9, -372.9, 0.185), (-701.9, -388.5, 0.205), (-718.7, -405.1, 0.215), (-726.8, -411.6, 0.22),
        (-731.5, -416.6, 0.222), (-734.4, -421.6, 0.222)]
BEND = 8                        # EDGE[BEND]: here both rings meet
EAST = [(-763.0, -306.7), (-722.6, -389.3)]             # common side of both rings
WEST = [(-740.6, -398.1), (-770.0, -337.9), (-828.0, -338.5), (-850.0, -329.0), (-853.3, -308.1), (-770.3, -272.4), (-761.7, -292.6)]
NORTH = [(-761.7, -292.6), (-770.3, -272.4), (-700.0, -286.0), (-651.0, -308.0)]
# mouth of the street at the bend, from inside of the asphalt there; generate_sidewalks.py leaves it free
MOUTH = [(-722.4, -430.0), (-719.0, -422.8), (-714.5, -419.0), (-720.6, -414.0), (-723.07, -408.27), (-728.73, -410.33), (-726.4, -420.5),
         (-725.0, -427.0)]
CORNERS = [[(-775.8, -311.5), (-789.0, -297.0), (-780.0, -294.0)], [(-770.8, -306.6), (-776.0, -293.0), (-764.5, -286.3)]]   # of the junction

HOUSE = [(-809.9, -319.7), (-819.9, -323.2), (-816.5, -332.9), (-806.5, -329.4)]    # from the north-east corner westwards
EAVES, KNEE, RIDGE = 6.4, 8.2, 9.6                      # above the ground: roof with a flatter upper part
YELLOW, CREAM, BROWN, ROOF, GLASS = "#ffc648", "#ecdcb4", "#5a3b2a", "#51473f", "#44505d"
GRASS, ASPHALT, CONCRETE, SLAB = (0.559, 0.682, 0.447), (0.25, 0.25, 0.26), (0.62, 0.60, 0.55), (0.72, 0.70, 0.66)
# terrace in front of the house: s along the front from the north-east corner, d away from it
DECK = (0.2, 6.6, 0.9, 10.9)
PARASOLS = [("#1f7a68", 1.6, 8.5), ("#1f7a68", 4.9, 7.4), ("#e0382c", 7.4, 10.0), ("#e0382c", 9.6, 7.6)]
TABLES = [(1.6, 9.4), (1.6, 6.4), (4.9, 9.4), (4.9, 5.4), (7.9, 8.6)]


def side(P, d):
    """Polyline at the distance d on the left (d < 0: right) of P, mitred."""
    P = np.asarray(P, float)
    t = np.diff(P, axis=0)
    t /= np.hypot(*t.T)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    a, b = np.r_[n[:1], n], np.r_[n, n[-1:]]
    return P + (a + b) * d / (1 + (a * b).sum(1, keepdims=True))


def strip(M, colour, P, d0, d1, z):
    """Band between the distances d0 < d1 on the left of the polyline P."""
    r, l = side(P, d0), side(P, d1)
    for i in range(len(P) - 1):
        M.quad(colour, *((*q, z) for q in (r[i], r[i + 1], l[i + 1], l[i])))


def streets(M, C):
    """Ground beyond the edge of the modelled area, asphalt, sidewalks, concrete in front of the terrace."""
    at = lambda P: [(*p, Z) for p in P]  # noqa: E731
    west = EDGE[BEND:] + at(WEST + EAST)
    east = EDGE[:BEND + 1] + at(EAST[::-1] + NORTH)
    outer = [WEST[i:i + 2] for i in range(len(WEST) - 2)] + [NORTH[i:i + 2] for i in range(1, len(NORTH) - 1)]
    outer += [[EDGE[-1][:2], WEST[0]], [NORTH[-1], EDGE[0][:2]]]
    for m in (M, C):
        for ring in (west, east):
            height = {p[:2]: p[2] for p in ring}
            m.add(GRASS, [[(*p[:2], height[tuple(p[:2])]) for p in t] for t in cap(ccw([p[:2] for p in ring]), Z)])
        for p, q in outer:                      # clockwise outline: outside on the left
            m.wall(GRASS, q, p, FOOT, Z)
    z = Z + ROAD
    strip(M, ASPHALT, SZARVAS, -WIDTH / 2, WIDTH / 2, z)
    strip(M, ASPHALT, HAJOS, -WIDTH_HAJOS / 2, WIDTH_HAJOS / 2, z)
    for r in [MOUTH] + CORNERS:
        M.add(ASPHALT, cap(ccw(r), z))
    walk = [(-727.7, -404.4), SZARVAS[1], (-772.3, -310.5)]
    for s in (1, -1):
        d = sorted((s * (WIDTH / 2 + 0.2), s * (WIDTH / 2 + 0.2 + SIDEWALK)))
        strip(M, SLAB, walk, *d, Z + PAVING)
    front = along(HOUSE[0], HOUSE[1])           # concrete up to the edge of the road
    a, b = side(HAJOS, WIDTH_HAJOS / 2)[1:3]    # on the left seen westwards: south
    far = []
    for s in (-1.0, 12.5):
        o, u = front(s), front(s, 1.0) - front(s)
        k = np.linalg.solve(np.c_[u, a - b], a - o)[0]
        far.append(front(s, k))
    M.quad(CONCRETE, *((*p, z) for p in (front(12.5), front(-1.0), far[0], far[1])))


def house(M, C):
    R = ccw(np.array(HOUSE))
    c = R.mean(0)
    for m in (M, C):
        for p, q in zip(R, np.roll(R, -1, axis=0)):
            m.wall(YELLOW, p, q, Z - 0.2, Z + EAVES)
        out = lambda k, z: [(*(c + (p - c) * k), Z + z) for p in R]  # noqa: E731
        low, knee, top = out(1.10, EAVES - 0.15), out(0.62, KNEE), (*c, Z + RIDGE)
        for i in range(4):
            j = (i + 1) % 4
            m.quad(ROOF, low[i], low[j], knee[j], knee[i])
            m.add("#6b5f55", [[knee[i], knee[j], top]])
        m.add(BROWN, [t[::-1] for t in cap([p[:2] for p in low], Z + EAVES - 0.15)])
    at = along(HOUSE[0], HOUSE[1])
    L = np.hypot(*np.subtract(HOUSE[1], HOUSE[0]))
    west = along(HOUSE[1], HOUSE[2])
    W = np.hypot(*np.subtract(HOUSE[2], HOUSE[1]))

    def panel(f, colour, s0, s1, z0, z1, d=0.03):
        M.wall(colour, f(s0), f(s1), Z + z0, Z + z1, d)
    for f, n in ((at, L), (west, W)):
        panel(f, CREAM, 0, n, 0.9, 3.9)
        panel(f, "#8d4b41", 0, n, -0.1, 0.9, 0.05)
        panel(f, BROWN, 0, n, 3.9, 4.05, 0.05)
    for f, s0, s1 in ((at, 2.0, 3.8), (at, 8.4, 9.9), (west, 1.6, 3.6), (west, 6.4, 8.0)):     # upper storey
        panel(f, BROWN, s0 - 0.12, s1 + 0.12, 4.4, 6.0, 0.05)
        panel(f, GLASS, s0, s1, 4.52, 5.88, 0.07)
    panel(at, "#2d2a28", 4.6, 5.6, 0.3, 2.6, 0.08)                          # door, boards, shop window
    panel(at, "#f0efe9", 3.1, 4.0, 1.8, 2.7, 0.08)
    panel(at, "#f0efe9", 5.95, 6.45, 1.5, 2.8, 0.08)
    panel(at, "#f0efe9", 6.8, 8.7, 1.2, 2.9, 0.06)
    panel(at, GLASS, 6.9, 7.7, 1.3, 2.8, 0.08)
    panel(at, GLASS, 7.8, 8.6, 1.3, 2.8, 0.08)
    for s, d in ((4.6, -4.6), (6.9, -5.6)):                                  # chimneys
        M.prism("#6d4a3c", [at(s, d), at(s, d + 0.55), at(s + 0.7, d + 0.55), at(s + 0.7, d)], Z + KNEE + 0.3, Z + RIDGE + 0.5)


def terrace(M, C):
    at = along(HOUSE[0], HOUSE[1])
    s0, s1, d0, d1 = DECK
    for m in (M, C):
        m.prism("#6f675e", [at(s0, d0), at(s0, d1), at(s1, d1), at(s1, d0)], Z, Z + 0.22)
    for colour, s, d in PARASOLS:
        z = Z + (0.22 if s < s1 else 0.0)
        r = [(*at(s + x, d + y), z + 2.45) for x, y in ((1.8, -1.8), (1.8, 1.8), (-1.8, 1.8), (-1.8, -1.8))]
        r = r if np.cross(np.subtract(r[1], r[0])[:2], np.subtract(r[2], r[1])[:2]) > 0 else r[::-1]
        top = (*at(s, d), z + 3.25)
        for p, q in zip(r, r[1:] + r[:1]):
            M.add(colour, [[p, q, top], [q, p, top]])
            M.quad(colour, (*p[:2], p[2] - 0.2), (*q[:2], q[2] - 0.2), q, p)
        t = [at(s + 0.05 * np.cos(a), d + 0.05 * np.sin(a)) for a in (0.5, 2.6, 4.7)]
        for p, q in zip(ccw(t), np.roll(ccw(t), -1, axis=0)):
            M.wall("#d9d9d4", p, q, z, z + 2.9)
    for s, d in TABLES:                                                     # red tables and benches
        z = Z + (0.22 if s < s1 else 0.0)
        for y, w, h in ((0.0, 0.4, 0.74), (-0.75, 0.18, 0.45), (0.75, 0.18, 0.45)):
            M.prism("#c22a26", [at(s - 0.8, d + y - w), at(s - 0.8, d + y + w), at(s + 0.8, d + y + w), at(s + 0.8, d + y - w)],
                    z + h - 0.12, z + h)


def main():
    M, C = Mesh(), Mesh()
    streets(M, C)
    house(M, C)
    terrace(M, C)
    folder = os.path.join(OUT, "meshes")
    os.makedirs(folder, exist_ok=True)
    for name, m, col in (("borozo", M, True), ("collision", C, False)):
        print(name, "%d triangles, %.3f MB" % m.write(name, col, folder, "generate_borozo.py", "borozo"))
    with open(os.path.join(OUT, "model.sdf"), "w") as f:
        f.write("""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_borozo.py - do not edit by hand. -->
<sdf version="1.9">
  <model name="campus_gyor_borozo">
    <static>true</static>
    <link name="link">
      <visual name="visual"><geometry><mesh><uri>model://campus_gyor_borozo/meshes/borozo.obj</uri></mesh></geometry></visual>
      <collision name="collision"><geometry><mesh><uri>model://campus_gyor_borozo/meshes/collision.obj</uri></mesh></geometry></collision>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(OUT, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_borozo</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Hid borozo and the end of Szarvas utca, scenery only (lines: OpenStreetMap contributors, ODbL; sizes estimated).</description>
</model>
""")


if __name__ == "__main__":
    main()
