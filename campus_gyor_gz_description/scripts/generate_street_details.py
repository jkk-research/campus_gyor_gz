#!/usr/bin/env python3
"""Planted mounds, bus shelters, stair and wall at Uveges, roundabout island near the church.

Mounds: four elongated heaps of the library forecourt, measured in the PCD
(position, axes, height above the plane of the forecourt), as low-poly domes.
Bus shelters: the two shelters of the stop "Szechenyi Istvan Egyetem",
position, length and roof heights from the PCD (springing 2.1 m, crown 2.7 m
above the pavement); row of barrel arches, posts, glass back wall, poster
panels and seats after a photo.
Stair and retaining wall east of Uveges: lines, width and wall top from the
PCD, railings after a photo. The 1 m ground grid smooths the slope and the wall
edge, so the ground is cut out there (cut_ground.py) and replaced by a few quads;
a grass strip joins the wall top to the ground behind it.

Roundabout island west of the Szentharomsag-templom: four ball trees (crowns
measured in the PCD), the yellow lighting mast in the middle with its sign
column (base and position from the PCD, height from a photo, the lidar sees it
only up to ~13.5 m) and red / white chevron signs at the kerb, facing outwards
(the three found in the PCD).
Roundabout in front of the Spar: the island is a low dome (profile from the
PCD, 0.85 m from the kerb to the middle; drawn just above the ground mesh and
the widened asphalt, with a kerb), the same mast with a ring of lamps and the
eight chevron signs found at the kerb (pairs at the four entries).
Roundabout Sziget: raised island (profile from the PCD), a grey mast, the white
district sign and five bushes at the scanned positions and heights.

Jedlik bridge: sidewalks with kerbs and red cycle lanes on both sides, steel
railings and a deck slab under them. Railing lines, sidewalk widths (4.27 m /
4.13 m), kerb height (0.33 m) and the sidewalk level along the bridge fitted
to the PCD; lanes and railing pattern after photos. The roadway itself is the
lanelet asphalt on the ground deck.

Entrance of Igazgatasi epulet: concrete ramp with its walls and railings, the stair
beside it, the sign and three flags. Lines, heights and flagpoles from the PCD, looks
from a photo. The ground mesh is cut out under it: run cut_ground.py after
generate_ground.py / generate_ground_colour.py.

Square of the Management Campus: paving, lawns, hedges, seats, benches (one with the
seated statue), tables under the canopy, bins, lamps, bike shelter, glass porch of the post
office. Places from the PCD, looks from photos; the canopy and the blue column are
younger than the PCD and placed after the photos.

Yard between the laboratories and Uveges (settings in uveges_yard.py): grass bank, floor in
front of it, carport with tanks, low walls, bicycle rack, lines, lamp, bushes.

Car park of the coloured dormitory (settings in dorm_parking.py): lines, hedges, waste shed.

Writes models/campus_gyor_street_details/ (one OBJ + MTL, collision OBJ).
"""

import argparse
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dorm_parking as D  # noqa: E402
import uveges_yard as Y  # noqa: E402
from generate_traffic_lanes import read_ground, read_obj  # noqa: E402

# x, y, half length, half width, height, yaw [deg]
MOUNDS = [(18.9, -53.8, 3.6, 1.7, 0.75, -47.0), (18.5, -64.8, 4.7, 2.0, 0.85, -57.0),
          (24.7, -58.7, 4.9, 2.1, 0.85, 84.0), (25.3, -48.7, 4.4, 2.1, 0.75, 0.0)]
# centre x, y, yaw of the long axis [deg], arches, side of the back wall (+1: left of the axis)
SHELTERS = [(2.5, -110.05, 63.4, 6, 1), (22.8, -110.1, 66.5, 5, -1)]
STAIR = Y.STAIR
# retaining wall: centre line, top z, thickness, width of the grass strip behind it
WALL = dict(line=[(-133.4, -15.94), (-120.75, -14.85), (-119.3, -28.5), (-118.4, -38.0), (-117.8, -45.0)],
            top=-0.92, thick=0.28, strip=3.2)
# roundabout island: ball trees (x, y, crown radius), mast, chevron signs at the kerb
ISLAND = dict(centre=(-14.05, -169.3), top=-0.11,
              trees=[(-11.45, -171.2, 1.2), (-12.56, -166.39, 1.15), (-15.63, -172.07, 1.15), (-17.11, -167.58, 1.15)],
              mast=(-13.99, -169.23), mast_height=19.0, signs=[(-19.45, -170.63), (-16.55, -164.36), (-10.37, -173.86)])
SPAR = dict(centre=(93.6, 14.5), mast_height=19.0, kerb=12.95, mast_colour="mast",
            profile=([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.0, 12.95],
                     [-1.74, -1.80, -1.90, -2.05, -2.20, -2.33, -2.42, -2.50, -2.58]),
            signs=(12.75, [115.0, 124.0, 71.0, 81.0, -29.0, -36.0, -96.0, -104.0]))
SZIGET = dict(centre=(-300.3, -506.1), mast_height=18.0, kerb=8.7, mast_colour="mast_grey",
              profile=([0.0, 3.0, 6.0, 7.5, 8.7], [0.2, 0.12, 0.12, -0.1, -0.3]), signs=(0, []),
              # bushes: x, y, radius, height, colour
              bushes=[(-296.5, -504.2, 1.3, 2.6, "bush_red"), (-305.3, -503.8, 1.0, 2.2, "crown"),
                      (-300.7, -501.0, 1.2, 1.6, "bush_light"), (-305.5, -509.3, 1.3, 1.8, "crown"),
                      (-295.3, -510.5, 1.5, 1.9, "bush_dark")],
              board=(-300.4, -511.6))  # white district sign on two posts, facing outwards
# Jedlik bridge in its frame: p = o + s u + w (-u_y, u_x); railings w = a + b s; sidewalk top z = c2 s^2 + c1 s + c0
BRIDGE = dict(o=(-151.433, -332.49), u=(0.58838, 0.80858), s=(-34.0, 32.5),
              sides=[dict(rail=(-9.15, 0.0478), width=4.27, z=(-2.45e-4, -2.514e-3, 6.1478)),
                     dict(rail=(7.33, 0.0503), width=4.13, z=(-2.54e-4, -2.956e-3, 6.1249))],
              kerb=0.33, lane=(1.0, 2.3), post_step=2.0, rail_h=1.15)
# entrance of Igazgatasi epulet; a = corner of the street, along the front wall to b, back along the diagonal to c
ENTRANCE = dict(
    mesh=os.path.join(os.path.dirname(HERE), "models", "campus_gyor_ground", "meshes", "ground.obj"),
    back=[(-116.3, -150.6, 0.5), (-116.3, -146.95, 0.62), (-106.1, -146.15, 0.62), (-106.0, -145.3, 0.6), (-108.9, -138.6, 0.46)],
    a=(-114.2, -148.85, -0.25), b=(-103.15, -147.75, 0.04), c=(-107.95, -137.7, 0.40), start_y=-150.8,
    lawn=[(-116.3, -144.0), (-109.4, -143.4), (-110.6, -138.6)], stair=dict(width=1.8, first=0.5, steps=7, z=(-0.62, 0.38)),
    sign=dict(p=(-115.3, -141.7), q=(-112.0, -139.6), z=(0.3, 1.95), thick=0.45),
    poles=[(-114.95, -140.15), (-115.15, -137.55), (-115.25, -135.1)], pole_top=9.7, flag=(1.2, 2.4))
# convex pieces of the ground under it
ENTRANCE_CUT = [[(-116.3, -150.8), (-114.2, -150.8), (-114.2, -146.8), (-116.3, -146.95)],
                [(-114.2, -148.85), (-103.15, -147.75), (-106.1, -146.15), (-114.2, -146.8)],
                [(-103.15, -147.75), (-107.95, -137.7), (-108.9, -138.6), (-106.0, -145.3), (-106.1, -146.15)],
                [(-103.15, -147.75), (-101.53, -146.97), (-106.33, -136.92), (-107.95, -137.7)]]
# square of the Management Campus; paving and lawns as convex rings
SQUARE = dict(
    paving=[[(25.7, 50.8), (83.0, 50.8), (82.3, 61.8), (78.4, 61.2), (26.6, 56.6)],
            [(43.3, 12.2), (60.2, 12.8), (61.2, 22.0), (58.3, 51.0), (38.6, 51.0)],
            [(40.7, 33.6), (35.8, 33.6), (37.5, 29.4), (39.0, 15.2), (43.0, 14.8)],
            [(27.6, 32.9), (40.8, 33.4), (40.5, 36.4), (27.6, 35.2)],
            [(15.8, 12.6), (17.8, 9.6), (43.6, 9.4), (43.3, 14.8), (39.0, 15.1)]],
    lawns=[[(29.2, 50.4), (30.2, 35.2), (40.4, 36.2), (38.8, 50.8)],
           [(44.6, 42.2), (47.2, 12.4), (55.2, 13.1), (52.9, 42.8)],
           [(57.6, 48.7), (58.2, 42.0), (61.4, 20.8), (79.6, 40.7), (78.4, 51.6)],
           [(40.9, 25.3), (41.6, 12.0), (43.0, 12.2), (42.1, 25.5)],
           [(19.2, 11.0), (19.4, 8.0), (23.4, 8.2), (23.0, 11.4)]],
    # hedges: from, to, width, height, colour
    hedges=[((28.7, 49.8), (29.3, 36.2), 1.2, 1.25, "bush_dark"), ((38.9, 50.4), (40.2, 36.6), 0.9, 0.8, "bush_red"),
            ((30.0, 35.5), (40.6, 36.3), 0.8, 0.8, "bush_red"), ((44.9, 41.8), (47.5, 12.8), 0.8, 0.7, "bush_red"),
            ((52.0, 42.6), (53.3, 28.6), 0.8, 0.7, "bush_red"), ((54.3, 26.4), (54.8, 23.3), 0.7, 0.6, "bush_red"),
            ((57.6, 48.9), (78.3, 51.4), 0.8, 0.95, "bush_brown"), ((59.7, 39.9), (60.8, 30.3), 1.1, 0.8, "bush_red"),
            ((78.7, 50.8), (80.0, 41.6), 0.9, 0.7, "bush_red"), ((44.8, 56.3), (53.3, 57.0), 1.8, 1.2, "bush_brown")],
    # round seats: x, y, radius, height; long ones: from, to, width, height
    pods=[(47.0, 49.0, 0.45, 0.45, "sign_white"), (47.7, 50.0, 0.45, 0.5, "seat_blue"), (48.7, 50.1, 0.45, 0.45, "sign_white"),
          (49.2, 46.0, 0.45, 0.45, "seat_blue"), (50.3, 44.8, 0.5, 0.5, "seat_blue"), (51.0, 46.1, 0.5, 0.5, "sign_white")],
    long=[((44.9, 46.4), (46.3, 45.9), 0.9, 0.65, "sign_white"), ((45.4, 45.6), (47.0, 45.0), 0.8, 0.45, "seat_blue"),
          ((57.9, 42.6), (58.5, 39.7), 0.8, 0.45, "concrete"), ((53.0, 42.6), (53.2, 39.8), 0.7, 0.45, "concrete")],
    statue=((40.0, 55.6), (42.7, 55.85)), bins=[(57.0, 48.1), (59.0, 38.7), (36.6, 55.6)],
    lamps=[(51.3, 15.3), (41.7, 34.4), (37.7, 50.3)], column=((49.2, 15.8), (50.3, 16.0), 0.35, 2.3), mailbox=(41.2, 20.6),
    # canopy: back edge at the front, depth, top z; tables below it
    canopy=dict(p=(64.6, 60.0), q=(78.4, 61.3), depth=4.6, z=1.1), tables=[(s, d) for s in (1.6, 5.2, 8.8, 12.4) for d in (1.4, 3.5)],
    shelter=[(37.8, 25.2), (40.5, 25.5), (40.2, 29.3), (37.5, 29.0)], porch=dict(p=(39.0, 15.5), q=(38.2, 24.3), depth=1.3, z=(0.1, 1.3)))
BAY, WIDTH, SPRING, CROWN = 1.53, 2.0, 2.1, 2.7
COLOURS = {**Y.COLOURS, "turf": (0.559, 0.682, 0.447), "bin_green": (0.25, 0.62, 0.20), "tank": (0.16, 0.30, 0.20),
           "paving": (0.72, 0.70, 0.66), "bush_brown": (0.42, 0.33, 0.25), "seat_blue": (0.13, 0.46, 0.68), "bronze": (0.22, 0.20, 0.18),
           "canvas": (0.80, 0.74, 0.66), "porch_green": (0.18, 0.36, 0.22), "warm_glass": (0.80, 0.74, 0.52), "post_red": (0.72, 0.16, 0.10),
           "rail": (0.45, 0.52, 0.58), "navy": (0.10, 0.11, 0.16), "teal": (0.30, 0.66, 0.68), "flag_red": (0.80, 0.16, 0.18),
           "flag_green": (0.20, 0.47, 0.31), "flag_blue": (0.12, 0.18, 0.55), "flag_gold": (0.98, 0.80, 0.10),
           "walk": (0.72, 0.71, 0.68), "cycle": (0.62, 0.25, 0.24), "steel": (0.76, 0.78, 0.80),
           "mast_grey": (0.62, 0.63, 0.64), "bush_red": (0.36, 0.20, 0.24), "bush_light": (0.52, 0.62, 0.32), "bush_dark": (0.20, 0.36, 0.18),
           "crown": (0.30, 0.52, 0.22), "trunk": (0.36, 0.27, 0.20), "mast": (0.93, 0.78, 0.18), "lamp": (0.16, 0.16, 0.17), "sign_red": (0.80, 0.10, 0.10), "sign_white": (0.94, 0.94, 0.94),
           "grass": (0.40, 0.58, 0.28), "lawn": (0.561, 0.667, 0.458), "concrete": (0.58, 0.57, 0.54), "roof": (0.42, 0.41, 0.39), "frame": (0.27, 0.32, 0.37),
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


def ball(c, r, n=8, m=5):
    """Low-poly sphere."""
    th = np.linspace(0, np.pi, m + 1)
    ph = np.arange(n + 1) / n * 2 * np.pi
    P = np.array([[[c[0] + r * np.sin(a) * np.cos(b), c[1] + r * np.sin(a) * np.sin(b), c[2] + r * np.cos(a)] for b in ph] for a in th])
    out = []
    for i in range(m):
        for k in range(n):
            if i > 0:
                out.append([P[i, k], P[i + 1, k], P[i, k + 1]])
            if i < m - 1:
                out.append([P[i, k + 1], P[i + 1, k], P[i + 1, k + 1]])
    return out


def prism_y(x0, x1, z0, z1, r, n=6):
    """Vertical n-sided column (pole, trunk) as triangles."""
    a = np.arange(n + 1) / n * 2 * np.pi
    out = []
    for k in range(n):
        p, q = [r * np.cos(a[k]), r * np.sin(a[k])], [r * np.cos(a[k + 1]), r * np.sin(a[k + 1])]
        A, B, C, D = [x0 + p[0], x1 + p[1], z0], [x0 + q[0], x1 + q[1], z0], [x0 + q[0], x1 + q[1], z1], [x0 + p[0], x1 + p[1], z1]
        out += [[A, B, C], [A, C, D]]
    return out


def chevron():
    """Chevron sign facing +x, post on the z axis, bottom of the plate at 0.6 m."""
    out = {"sign_white": box((0.03, 0, 0.9), (0.03, 0.62, 0.62)), "sign_red": [], "frame": box((0, 0, 0.45), (0.05, 0.05, 0.9))}
    for dy in (-0.2, 0.0, 0.2):  # three arrows pointing right (seen from the front)
        for s in (1, -1):
            a = [0.05, dy - 0.07, 0.9], [0.05, dy + 0.03, 0.9], [0.05, dy - 0.03, 0.9 + s * 0.2], [0.05, dy - 0.13, 0.9 + s * 0.2]
            q = [a[0], a[1], a[2], a[3]] if s > 0 else [a[0], a[3], a[2], a[1]]
            out["sign_red"] += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return out


def roundabout(Q, parts, col, ground, place):
    """Raised island with kerb, mast, chevron signs, bushes and a board."""
    cx, cy = Q["centre"]
    rr = np.array(Q["profile"][0])
    th = np.arange(33) / 32 * 2 * np.pi
    ring = lambda r: np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]
    Zr = np.array([np.maximum(np.interp(r, *Q["profile"]), ground(ring(r)) + 0.04) if r > 0
                   else np.full(len(th), max(Q["profile"][1][0], float(ground((cx, cy))[0]) + 0.04)) for r in rr])
    dome_t = []
    for i in range(len(rr) - 1):
        a, b = np.c_[ring(rr[i]), Zr[i]], np.c_[ring(rr[i + 1]), Zr[i + 1]]
        for k in range(len(th) - 1):
            dome_t += [[a[k], b[k], b[k + 1]]] + ([[a[k], b[k + 1], a[k + 1]]] if i else [])
    dome_t = np.array(dome_t)
    dn = np.cross(dome_t[:, 1] - dome_t[:, 0], dome_t[:, 2] - dome_t[:, 0])[:, 2] < 0
    dome_t[dn] = dome_t[dn][:, [0, 2, 1]]
    parts["lawn"].append(dome_t)
    col.append(dome_t)
    road = ground(ring(Q["kerb"] + 0.8)) - 0.1
    e0, e1 = np.c_[ring(Q["kerb"]), Zr[-1]], np.c_[ring(Q["kerb"]), road]
    kerb = []
    for k in range(len(th) - 1):
        kerb += [[e0[k], e1[k], e1[k + 1]], [e0[k], e1[k + 1], e0[k + 1]]]
    parts["concrete"].append(np.array(kerb))
    zc = Zr[0][0]
    mast = prism_y(cx, cy, zc - 0.1, zc + Q["mast_height"], 0.16, 8)
    lamps = []
    for k in range(8):
        a = k / 8 * 2 * np.pi
        lamps += box((cx + 0.6 * np.cos(a), cy + 0.6 * np.sin(a), zc + Q["mast_height"] + 0.1), (0.36, 0.36, 0.2))
    lamps += box((cx, cy, zc + Q["mast_height"] - 0.05), (1.3, 0.1, 0.1)) + box((cx, cy, zc + Q["mast_height"] - 0.05), (0.1, 1.3, 0.1))
    parts[Q["mast_colour"]].append(np.array(mast))
    parts["lamp"].append(np.array(lamps))
    col.append(np.array(mast))
    rs, angles = Q["signs"]
    for ang in angles:
        a = np.radians(ang)
        x, y = cx + rs * np.cos(a), cy + rs * np.sin(a)
        z = float(np.interp(rs, *Q["profile"]))
        z = max(z, float(ground((x, y))[0]) + 0.04)
        for k, tt in chevron().items():
            parts[k].append(place(tt, x, y, z, a))
        col.append(place(box((0, 0, 0.6), (0.08, 0.62, 1.2)), x, y, z, a))
    for x, y, r, h, colour in Q.get("bushes", []):
        z = float(np.interp(np.hypot(x - cx, y - cy), *Q["profile"])) - 0.1
        b = np.array(ball((0, 0, 0), 1.0, 7, 4)) * [r, r, h / 2] + [x, y, z + h / 2]
        parts[colour].append(b)
    if "board" in Q:
        x, y = Q["board"]
        z = float(np.interp(np.hypot(x - cx, y - cy), *Q["profile"]))
        a = np.arctan2(y - cy, x - cx)
        sign = box((0.0, 0, 1.85), (0.06, 1.3, 1.0))
        posts = box((0.0, -0.6, 1.2), (0.06, 0.06, 2.4)) + box((0.0, 0.6, 1.2), (0.06, 0.06, 2.4))
        parts["sign_white"].append(place(sign, x, y, z, a))
        parts["mast_grey"].append(place(posts, x, y, z, a))
        col.append(place(box((0.0, 0, 1.2), (0.1, 1.3, 2.4)), x, y, z, a))
    print(f"  roundabout dome {Zr[-1].mean():.2f} ... {zc:.2f}, mast {Q['mast_height']} m, {len(angles)} chevron signs, {len(Q.get('bushes', []))} bushes")


def bridge(parts, col):
    """Sidewalks, cycle lanes, kerbs, railings and slab of the Jedlik bridge."""
    B = BRIDGE
    o, u = np.array(B["o"]), np.array(B["u"])
    v = np.array([-u[1], u[0]])
    ss = np.linspace(*B["s"], 13)      # 5.5 m pieces: at most 1 mm off the curve

    def P(s, w, z):
        return [*(o + s * u + w * v), z]

    def strip(w0, w1, z_of, colour, top=True):
        """Surface between offsets w0(s), w1(s) at height z_of(s), as a triangle strip."""
        t = []
        for a, b in zip(ss[:-1], ss[1:]):
            q = [P(a, w0(a), z_of(a)), P(b, w0(b), z_of(b)), P(b, w1(b), z_of(b)), P(a, w1(a), z_of(a))]
            t += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
        t = np.array(t)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
        flip = (n < 0) if top else (n > 0)
        t[flip] = t[flip][:, [0, 2, 1]]
        parts[colour].append(t)
        return t

    def wall(w_of, z0, z1, colour, out):
        """Vertical face along w_of(s) from z0(s) to z1(s), facing direction out (+1: +w)."""
        t = []
        for a, b in zip(ss[:-1], ss[1:]):
            q = [P(a, w_of(a), z0(a)), P(b, w_of(b), z0(b)), P(b, w_of(b), z1(b)), P(a, w_of(a), z1(a))]
            tri = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            nrm = np.cross(np.subtract(tri[0][1], tri[0][0]), np.subtract(tri[0][2], tri[0][0]))
            if np.dot(nrm[:2], v) * out < 0:
                tri = [[r[0], r[2], r[1]] for r in tri]
            t += tri
        parts[colour].append(np.array(t))
        return np.array(t)

    rails = []
    for k, S in enumerate(B["sides"]):
        side = -1 if k == 0 else 1  # outward direction in w
        a, b = S["rail"]
        rail = lambda s, a=a, b=b: a + b * s
        kerb = lambda s, a=a, b=b, W=S["width"], side=side: a + b * s - side * W
        zs = lambda s, c=S["z"]: np.polyval(c, s)
        zroad = lambda s, zs=zs: zs(s) - B["kerb"]
        l0, l1 = B["lane"]
        lane0 = lambda s, kerb=kerb, side=side, l0=l0: kerb(s) + side * l0
        lane1 = lambda s, kerb=kerb, side=side, l1=l1: kerb(s) + side * l1
        top = lambda s, zs=zs: zs(s) + 0.005
        strip(kerb, lane0, zs, "walk")
        strip(lane0, lane1, top, "cycle")
        strip(lane1, rail, zs, "walk")
        col.append(strip(kerb, rail, zs, "walk"))
        wall(kerb, lambda s, zroad=zroad: zroad(s) - 0.05, zs, "concrete", -side)  # kerb face
        wall(rail, lambda s, zroad=zroad: zroad(s) - 1.1, zs, "concrete", side)  # fascia of the deck edge
        rails.append((rail, zs, side))
    # slab under the roadway (covers the water where the ground deck is narrower than the bridge)
    zmid = lambda s: np.polyval(B["sides"][0]["z"], s) - B["kerb"] - 0.06
    w0 = lambda s: B["sides"][0]["rail"][0] + B["sides"][0]["rail"][1] * s
    w1 = lambda s: B["sides"][1]["rail"][0] + B["sides"][1]["rail"][1] * s
    strip(w0, w1, lambda s: zmid(s) - 1.05, "concrete", top=False)
    # railings: posts, handrail, four bars
    for rail, zs, side in rails:
        steel = []
        for s in np.arange(B["s"][0], B["s"][1] + 1e-6, B["post_step"]):
            steel += box(P(s, rail(s), zs(s) + B["rail_h"] / 2), (0.06, 0.06, B["rail_h"]))
        for h, size in ((B["rail_h"], 0.07), (0.3, 0.025), (0.5, 0.025), (0.7, 0.025), (0.9, 0.025)):
            for a, b in zip(ss[:-1], ss[1:]):
                p0, p1 = np.array(P(a, rail(a), zs(a) + h)), np.array(P(b, rail(b), zs(b) + h))
                d = p1 - p0
                L = np.linalg.norm(d)
                yaw, pitch = np.arctan2(d[1], d[0]), np.arcsin(d[2] / L)
                c, s_, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
                R = np.array([[c * cp, -s_, -c * sp], [s_ * cp, c, -s_ * sp], [sp, 0, cp]])
                steel += list(np.array(box((0, 0, 0), (L, size, size))) @ R.T + (p0 + p1) / 2)
        parts["steel"].append(np.array(steel))
        n0 = len(parts["concrete"])
        col.append(wall(rail, zs, lambda s, zs=zs: zs(s) + B["rail_h"], "concrete", side))  # railing as a thin wall
        parts["concrete"].pop(n0)  # (collision only)
    print(f"  bridge  s {B['s'][0]} ... {B['s'][1]}, sidewalks {B['sides'][0]['width']} / {B['sides'][1]['width']} m, railings both sides")


def split(poly, a, b):
    """Polygon (rows: x y z nx ny nz) -> parts left and right of the line a -> b."""
    s = (b[0] - a[0]) * (poly[:, 1] - a[1]) - (b[1] - a[1]) * (poly[:, 0] - a[0])
    s = np.where(np.abs(s) < 1e-7, 0, s)
    L, R = [], []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if s[i] >= 0:
            L.append(poly[i])
        if s[i] <= 0:
            R.append(poly[i])
        if s[i] * s[j] < 0:
            q = poly[i] + (poly[j] - poly[i]) * s[i] / (s[i] - s[j])
            L.append(q)
            R.append(q)
    return (np.array(L) if len(L) > 2 else None), (np.array(R) if len(R) > 2 else None)


def cut(tri, rings):
    """-> pieces outside, pieces inside of the convex rings."""
    out, inner = [tri], []
    for ring in rings:
        r = np.array(ring)
        if ((r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]).sum()) < 0:
            r = r[::-1]
        rest = []
        for p in out:
            for a, b in zip(r, np.roll(r, -1, axis=0)):
                p, q = split(p, a, b)
                if q is not None:
                    rest.append(q)
                if p is None:
                    break
            if p is not None:
                inner.append(p)
        out = rest
    return out, inner


def slab(parts, col, colour, p, q, w, h0, h1, solid=True):
    """Box of width w over the line p -> q (x, y, z), from z + h0 to z + h1, no bottom face."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p)[:2] / np.hypot(*(q - p)[:2])
    n = np.array([-d[1], d[0], 0]) * w / 2
    c = [p - n, q - n, q + n, p + n]
    lo, hi = np.array([0, 0, h0]), np.array([0, 0, h1])
    t = [[c[0] + hi, c[1] + hi, c[2] + hi], [c[0] + hi, c[2] + hi, c[3] + hi]]
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        t += [[a + lo, b + lo, b + hi], [a + lo, b + hi, a + hi]]
    parts[colour].append(np.array(t))
    if solid:
        col.append(np.array(t))


def square(parts, col):
    """Square in front of the Management Campus."""
    from simplify_road import simplify
    S = SQUARE
    V, F = read_obj(ENTRANCE["mesh"])
    T = V[F]
    lo, hi = np.concatenate(S["paving"]).min(0), np.concatenate(S["paving"]).max(0)
    T = T[(T[:, :, :2].max(1) > lo).all(1) & (T[:, :, :2].min(1) < hi).all(1)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    pieces = []
    for t in T[n[:, 2] > 1e-6]:                 # ground inside the paving, without the lawns
        for p in cut(t, S["paving"])[1]:
            tri = [p[[0, i, i + 1]] for i in range(1, len(p) - 1)]
            pieces += [r[[0, i, i + 1]] for q in tri for r in cut(q, S["lawns"])[0] for i in range(1, len(r) - 1)]
    P = np.array(pieces)
    v, idx = np.unique(np.round(P.reshape(-1, 3), 2), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    a, b = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    f = f[a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 1e-4]
    g = simplify(v, f, tol=0.03, edge=0.03)
    parts["paving"].append(v[g] + [0, 0, 0.10])
    mesh = read_ground(ENTRANCE["mesh"])

    def z(p):
        return float(mesh([p[0]], [p[1]])[0])

    def at(p):
        return p[0], p[1], z(p) + 0.08

    for p, q, w, h, c in S["hedges"] + S["long"]:
        slab(parts, col, c, at(p), at(q), w, -0.3, h)
    for x, y, r, h, c in S["pods"] + [(x, y, 0.3, 1.0, "sign_white") for x, y in S["bins"]]:
        k = z((x, y)) + 0.08
        t = prism_y(x, y, k - 0.2, k + h, r, 8)
        w = [(x + r * np.cos(u), y + r * np.sin(u), k + h) for u in np.arange(8) * np.pi / 4]
        t += [[w[0], w[i], w[i + 1]] for i in range(1, 7)]
        parts[c].append(np.array(t))
        col.append(np.array(t))
    # bench with the seated statue
    p, q = (np.array(at(p)) for p in S["statue"])
    slab(parts, col, "bronze", p, q, 0.45, 0.38, 0.46)
    for u in (0.08, 0.92):
        slab(parts, col, "bronze", p + (u - 0.02) * (q - p), p + (u + 0.02) * (q - p), 0.4, -0.1, 0.38)
    e = (q - p) / np.linalg.norm(q - p)
    front = np.array([e[1], -e[0], 0])
    m = p + 0.68 * (q - p)
    for c, along, w, h0, h1 in ((m - front * 0.05, 0.5, 0.3, 0.46, 1.1), (m - front * 0.05, 0.22, 0.24, 1.14, 1.42),
                                (m + front * 0.2, 0.42, 0.5, 0.42, 0.6), (m + front * 0.42, 0.42, 0.14, -0.05, 0.6)):
        slab(parts, col, "bronze", c - e * along / 2, c + e * along / 2, w, h0, h1)
    for x, y in S["lamps"]:
        k = z((x, y))
        t = np.array(prism_y(x, y, k, k + 3.7, 0.06, 4))
        parts["lamp"].append(t)
        col.append(t)
        r = [[(x + w * c, y + w * s, k + h) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))] for w, h in ((0.08, 3.65), (0.3, 4.05))]
        parts["seat"].append(np.array([t for i in range(4) for j in [(i + 1) % 4] for t in ([r[0][i], r[0][j], r[1][j]], [r[0][i], r[1][j], r[1][i]])]))
        parts["lamp"].append(np.array([[r[1][0], r[1][1], r[1][2]], [r[1][0], r[1][2], r[1][3]]]))
    p, q, w, h = S["column"]
    slab(parts, col, "flag_blue", at(p), at(q), w, -0.2, h)
    x, y = S["mailbox"]
    slab(parts, col, "lamp", at((x - 0.06, y)), at((x + 0.06, y)), 0.12, -0.2, 0.9)
    slab(parts, col, "post_red", at((x - 0.25, y)), at((x + 0.25, y)), 0.4, 0.9, 1.6)

    def quad(colour, pts, both=False, solid=False):
        t = [[pts[0], pts[1], pts[2]], [pts[0], pts[2], pts[3]]]
        t += [[r[0], r[2], r[1]] for r in t] if both else []
        parts[colour].append(np.array(t, float))
        if solid:
            col.append(np.array(t, float))

    def frame(p, q, d):
        p, q = np.array(p), np.array(q)
        e = (q - p) / np.hypot(*(q - p))
        o = np.array([e[1], -e[0]]) * d
        return lambda s, t, h: (*(p + e * s + o * t), h), np.hypot(*(q - p))

    # canopy with four posts, tables with benches
    K = S["canopy"]
    A, L = frame(K["p"], K["q"], 1)
    d, top = K["depth"], K["z"]
    quad("canvas", [A(0, d, top), A(L, d, top), A(L, 0, top + 0.25), A(0, 0, top + 0.25)], both=True, solid=True)
    quad("canvas", [A(0, d, top - 0.35), A(L, d, top - 0.35), A(L, d, top), A(0, d, top)], both=True)
    quad("lamp", [A(L * 0.34, d + 0.02, top - 0.24), A(L * 0.66, d + 0.02, top - 0.24), A(L * 0.66, d + 0.02, top - 0.11), A(L * 0.34, d + 0.02, top - 0.11)])
    for s in np.linspace(0.1, L - 0.1, 4):
        x, y, _ = A(s, d - 0.1, 0)
        t = np.array(prism_y(x, y, z((x, y)), top, 0.06, 4))
        parts["frame"].append(t)
        col.append(t)
    for s, t in S["tables"]:
        a, b = A(s - 0.5, t, 0), A(s + 0.5, t, 0)
        slab(parts, col, "roof", at(a), at(b), 0.8, 0.68, 0.74)
        slab(parts, col, "frame", at(A(s - 0.06, t, 0)), at(A(s + 0.06, t, 0)), 0.12, 0, 0.68)
        for w in (-0.7, 0.7):
            slab(parts, col, "frame", at(A(s - 0.5, t + w, 0)), at(A(s + 0.5, t + w, 0)), 0.3, 0.0, 0.45)
    # bike shelter: leaning frame with a glass roof
    c = [np.array(p) for p in S["shelter"]]
    k = min(z(p) for p in c) + 0.08
    hh = (1.95, 2.55, 2.55, 1.95)
    quad("glass", [(*c[i], k + hh[i]) for i in range(4)], both=True, solid=True)
    quad("glass", [(*c[0], k + 0.3), (*c[3], k + 0.3), (*c[3], k + 1.95), (*c[0], k + 1.95)], both=True, solid=True)
    for i in range(4):
        t = np.array(prism_y(*c[i], k - 0.2, k + hh[i], 0.07, 4))
        parts["seat"].append(t)
        col.append(t)
        j = (i + 1) % 4
        slab(parts, col, "seat", (*c[i], k + hh[i]), (*c[j], k + hh[j]), 0.12, -0.06, 0.05, solid=False)
    # glass porch of the post office
    K = S["porch"]
    A, L = frame(K["p"], K["q"], 1)
    d, (za, zb) = K["depth"], K["z"]
    g = z(A(L / 2, d, 0)[:2]) - 0.1
    quad("warm_glass", [A(0, d, g), A(L, d, g), A(L, d, za), A(0, d, za)], solid=True)
    quad("porch_green", [A(-0.1, d + 0.15, za), A(L + 0.1, d + 0.15, za), A(L + 0.1, -0.1, zb), A(-0.1, -0.1, zb)], both=True, solid=True)
    for s, sg in ((0, 1), (L, -1)):             # ends with their green frame
        quad("warm_glass", [A(s, 0, g), A(s, d, g), A(s, d, za), A(s, 0, zb)][::sg], solid=True)
        x = s - 0.03 * sg
        for t in (0.0, 0.62, d - 0.1):
            quad("porch_green", [A(x, t, g), A(x, t + 0.1, g), A(x, t + 0.1, za), A(x, t, za)][::sg])
        for h in (g + 0.1, g + 0.95, za - 0.12):
            quad("porch_green", [A(x, 0, h), A(x, d, h), A(x, d, h + 0.1), A(x, 0, h + 0.1)][::sg])
    for s in np.linspace(0, L, 6):
        quad("porch_green", [A(s - 0.06, d + 0.03, g), A(s + 0.06, d + 0.03, g), A(s + 0.06, d + 0.03, za), A(s - 0.06, d + 0.03, za)])
    for h in (g + 0.1, g + 0.95, za - 0.12):
        quad("porch_green", [A(0, d + 0.03, h), A(L, d + 0.03, h), A(L, d + 0.03, h + 0.1), A(0, d + 0.03, h + 0.1)])
    print(f"  square of the Management Campus: paving {len(g and parts['paving'][-1])} triangles, {len(S['hedges'])} hedges, "
          f"{len(S['pods'])} round seats, {len(S['tables'])} tables")


def entrance(parts, col, ground):
    """Ramp, walls, railings, stair, sign and flags in front of Igazgatasi epulet."""
    E = ENTRANCE

    def face(colour, pts, solid=True, both=False):
        """Flat polygon (fan), front side counterclockwise."""
        pts = [np.asarray(q, float) for q in pts]
        t = [[pts[0], pts[i], pts[i + 1]] for i in range(1, len(pts) - 1)]
        t += [[x[0], x[2], x[1]] for x in t] if both else []
        parts[colour].append(np.array(t))
        if solid:
            col.append(np.array(t))

    def bar(colour, p, q, w, h0, h1, solid=True, ends=True):
        """Upright slab of thickness w over the line p -> q (x, y, z), from z + h0 to z + h1."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = (q - p)[:2] / np.hypot(*(q - p)[:2])
        n = np.array([-d[1], d[0], 0]) * w / 2
        lo, hi = np.array([0, 0, h0]), np.array([0, 0, h1])
        L, R = (p + n, q + n), (p - n, q - n)
        face(colour, [L[0] + hi, R[0] + hi, R[1] + hi, L[1] + hi], solid)
        face(colour, [R[0] + lo, R[1] + lo, R[1] + hi, R[0] + hi], solid)
        face(colour, [L[1] + lo, L[0] + lo, L[0] + hi, L[1] + hi], solid)
        if ends:
            face(colour, [L[0] + lo, R[0] + lo, R[0] + hi, L[0] + hi], solid)
            face(colour, [R[1] + lo, L[1] + lo, L[1] + hi, R[1] + hi], solid)

    a, b, c = (np.array(E[k]) for k in "abc")
    B = [np.array(q) for q in E["back"]]
    at = lambda q, z: (q[0], q[1], z)  # noqa: E731
    z = lambda q: float(ground(q[:2])[0])  # noqa: E731
    # paving: level start, ramp along the street, turning place, ramp to the entrance
    y0 = E["start_y"]
    s0, s1 = (B[0][0], y0), (a[0], y0)
    face("walk", [at(s0, z(s0) + 0.04), at(s1, z(s1) + 0.04), at(a, a[2]), at((B[0][0], a[1]), a[2])])
    face("walk", [at((B[0][0], a[1]), a[2]), at(a, a[2]), at((a[0], -146.8), a[2]), at(B[1], a[2])])
    face("walk", [at(a, a[2]), b, at(B[2], b[2] - 0.03), at((a[0], -146.8), a[2])])
    face("walk", [b, at(B[3], b[2] + 0.03), at(B[2], b[2] - 0.03)])
    face("walk", [b, c, at(B[4], c[2] - 0.02), at(B[3], b[2] + 0.03)])
    # paving between the street and the front wall, down to the foot of the stair
    mesh = read_ground(E["mesh"])

    def level(q):
        """Ground beside q: highest of five points, some of them may lie on the cut edge or in the cut."""
        d = 0.06 * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
        return np.max([np.ma.filled(mesh(q[:, 0] + x, q[:, 1] + y), -99.0) for x, y in d], axis=0)

    def on(q, h):
        return np.c_[q, level(np.asarray(q)) + h]

    f = np.linspace(0, 1, 10)[:, None]
    p0, p1 = a[:2] + f * (np.array([-101.5, -147.0]) - [0.25, 0.6] - a[:2]), np.array([a[0], y0 + 0.1]) + f * [12.6, 1.35]
    p0[1:-1, 1] = a[1] + (p0[1:-1, 0] - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    p0[-1] = (-101.53, -146.97)
    g0, g1 = on(p0, 0.1), on(p1, 0.1)
    for i in range(len(f) - 1):
        face("walk", [g1[i], g1[i + 1], g0[i + 1], g0[i]], solid=False)
    # ... and from the top of ramp and stair to the footpath
    top = on(np.array([(-109.0, -138.4), (-106.33, -136.92), (-107.3, -133.4), (-110.4, -133.8)]), 0.1)
    face("walk", top, solid=False)
    # walls: behind the ramp (its height is absolute), in front of it and along the stair (0.12 m above the paving)
    for p, q in zip(B[:-1], B[1:]):
        p_, q_ = at(p, 0), at(q, 0)
        n0 = len(parts["concrete"])
        bar("concrete", p_, q_, 0.25, -0.9, 1.0)
        for lst in (parts["concrete"][n0:], col[-5:]):      # tops at the measured heights
            for t in lst:
                m = t[:, :, 2] > 0.5
                u = np.clip(((t[:, :, :2] - p[:2]) @ (q[:2] - p[:2])) / ((q[:2] - p[:2]) ** 2).sum(), 0, 1)
                t[:, :, 2] = np.where(m, p[2] + u * (q[2] - p[2]), t[:, :, 2])
    bar("concrete", a, b, 0.25, -1.2, 0.12)
    bar("concrete", b, c, 0.25, -1.2, 0.12)
    for p, q in ((a, b), (b, c)):
        for h in (0.5, 0.9):
            bar("rail", p, q, 0.05, h, h + 0.05, solid=False, ends=False)
        n = 6
        for u in np.linspace(0.02, 0.98, n):
            m = p + u * (q - p)
            parts["rail"].append(np.array(prism_y(m[0], m[1], m[2] + 0.1, m[2] + 0.92, 0.04, 3)))
        face("rail", [p + [0, 0, .1], q + [0, 0, .1], q + [0, 0, .95], p + [0, 0, .95]], both=True)
        parts["rail"].pop()             # (collision only)
    # lawn between the wall tops and the ground behind them
    O = [at(q, z(q) + 0.02) for q in E["lawn"]]
    W = [at(q, q[2] - 0.04) for q in B]
    face("lawn", [W[1], W[2], O[1], O[0]])
    face("lawn", [W[2], W[3], O[1]])
    face("lawn", [W[3], W[4], O[2], O[1]])
    # stair: long treads along the diagonal
    S = E["stair"]
    d = (c - b)[:2]
    length = np.hypot(*d)
    d /= length
    n = np.array([d[1], -d[0]])
    P = lambda s, w, z_: (*(b[:2] + d * s + n * w), z_)  # noqa: E731
    ss = np.r_[np.linspace(S["first"], length, S["steps"] + 1)]
    zz = np.linspace(*S["z"], S["steps"] + 1)
    face("walk", [P(0, 0, zz[0]), P(0, S["width"], zz[0]), P(ss[0], S["width"], zz[0]), P(ss[0], 0, zz[0])])
    for k in range(S["steps"]):
        t, h0, h1, w = ss[k], zz[k], zz[k + 1], S["width"]
        face("concrete", [P(t, 0, h0), P(t, w, h0), P(t, w, h1), P(t, 0, h1)])
        face("walk", [P(t, 0, h1), P(t, w, h1), P(ss[k + 1], w, h1), P(ss[k + 1], 0, h1)])
        # outer side: from below up to the tread, or to the ground where that is higher
        g = level(np.array([P(s_, w + 0.03, 0)[:2] for s_ in (t, ss[k + 1])])) + 0.02
        face("concrete", [P(t, w, zz[0] - 0.8), P(ss[k + 1], w, zz[0] - 0.8), P(ss[k + 1], w, max(h1, g[1])),
                          P(t, w, max(h1, g[0]))], both=True)
    # sign: concrete block with a dark panel, the logo and two lines of text as bars
    G = E["sign"]
    p, q = np.array(G["p"]), np.array(G["q"])
    bar("concrete", at(p, 0), at(q, 0), G["thick"], *G["z"])
    u = (q - p) / np.hypot(*(q - p))
    m = np.array([u[1], -u[0]]) * G["thick"] / 2        # towards the street
    L = np.hypot(*(q - p))
    Q = lambda s, z_, o: (*(p + u * s + m * (1 + o / np.hypot(*m))), z_)  # noqa: E731
    for colour, s0, s1, z0, z1, o in (("navy", .35, L - .35, .85, 1.75, .02), ("teal", .7, 1.2, 1.1, 1.5, .04),
                                      ("sign_white", 1.45, L - .75, 1.36, 1.5, .04), ("sign_white", 1.45, L - .95, 1.12, 1.26, .04)):
        face(colour, [Q(s0, z0, o), Q(s1, z0, o), Q(s1, z1, o), Q(s0, z1, o)], solid=False)
    # flags hanging at the poles: university, Hungary, European Union
    fw, fh = E["flag"]
    top = E["pole_top"] - 0.25
    FL = [[("sign_white", 0, 1, 0, 1), ("teal", .3, .7, .55, .85), ("navy", .25, .75, .3, .4)],
          [("flag_red", 0, 1 / 3, 0, 1), ("sign_white", 1 / 3, 2 / 3, 0, 1), ("flag_green", 2 / 3, 1, 0, 1)],
          [("flag_blue", 0, 1, 0, 1), ("flag_gold", .35, .65, .42, .58)]]
    for pole, flag in zip(E["poles"], FL):
        t = np.array(prism_y(pole[0], pole[1], z(pole) - 0.2, E["pole_top"], 0.06, 4))
        parts["steel"].append(t)
        col.append(t)
        for colour, x0, x1, y0, y1 in flag:
            for sg in (1, -1):          # both sides; the emblems lie 1 cm in front of the cloth
                o = np.array([u[1], -u[0]]) * sg * (0.01 if (x0, y1) != (0, 1) and y1 != 1 else 0)
                k = [(*(np.array(pole) + u * (0.06 + fw * x) + o), top - fh * (1 - y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                face(colour, k[::sg], solid=False)
    print(f"  entrance of Igazgatasi epulet: ramp, {S['steps']} steps, sign, {len(FL)} flags")


def yard(parts, col, ground):
    """Bank, floor and small objects of the yard between the laboratories and Uveges."""
    def poly(colour, pts, solid=True, both=False):
        t = [[pts[0], pts[i], pts[i + 1]] for i in range(1, len(pts) - 1)]
        t += [[r[0], r[2], r[1]] for r in t] if both else []
        parts[colour].append(np.array(t, float))
        if solid:
            col.append(np.array(t, float))

    z = lambda p: float(ground(p[:2])[0])  # noqa: E731
    for colour, Q in (("turf", Y.BANK), ("yard", Y.FLOORS)):
        for q in Q:
            p = [(x, y, z((x, y)) if h is None else h) for x, y, h in q]
            # the diagonal that bulges upwards less: the bank is slightly hollow at its corner
            poly(colour, p if p[0][2] + p[2][2] <= p[1][2] + p[3][2] else p[1:] + p[:1])
            poly(colour, [(x, y, h - 0.25) for x, y, h in p], solid=False)      # behind the joints
    # upright faces between the bank or the stair and the ground, which is a little higher there
    H = lambda p: (*p[:2], z(p) if p[2] is None else p[2])  # noqa: E731
    edges = [("turf", H(p), H(q)) for p, q in zip(Y.SOUTH[0][:-1], Y.SOUTH[0][1:])] + [("concrete", Y.STAIR_TOP[1], Y.STAIR_TOP[0])]
    for colour, p, q in edges:
        r = np.linspace(p, q, 4) - [0, 0.03 if colour == "turf" else 0, 0]
        for a, b in zip(r[:-1], r[1:]):
            poly(colour, [(*a[:2], a[2] - 0.5), (*b[:2], b[2] - 0.5), (*b[:2], max(z(b) + 0.04, b[2])), (*a[:2], max(z(a) + 0.04, a[2]))],
                 both=True, solid=False)
    # carport: roof, edge, posts, two tanks
    K = Y.CARPORT
    r = [(x, y, K["z"][int(i > 1)]) for i, (x, y) in enumerate(K["ring"])]
    poly("seat", r, both=True)
    for a, b in zip(r, r[1:] + r[:1]):
        poly("seat", [(*a[:2], a[2] - 0.18), (*b[:2], b[2] - 0.18), b, a], solid=False, both=True)
    for i, j, u in ((0, 1, 0), (0, 1, .5), (1, 2, 0), (2, 3, 0), (2, 3, .5), (3, 0, 0)):
        a = np.array(r[i]) * (1 - u) + np.array(r[j]) * u
        c = a + (np.mean(r, axis=0) - a) * 0.04
        t = np.array(prism_y(c[0], c[1], K["foot"], a[2], 0.07, 4))
        parts["frame"].append(t)
        col.append(t)
    R, zc = K["tank"]
    for p, q in K["tanks"]:
        p, q = np.array(p), np.array(q)
        e = (q - p) / np.hypot(*(q - p))
        ring = [[(*(m + np.array([-e[1], e[0]]) * R * np.cos(t)), zc + R * np.sin(t)) for t in np.arange(8) * np.pi / 4] for m in (p, q)]
        for i in range(8):
            j = (i + 1) % 8
            poly("tank", [ring[0][i], ring[1][i], ring[1][j], ring[0][j]][::-1])
        poly("tank", ring[0][::-1])
        poly("tank", ring[1])
    for p, q, w, top in Y.WALLS:
        slab(parts, col, "concrete", (*p, 0), (*q, 0), w, -0.8, top)
    p, q, w, h = Y.SLAB
    slab(parts, col, "concrete", (*p, h), (*q, h), w, -0.35, 0.3)
    # bicycle rack: two rails and slanted hoops, flat
    K = Y.RACK
    p, q = np.array(K["p"]), np.array(K["q"])
    e = (q - p) / np.hypot(*(q - p))
    o = np.array([e[1], -e[0]])
    if o[1] < 0:
        o = -o                          # away from the wall
    A = lambda m, d, h: (*(m + o * d), K["z"] + h)  # noqa: E731
    for d, h in ((1.05, 0.9), (0.5, 0.42)):
        poly("frame", [A(p, d, h), A(q, d, h), A(q, d, h + 0.07), A(p, d, h + 0.07)], solid=False, both=True)
    for u in np.linspace(0, 1, K["bars"]):
        m = p + (q - p) * u
        k = [(m - e * 0.04, 0.0), (m + e * 0.04, 0.0), (m, 0.07)]      # three-sided bar
        for (a, i), (b, j) in zip(k, k[1:] + k[:1]):
            poly("frame", [A(a, i, 0), A(b, j, 0), A(b, 1.1 + j, 0.95), A(a, 1.1 + i, 0.95)], solid=False, both=True)
    col.append(np.array(box((*(p + q) / 2, K["z"] + 0.4), (abs(q - p)[0], 0.5, 0.8))))
    for x0, y, x1 in Y.LINES:           # parking lines, square to the bank
        s = np.tan(np.radians(Y.STAIR["yaw"]))
        h = lambda x: -1.90 + 0.045  # noqa: E731
        c = [(x0, y - .06), (x1, y - .06 + s * (x1 - x0)), (x1, y + .06 + s * (x1 - x0)), (x0, y + .06)]
        poly("sign_white", [(a, b, h(a)) for a, b in c], solid=False)
    x, y, h = Y.LAMP
    g = z((x, y))
    t = np.array(prism_y(x, y, g, g + h, 0.08, 4))
    parts["mast_grey"].append(t)
    col.append(t)
    slab(parts, col, "mast_grey", (x, y, g + h), (x + 1.3, y - 0.3, g + h + 0.15), 0.16, -0.06, 0.06, solid=False)
    x, y = Y.BIN
    g = z((x, y))
    t = np.array(prism_y(x, y, g - 0.1, g + 1.05, 0.3, 6)
                 + [[(x + .3 * np.cos(u), y + .3 * np.sin(u), g + 1.05) for u in (0, i * np.pi / 3, (i + 1) * np.pi / 3)] for i in range(1, 5)])
    parts["bin_green"].append(t)
    col.append(t)
    for x, y, a, b, h in Y.BUSHES:
        parts["bush_dark"].append(np.array(dome(a, b, h, 8, 2)) + [x, y, -0.95])
    x, y, r, g = Y.SHRUB                # tree with a low crown at the lane
    parts["crown"].append(np.array(ball((x, y, g + 3.4), r, 7, 4)))
    t = np.array(prism_y(x, y, g, g + 1.6, 0.12, 4))
    parts["trunk"].append(t)
    col.append(t)
    x, y, r, zc, h = Y.LOW_CROWN
    parts["crown"].append(np.array(ball((0, 0, 0), 1.0, 9, 6)) * [r, r, h] + [x, y, zc])
    print(f"  yard at Uveges: bank {2 * len(Y.BANK)}, floor {2 * len(Y.FLOORS)} triangles, carport, rack, walls")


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


def car_park(parts, col, surface):
    """Lines, hedges and waste shed in front of the dormitory; surface: height of the ground mesh."""
    z = lambda p: float(np.ravel(surface(p[0], p[1]))[0])  # noqa: E731
    for a, b in D.LINES:
        a, b = np.array(a), np.array(b)
        w = np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a)) * 0.06
        r = np.linspace(a, b, 3)                # two pieces, they follow the slope
        for p, q in zip(r[:-1], r[1:]):
            c = [(*k, z(k) + 0.06) for k in (p - w, q - w, q + w, p + w)]
            parts["sign_white"].append(np.array([c[:3], [c[0], c[2], c[3]]]))
    for a, b, w in D.HEDGES:
        slab(parts, col, "bush_dark", (*a, z(a)), (*b, z(b)), w, -0.4, D.HEDGE)
    K = D.SHED
    h = min(z(K["p"]), z(K["q"]))
    slab(parts, col, "lamp", (*K["p"], h), (*K["q"], h), K["width"], -0.4, K["height"])
    print(f"  car park at the dormitory: {len(D.LINES)} lines, {len(D.HEDGES)} hedges, shed")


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
    z0, z1 = q["z"]
    us = q["bottom"] - run * (np.arange(q["steps"]) + 0.5)
    zt = z0 + (z1 - z0) * (np.arange(q["steps"]) + 1) / q["steps"]
    zb = z0 - 0.6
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
    print(f"  stair   {q['steps']} steps {run:.2f} m, {(zt[-1] - zt[0]) / (q['steps'] - 1):.3f} m high, z {z0:.2f} ... {zt[-1]:.2f}")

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
    # roundabout island
    I = ISLAND
    zi = I["top"]
    for x, y, r in I["trees"]:
        zi = max(I["top"], float(ground((x, y))[0]))  # the 1 m ground grid rounds the island up
        zc = zi + 2.7
        parts["crown"].append(np.array(ball((x, y, zc), r)))
        parts["trunk"].append(np.array(prism_y(x, y, zi - 0.1, zc - r + 0.2, 0.09)))
        col.append(np.array(prism_y(x, y, zi - 0.1, zc, 0.12)))
    mx, my = I["mast"]
    zi = max(I["top"], float(ground((mx, my))[0]))
    mast = prism_y(mx, my, zi - 0.1, zi + I["mast_height"], 0.16, 8)
    parts["mast"].append(np.array(mast))
    col.append(np.array(mast))
    lamps = []
    for k in range(4):
        a = np.radians(45 + 90 * k)
        lamps += box((mx + 0.55 * np.cos(a), my + 0.55 * np.sin(a), zi + I["mast_height"] + 0.1), (0.7, 0.7, 0.22))
    lamps += box((mx, my, zi + I["mast_height"] - 0.05), (0.9, 0.12, 0.12)) + box((mx, my, zi + I["mast_height"] - 0.05), (0.12, 0.9, 0.12))
    parts["lamp"].append(np.array(lamps))
    column = box((mx - 0.55, my, zi + 1.6), (0.25, 0.9, 3.4))  # sign column beside the mast
    parts["sign_white"].append(np.array(column))
    col.append(np.array(column))
    for x, y in I["signs"]:
        yaw = np.arctan2(y - I["centre"][1], x - I["centre"][0])
        zi = max(I["top"], float(ground((x, y))[0]))
        for k, t in chevron().items():
            parts[k].append(place(t, x, y, zi, yaw))
        col.append(place(box((0, 0, 0.6), (0.08, 0.62, 1.2)), x, y, zi, yaw))
    print(f"  island  {len(I['trees'])} ball trees, mast {I['mast_height']} m, {len(I['signs'])} chevron signs, island top {I['top']:.2f} "
          f"(ground mesh {float(ground(I['centre'])[0]):.2f})")
    # roundabouts Spar and Sziget: island, kerb, mast, chevron signs, bushes, board
    for Q in (SPAR, SZIGET):
        roundabout(Q, parts, col, ground, place)
    bridge(parts, col)
    entrance(parts, col, ground)
    square(parts, col)
    yard(parts, col, ground)
    car_park(parts, col, read_ground(os.path.join(models, "campus_gyor_ground", "meshes", "ground.obj")))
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
        """OBJ with shared vertices and flat normals."""
        v, vn, faces, count = {}, {}, [], 0
        for k, T in groups:
            faces.append(f"usemtl {k}\n" if mtl else "")
            for t in np.round(T, 3) + 0.0:
                m = np.cross(t[1] - t[0], t[2] - t[0])
                length = np.linalg.norm(m)
                if length < 1e-7:
                    continue
                j = vn.setdefault(tuple(np.round(m / length, 3) + 0.0), len(vn) + 1)
                faces.append("f " + " ".join(f"{v.setdefault(tuple(q), len(v) + 1)}//{j}" for q in t) + "\n")
                count += 1
        with open(path, "w") as f:
            f.write("# generated by generate_street_details.py (map frame, metres)\n" + (f"mtllib {mtl}\n" if mtl else "") + "o street\n")
            f.write("".join("v %g %g %g\n" % q for q in v) + "".join("vn %g %g %g\n" % q for q in vn) + "".join(faces))
        return count

    mesh = os.path.join(args.out_dir, "meshes")
    os.makedirs(mesh, exist_ok=True)
    nt = write(os.path.join(mesh, "street.obj"), [(k, np.concatenate(v)) for k, v in parts.items() if v], "street.mtl")
    nc = write(os.path.join(mesh, "collision.obj"), [("c", np.concatenate(col))])
    assert "nan" not in open(os.path.join(mesh, "street.obj")).read()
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
  <description>Mounds, bus shelters, stair and wall at Uveges, roundabout islands, Jedlik bridge sidewalks and railings, entrance of Igazgatasi epulet, square of the Management Campus, yard at Uveges, car park of the dormitory.</description>
</model>
""")
    print(f"wrote {args.out_dir}: {nt} triangles, collision {nc}")


if __name__ == "__main__":
    main()
