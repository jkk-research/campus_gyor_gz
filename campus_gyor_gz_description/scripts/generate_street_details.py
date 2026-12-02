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
edge, so the stair is a little longer than the real one (its steps stay above
the ground mesh), and a grass strip joins the wall top to the ground behind it.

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
BAY, WIDTH, SPRING, CROWN = 1.53, 2.0, 2.1, 2.7
COLOURS = {"walk": (0.72, 0.71, 0.68), "cycle": (0.62, 0.25, 0.24), "steel": (0.76, 0.78, 0.80),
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
    ss = np.arange(B["s"][0], B["s"][1] + 1e-6, 1.0)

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
  <description>Mounds, bus shelters, stair and wall at Uveges, roundabout islands, Jedlik bridge sidewalks and railings.</description>
</model>
""")
    print(f"wrote {args.out_dir}: {nt} triangles, collision {nc}")


if __name__ == "__main__":
    main()
