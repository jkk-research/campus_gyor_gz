"""Paved yard between the laboratories and Uveges: outlines and small objects.

Used by cut_ground.py (colours the ground, cuts the hole for the bank),
generate_street_details.py (bank, stair, carport, racks, ...) and
generate_sidewalks.py (no footpath strips on the paving).

Outlines after the lidar: paving reflects much less than grass. Heights: the 1 m ground
grid smooths the foot of the bank and the retaining walls by up to 0.8 m, so BANK / FLOOR replace
it there with a few quads through measured points (z = None: height of the grid).
Looks after two photos.
"""
import numpy as np

# convex rings; islands stay grass
PAVED = [[(-132.2, -15.8), (-120.75, -14.95), (-115.5, -14.3), (-115.5, -8.0), (-118.2, -3.0), (-132.6, 0.0)],
         [(-132.6, 0.0), (-118.2, -3.0), (-118.0, 9.7), (-119.5, 12.4), (-133.5, 12.4)],
         [(-141.9, 3.0), (-132.9, 2.7), (-132.9, 12.4), (-142.9, 12.4)],
         [(-147.3, 8.9), (-132.9, 9.6), (-132.9, 24.9), (-148.8, 23.3)],
         [(-133.5, 12.4), (-113.2, 12.4), (-114.9, 25.9), (-133.8, 25.0)],
         [(-144.1, 23.9), (-114.9, 25.9), (-117.2, 49.0), (-136.0, 49.5), (-146.0, 45.0), (-145.3, 37.7)],
         [(-160.0, 41.0), (-145.0, 41.0), (-136.0, 49.4), (-160.0, 47.0)],
         [(-150.0, 37.5), (-145.0, 37.5), (-145.0, 44.0), (-150.0, 44.0)],
         [(-120.7, -15.0), (-115.5, -14.4), (-113.6, -28.0), (-113.2, -45.0), (-117.9, -45.0), (-119.3, -28.5)]]
ISLANDS = [[(-127.4, 17.0), (-126.6, 15.4), (-122.6, 12.9), (-120.0, 13.4), (-120.0, 20.5), (-121.5, 21.1), (-125.0, 20.8), (-127.2, 19.0)],
           [(-129.5, 31.0), (-129.0, 27.6), (-127.0, 26.1), (-122.3, 26.0), (-121.2, 28.0), (-124.0, 32.6), (-129.4, 32.6)],
           [(-129.4, 32.5), (-116.2, 32.5), (-117.0, 45.5), (-121.0, 47.0), (-126.5, 47.2), (-128.7, 38.0)],
           [(-144.3, 24.4), (-134.2, 24.6), (-133.7, 30.0), (-135.0, 35.0), (-138.5, 38.7), (-145.3, 38.2)]]
PAVERS = [[(-120.0, 12.7), (-113.2, 12.7), (-113.6, 16.6), (-120.0, 16.4)],
          [(-119.0, -2.4), (-115.6, -8.3), (-109.0, -7.8), (-109.0, -3.3), (-117.0, -2.4)]]
TERRACE = [[(-136.4, -11.8), (-136.7, -8.9), (-140.5, -7.0), (-146.0, -6.5), (-146.0, -14.5), (-141.0, -14.5)],
           [(-140.5, -7.0), (-141.3, -0.2), (-146.4, 0.0), (-146.0, -6.5)],
           [(-146.0, -10.2), (-141.0, -14.5), (-142.5, -24.5), (-166.0, -25.5), (-164.5, -12.2)]]
COLOURS = {"yard": (0.50, 0.49, 0.47), "pavers": (0.64, 0.62, 0.58), "terrace": (0.68, 0.66, 0.62)}

# stair (see generate_street_details.py): origin, direction down, s at top / bottom, width, offset across, z at bottom / top
STAIR = dict(o=(-133.5, -10.1), yaw=6.5, top=-2.83, bottom=2.0, width=2.55, off=0.1, steps=12, z=(-1.88, 0.14))
_c, _s = np.cos(np.radians(STAIR["yaw"])), np.sin(np.radians(STAIR["yaw"]))


def _edge(u, w, z):
    return (STAIR["o"][0] + _c * u - _s * w, STAIR["o"][1] + _s * u + _c * w, z)


# bank: rows from the foot to the lawn on top, north and south of the stair
_n = [_edge(2.0, 1.47, -1.88), _edge(-0.9, 1.47, -0.58), _edge(-2.8, 1.47, 0.13)]
_t = [_edge(2.0, -1.27, -1.87), _edge(-0.9, -1.27, -0.56), _edge(-2.8, -1.27, 0.12)]
STAIR_TOP = _t[-1], _n[-1]
NORTH = [[*_n, (-137.5, -9.2, None)],
         [(-132.1, -4.0, -1.90), (-134.6, -4.0, -0.65), (-137.0, -4.0, 0.16), (-138.6, -5.4, None)],
         [(-132.4, -1.0, -1.92), (-134.9, -1.0, -0.75), (-137.1, -1.6, 0.05), (-138.8, -5.1, None)],
         [(-132.9, 2.7, -1.88), (-135.2, 0.9, -1.05), (-137.6, -1.7, 0.08), (-139.0, -5.0, None)],
         [(-136.6, 3.0, -1.70), (-137.3, 1.0, -1.02), (-138.6, -1.8, 0.20), (-139.8, -4.9, None)],
         [(-141.75, 3.3, -1.55), (-141.65, 1.0, -0.75), (-141.35, -2.0, 0.25), (-141.1, -4.8, None)]]
SOUTH = [[(-131.2, -15.62, -1.82), (-133.9, -15.85, -0.28), (-136.2, -16.05, 0.0), (-137.2, -16.1, None)],
         [*_t, (-137.2, -11.9, None)]]
# floor in front of bank, carport and walls
FLOOR = [[[(-128.9, -12.3, None), (-131.2, -15.62, -1.82)], [(-128.9, -11.1, None), _t[0]], [(-128.9, -8.4, None), _n[0]],
          [(-128.9, -4.0, None), NORTH[1][0]], [(-128.9, -1.0, None), NORTH[2][0]], [(-129.5, 2.7, None), NORTH[3][0]]],
         [[(-121.0, -14.1, None), (-120.6, -14.70, -1.87)], [(-125.0, -13.0, None), (-126.0, -15.16, -1.82)],
          [(-128.9, -12.3, None), (-131.2, -15.62, -1.82)]],
         [[(-117.9, -42.0, None), (-116.9, -42.0, None)], [(-118.26, -38.0, -1.83), (-115.9, -37.0, None)],
          [(-119.16, -28.5, -1.85), (-116.6, -28.5, None)], [(-120.61, -14.75, -1.87), (-117.8, -14.6, None)]],
         [[(-129.5, 2.7, None), (-132.9, 2.7, -1.88), (-136.6, 3.0, -1.70), (-141.75, 3.3, -1.55)],
          [(-130.6, 6.5, None), (-132.9, 6.5, -1.90), (-136.6, 6.5, -1.82), (-142.05, 6.5, -1.75)],
          [(-131.0, 10.0, None), (-132.9, 10.0, None), (-136.6, 10.0, None), (-142.4, 10.0, None)]]]


def quads(rows):
    """Quads between neighbouring stations, counterclockwise in plan."""
    out = []
    for r, s in zip(rows[:-1], rows[1:]):
        for i in range(len(r) - 1):
            q = [r[i], r[i + 1], s[i + 1], s[i]]
            x, y = np.array([p[:2] for p in q]).T
            out.append(q if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else q[::-1])
    return out


BANK = quads(NORTH) + quads(SOUTH)
FLOORS = [q for f in FLOOR for q in quads(f)]


def _overlap(rows, lap=0.25):
    """Floor stations without the strip where the floor overlaps the ground."""
    out = []
    for i, r in enumerate(rows):
        o = []
        for j, p in enumerate(r):
            to = [q for q in r if q[2] is not None] if len(r) == 2 else []
            to = to or [q[j] for q in (rows[i - 1], rows[(i + 1) % len(rows)]) if q[j][2] is not None]
            if p[2] is None and to:
                d = np.subtract(to[0][:2], p[:2])
                p = (*(p[:2] + d * lap / np.hypot(*d)), 0.0)
            o.append(p)
        out.append(o)
    return out


# the ground meshes are open here (plan rings)
HOLE = [[p[:2] for p in q] for q in BANK + quads([_n, _t]) + [q for f in FLOOR for q in quads(_overlap(f))]]

# small objects, places from the lidar
CARPORT = dict(ring=[(-140.0, 2.75), (-133.15, 3.25), (-133.65, 9.55), (-140.6, 9.05)], z=(0.32, 0.80), foot=-1.95,
               tanks=[((-139.0, 3.9), (-139.4, 8.4)), ((-136.7, 4.1), (-137.1, 8.6))], tank=(0.8, -0.85))
WALLS = [((-141.47, -0.35), (-141.09, -4.2), 0.3, 2.45), ((-144.2, -3.7), (-144.0, -7.75), 0.3, 1.5)]
RACK = dict(p=(-129.7, -14.75), q=(-124.0, -14.25), z=-1.83, bars=9)
LINES = [(-132.0, y, -128.3) for y in (-5.8, -3.1, -0.4)]     # parking lines at the bank: x, y, x
LAMP, BIN, BUSHES = (-133.9, 9.9, 9.0), (-138.1, -14.6), [(-123.6, -16.2, 1.9, 1.1, 1.3), (-121.9, -16.6, 1.3, 1.2, 1.1)]
LOW_CROWN = (-128.4, -17.6, 2.8, 5.0, 4.0)          # the tall tree behind the wall is green almost to the ground: x, y, r, z, height / 2
SLAB, SHRUB = ((-133.7, -14.85), (-132.5, -14.75), 0.8, -0.25), (-113.6, -17.0, 2.6, -1.9)
