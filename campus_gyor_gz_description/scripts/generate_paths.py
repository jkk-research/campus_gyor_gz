#!/usr/bin/env python3
"""Path network of the pedestrians and cyclists: sidewalks, cycle paths and the places where they cross the roads.

  in   data/sidewalk_lines.json    centre lines of the sidewalks (generate_sidewalks.py)
       lanelet2 map                roads and crosswalks
  out  campus_gyor_gz_application/config/paths.json     for the traffic
       --lanelet-out map.osm       the lanelet2 map with the paths in it, everything else in it unchanged

Loose ends are led to the next path (and LINKS closes gaps by hand), the lines go round what stands in the way
and keep off the road. A path that crosses a road takes the crosswalk of the lanelet2 map, if there is one.

The paths in the lanelet2 map are made so that Autoware (1.6.0) drives as it does without them:
  * all of them are walkways, participant:... says who may use them. Any other kind of lanelet (shared_walkway,
    bicycle_lane) is a road for Autoware: who is on it is expected on a crosswalk only from 2 m on
  * none touches a road: there Autoware stops (walkway) or gives way (whatever pedestrians may use), so the crossings
    without a crosswalk in the map are left out
If the map holds paths from an earlier run, the new ones take their place.

Run it last: the heights come from the finished meshes.

  generate_paths.py [--lanelet lanelet2_map_2026_12_28.osm] [--lanelet-out map_with_paths.osm] [--plot paths.png]
"""
import argparse
import collections
import heapq
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from matplotlib.path import Path
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_street_details import BRIDGE  # noqa: E402
from generate_traffic_lanes import OBSTACLES, read_ground, read_lanelets, read_obj  # noqa: E402

ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
LINES = os.path.join(ROOT, "data", "sidewalk_lines.json")
OUT = os.path.join(os.path.dirname(ROOT), "campus_gyor_gz_application", "config", "paths.json")
SOLID = OBSTACLES + ("campus_gyor_borozo/meshes/collision.obj", "campus_gyor_parasols/meshes/parasols.obj")

RES = 0.25          # [m] masks of the ground and the houses
JOIN = 7.0          # [m] a loose end this close to another path is led to it
STUB = 5.0, 6.5     # [m] loose ends shorter than this are dropped: on the way, at last
BODY = 0.40         # [m] this far from the line nothing may stand ...
TALL = (0.3, 1.8)   # ... at this height above the ground
OFF = 0.12          # [m] free strip between the lanelets of the paths and those of the roads
SHIFT = 3.0         # [m] a line is moved sideways by this much at most
ZEBRA = 5.5         # [m] a crossing this close to a crosswalk of the map, and parallel to it, is that crosswalk
PIECE, BOW = 30.0, 1.0      # [m] longest lanelet and the most it may bend: who predicts straight to its end is not far off
TRIM = 0.6          # [m] free place between the arms of a junction
ASPHALT = 0.04      # [m] top of the asphalt above the ground mesh
# gaps closed by hand where there is room to walk: OpenStreetMap has no line there, or one through a hedge or a wall
LINKS = [[(-105.9, -134.8), (-104.0, -137.3), (-101.0, -143.5), (-100.4, -146.5), (-100.4, -148.9)],    # beside the ramp of Igazgatasi epulet
         [(-164.6, -10.3), (-162.6, -14.0), (-147.0, -12.4), (-143.0, -11.6), (-139.5, -10.7)],         # in front of Uveges
         [(-265.7, -23.4), (-250.0, -50.8)],                                                          # west of the campus
         [(-257.7, 93.4), (-250.5, 95.5), (-242.5, 96.3)],                                             # road at the dormitory
         [(34.9, 0.2), (44.8, 7.2)],                                                                   # road at the sports hall
         [(26.7, 40.0), (27.2, 34.6), (41.6, 34.6)],                                                   # Management Campus
         [(39.0, 53.6), (48.8, 54.0), (69.0, 53.6), (78.5, 53.2), (81.8, 51.0), (87.2, 46.0)]]
DROP = [(80.0, 50.4)]       # loose ends the last of these links has made superfluous
WHO = {"walk": ["pedestrian"], "both": ["pedestrian", "bicycle"], "cycle": ["bicycle"]}
SOURCE = "OpenStreetMap"    # tag of the lanelets of the paths: whom the lines are from, and what a later run has to replace
NOTE = "<!-- source=OpenStreetMap: paths, lines (c) OpenStreetMap contributors, ODbL 1.0; campus_gyor_gz, generate_paths.py -->"


# ------------------------------------------------------------------ lines
def arc(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def length(P):
    return float(arc(P)[-1])


def at(P, s):
    a = arc(P)
    return np.stack([np.interp(s, a, P[:, k]) for k in range(P.shape[1])], -1)


def cut(P, s0, s1):
    s = arc(P)
    return np.vstack([at(P, s0), P[(s > s0 + 1e-6) & (s < s1 - 1e-6)], at(P, s1)])


def resample(P, step):
    return at(P, np.linspace(0, length(P), max(2, int(round(length(P) / step)) + 1)))


def normals(P):
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]     # left


def nearest(P, q):
    """Distance and arc length of the point of a line nearest to q."""
    a, d = P[:-1], np.diff(P, axis=0)
    t = np.clip(((q - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-12), 0, 1)
    r = np.linalg.norm(a + d * t[:, None] - q, axis=1)
    k = int(r.argmin())
    return float(r[k]), float(arc(P)[k] + t[k] * np.linalg.norm(d[k]))


def beside(P, q):
    """+1: q lies on the left of the line, -1: on the right, 0: hard to say (lanelet2 finds out the same way which bound is which)."""
    a, d = P[:-1], np.diff(P, axis=0)
    t = np.clip(((q - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-12), 0, 1)
    r = np.linalg.norm(a + d * t[:, None] - q, axis=1)
    side = np.sign(d[:, 0] * (q - a)[:, 1] - d[:, 1] * (q - a)[:, 0])[r < r.min() + 0.02]
    return int(side[0]) if (side == side[0]).all() else 0


def crossing(P, Q):
    """Do two lines cross?"""
    def side(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    a, b, c, d = P[:-1, None], P[1:, None], Q[None, :-1], Q[None, 1:]
    return bool(((side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)).any())


def needed(Q, tol):
    """Rows of Q that are enough to keep all others within tol."""
    s, keep, todo = arc(Q), {0, len(Q) - 1}, [(0, len(Q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a > 1:
            f = (s[a + 1:b] - s[a]) / max(s[b] - s[a], 1e-9)
            e = np.linalg.norm(Q[a + 1:b] - Q[a] - (Q[b] - Q[a]) * f[:, None], axis=1)
            k = a + 1 + int(e.argmax())
            if e.max() > tol:
                keep.add(k)
                todo += [(a, k), (k, b)]
    return sorted(keep)


# ----------------------------------------------------------------- places
class Mask:
    """Polygons as a picture."""

    def __init__(self, x0, y0, w, h):
        self.o, self.m = np.array([x0, y0]), np.zeros((int(h / RES), int(w / RES)), np.uint8)

    def fill(self, polys):
        for P in polys:
            cv2.fillPoly(self.m, [np.round((np.asarray(P)[:, :2] - self.o) / RES * 16 - 8).astype(np.int32)], 1, shift=4)
        return self

    def __call__(self, xy):
        c = np.floor((np.asarray(xy) - self.o) / RES).astype(int)
        ok = ((c >= 0) & (c < self.m.shape[::-1])).all(-1)
        c = np.where(ok[..., None], c, 0)
        return ok & (self.m[c[..., 1], c[..., 0]] > 0)


def houses(mask, ground):
    """Fills the mask with the houses: walls that reach down to the ground, and the places where the first face overhead is a
    roof seen from within. Under an overhang or in a passage it is an underside: there one can walk."""
    low = np.full(mask.m.shape, np.inf)
    for name in OBSTACLES[:2]:
        V, F = read_obj(os.path.join(MODELS, name))
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
        c = T.mean(1)
        h = np.nan_to_num(np.ma.filled(ground(c[:, 0], c[:, 1]), np.nan), nan=0.0)
        mask.fill(T[(np.abs(n) < 0.3) & (T[:, :, 2].min(1) < h + 2)])
        for i in np.flatnonzero((np.abs(n) > 0.3) & (c[:, 2] > h + 0.5)):
            one = Mask(*(np.floor(T[i, :, :2].min(0)) - 1), *(np.ptp(T[i, :, :2], axis=0) + 4)).fill([T[i]]).m > 0
            x, y = np.round((np.floor(T[i, :, :2].min(0)) - 1 - mask.o) / RES).astype(int)
            if x < 0 or y < 0 or y + one.shape[0] > low.shape[0] or x + one.shape[1] > low.shape[1]:
                continue
            part = low[y:y + one.shape[0], x:x + one.shape[1]]          # the lowest one, below 0: underside
            z = (c[i, 2] - h[i]) * np.sign(n[i])
            part[one & (np.abs(z) < np.abs(part))] = z
    mask.m |= ((low > 0) & np.isfinite(low)).astype(np.uint8)


class Road:
    """The road lanelets as one area: what lies on it, how far away it is and which way leads off it."""

    def __init__(self, polys):
        self.paths, self.box = [Path(p) for p in polys], np.array([[*p.min(0), *p.max(0)] for p in polys])
        ends = []
        for p in polys:
            q = np.roll(p, -1, 0)
            side = np.sign((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())       # +1: counter-clockwise
            n = np.maximum(np.ceil(np.hypot(*(q - p).T) / 0.5), 1).astype(int)
            k = np.repeat(np.arange(len(p)), n)
            f = np.concatenate([np.arange(m) for m in n])[:, None]
            a, b = (p[k] + (q - p)[k] * (f + g) / n[k, None] for g in (0, 1))
            t = b - a
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            free = ~self.on((a + b) / 2 + 0.03 * side * np.c_[t[:, 1], -t[:, 0]])   # no road on the other side
            ends.append(np.c_[a, b][free])
        self.a, self.b = np.split(np.vstack(ends), 2, axis=1)
        self.tree = cKDTree((self.a + self.b) / 2)

    def on(self, q):
        out = np.zeros(len(q), bool)
        lo, hi = q.min(0), q.max(0)
        for i in np.flatnonzero((self.box[:, :2] <= hi).all(1) & (self.box[:, 2:] >= lo).all(1)):
            m = ~out & (q >= self.box[i, :2]).all(1) & (q <= self.box[i, 2:]).all(1)
            if m.any():
                out[m] = self.paths[i].contains_points(q[m])
        return out

    def away(self, q):
        """Distance (negative: on the road) and the direction off the road."""
        q = np.asarray(q, float)
        shape, q = q.shape[:-1], q.reshape(-1, 2)
        _, k = self.tree.query(q, 8)
        a, d = self.a[k], (self.b - self.a)[k]
        t = np.clip(((q[:, None] - a) * d).sum(2) / np.maximum((d ** 2).sum(2), 1e-12), 0, 1)
        r = q[:, None] - a - d * t[..., None]
        e = np.hypot(r[..., 0], r[..., 1])
        j = e.argmin(1)
        r, e = r[np.arange(len(q)), j], e.min(1)
        sign = np.where(self.on(q), -1, 1)
        return (sign * e).reshape(shape), (r * (sign / np.maximum(e, 1e-6))[:, None]).reshape(*shape, 2)


def solids(ground, lines):
    """Points of what stands beside the lines at the height of a body -> tree."""
    near = cKDTree(np.vstack(lines))
    out = []
    for name in SOLID:
        V, F = read_obj(os.path.join(MODELS, name))
        T = V[F]
        mid, size = T.mean(1)[:, :2], np.linalg.norm(T - T.mean(1, keepdims=True), axis=2).max(1)
        for T0 in T[near.query(mid)[0] < 3 + size]:
            n = min(int(np.ceil(np.ptp(T0, axis=0).max() / 0.15)), 300)
            i, j = (q[np.add(*np.mgrid[:n + 1, :n + 1]) <= n] / max(n, 1) for q in np.mgrid[:n + 1, :n + 1])
            Q = T0[0] + i[:, None] * (T0[1] - T0[0]) + j[:, None] * (T0[2] - T0[0])
            out.append(Q[near.query(Q[:, :2])[0] < 3])
    Q = np.vstack(out)
    h = Q[:, 2] - np.ma.filled(ground(Q[:, 0], Q[:, 1]), np.nan)
    return cKDTree(Q[(h > TALL[0]) & (h < TALL[1]), :2])


def tags(e):
    return {t.get("k"): t.get("v") for t in e.findall("tag")}


def without_paths(text):
    """Text of a lanelet2 map without the paths that an earlier run has added."""
    root = ET.fromstring(text)
    gone, rest = ([r for r in root.findall("relation") if (tags(r).get("source") == SOURCE) == q] for q in (True, False))
    ways = lambda rels: {q.get("ref") for r in rels for q in r.findall("member") if q.get("type") == "way"}  # noqa: E731
    nodes = lambda q: {n.get("ref") for w in root.findall("way") if (w.get("id") in drop["way"]) == q for n in w.findall("nd")}  # noqa: E731
    drop = {"relation": {r.get("id") for r in gone}, "way": ways(gone) - ways(rest)}
    drop["node"] = nodes(True) - nodes(False)
    return re.sub(r' *<(node|way|relation) id="(\d+)".*?</\1>\n', lambda m: "" if m[2] in drop[m[1]] else m[0], text, flags=re.S)


def crosswalks(text):
    """id -> node ids and points (x, y, z) of both sides."""
    root = ET.fromstring(text)
    node = {int(n.get("id")): [float(t[k]) for k in ("local_x", "local_y", "ele")]
            for n in root.findall("node") for t in [tags(n)] if "local_x" in t}
    line = {w.get("id"): [int(q.get("ref")) for q in w.findall("nd")] for w in root.findall("way")}
    out = {}
    for r in root.findall("relation"):
        if tags(r).get("subtype") == "crosswalk":
            m = {q.get("role"): line[q.get("ref")] for q in r.findall("member") if q.get("type") == "way"}
            out[int(r.get("id"))] = dict(l=m["left"], r=m["right"], L=np.array([node[i] for i in m["left"]]), R=np.array([node[i] for i in m["right"]]))
    top = max(int(e.get("id")) for e in root if e.get("id"))
    return out, top


# ---------------------------------------------------------------- network
class Net:
    """x: places of the nodes; ways: from node a to b along the line P, kind k, width w,
    cross: None, 'road' or the id of a crosswalk; one: one-way for cyclists; red: side of their strip."""

    def __init__(self):
        self.x, self.ways = [], []

    def node(self, q):
        self.x.append(np.array(q, float)[:2])
        return len(self.x) - 1

    def ends(self):
        out = collections.defaultdict(list)
        for i, w in enumerate(self.ways):
            out[w["a"]].append((i, 0))
            out[w["b"]].append((i, 1))
        return out

    def lead(self, i, end, q):
        """Draws the end of a way to a place, the way follows over some metres."""
        w = self.ways[i]
        P = resample(w["P"], 0.5) if len(w["P"]) < 4 else w["P"]
        s = arc(P) if end == 0 else length(P) - arc(P)
        off = q - P[-end]
        P = P + off * np.clip(1 - s / max(3 * np.hypot(*off), 1.0), 0, 1)[:, None] ** 2
        P[-end] = q
        w["P"] = P

    def move(self, n, q, only=None):
        self.x[n] = np.array(q, float)
        for i, e in self.ends()[n]:
            if only is None or i in only:
                self.lead(i, e, self.x[n])

    def split(self, i, s):
        w = self.ways[i]
        n = self.node(at(w["P"], s))
        self.ways[i] = dict(w, b=n, P=cut(w["P"], 0, s))
        self.ways.append(dict(w, a=n, P=cut(w["P"], s, length(w["P"]))))
        return n

    def merge(self, dist):
        """Nodes that lie on each other become one."""
        X = np.array(self.x)
        to = np.arange(len(X))
        for i, j in sorted(cKDTree(X).query_pairs(dist)):
            to[to == to[j]] = to[i]
        for i, w in enumerate(self.ways):
            for e, k in enumerate("ab"):
                if to[w[k]] != w[k]:
                    w[k] = int(to[w[k]])
                    self.lead(i, e, X[w[k]])
        self.ways = [w for w in self.ways if w["a"] != w["b"] or length(w["P"]) > 6]

    def far(self, a, b, limit):
        """Way from node a to b on the network."""
        ends, best, todo = self.ends(), {}, [(0.0, a)]
        while todo:
            d, n = heapq.heappop(todo)
            if n == b:
                return d
            if n in best or d > limit:
                continue
            best[n] = d
            for i, e in ends[n]:
                heapq.heappush(todo, (d + length(self.ways[i]["P"]), self.ways[i]["ba"[e]]))
        return np.inf

    def pieces(self):
        ends, left, out = self.ends(), set(range(len(self.ways))), []
        while left:
            todo, c = [min(left)], set()
            while todo:
                i = todo.pop()
                if i not in c:
                    c.add(i)
                    todo += [j for k in "ab" for j, _ in ends[self.ways[i][k]]]
            left -= c
            out.append(sorted(c))
        return sorted(out, key=lambda c: -sum(length(self.ways[i]["P"]) for i in c))

    def drop_stubs(self, least=STUB[0]):
        while True:
            ends = self.ends()
            left = [w for w in self.ways if zebra(w) or length(w["P"]) >= least and w["cross"] is None or min(len(ends[w["a"]]), len(ends[w["b"]])) > 1]
            if len(left) == len(self.ways):
                return
            self.ways = left


def zebra(w):
    """Is it a crosswalk of the map?"""
    return isinstance(w["cross"], int)


def read_net(path):
    D = json.load(open(path))
    net = Net()
    net.x = [np.array(q) for q in D["nodes"]]
    for i, w in enumerate(D["ways"]):
        net.ways.append(dict(a=w["a"], b=w["b"], k=w["k"], w=w["w"], P=np.array(w["xy"]).reshape(-1, 2), one=bool(w.get("one")),
                             red=w.get("red"), bridge=bool(w.get("bridge")), cross=None))
        for e, k in enumerate("ab"):
            net.lead(i, e, net.x[w[k]])
    return net


def on_ground(net, ground, walls):
    """Leaves what lies on the ground mesh and outside the houses (a line a little inside is led out later)."""
    inside = Mask(*walls.o, walls.m.shape[1] * RES, walls.m.shape[0] * RES)
    inside.m = cv2.erode(walls.m, np.ones((int(2 / RES) + 1,) * 2, np.uint8))
    ways, net.ways = net.ways, []
    for w in ways:
        P = resample(w["P"], 0.5)
        ok = ground(P) & ~inside(P) | w["bridge"]
        run = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in zip(run[::2], run[1::2] - 1):
            if b > a:
                net.ways.append(dict(w, P=P[a:b + 1], a=w["a"] if a == 0 else net.node(P[a]), b=w["b"] if b == len(P) - 1 else net.node(P[b])))


def add_links(net):
    for P in LINKS:
        P, ends = np.array(P), []
        for q in (P[0], P[-1]):
            d, i = min((nearest(w["P"], q)[0], i) for i, w in enumerate(net.ways))
            w = net.ways[i]
            s, L = nearest(w["P"], q)[1], length(w["P"])
            ends.append(net.node(q) if d > 3 else w["a"] if s < 1 else w["b"] if s > L - 1 else net.split(i, s))
        net.ways.append(dict(a=ends[0], b=ends[1], k="walk", w=2.0, P=np.vstack([net.x[ends[0]], P[1:-1], net.x[ends[1]]]),
                             one=False, red=None, bridge=False, cross=None))


def join_ends(net, free):
    """Leads loose ends to the path beside them, unless they are connected already."""
    for _ in range(3):
        done = 0
        for n in [n for n, e in net.ends().items() if len(e) == 1]:
            if len(net.ends()[n]) > 1:
                continue
            (own, end), = net.ends()[n]
            w, q = net.ways[own], net.x[n]
            P = w["P"] if end else w["P"][::-1]
            out = P[-1] - at(P, max(length(P) - 3, 0))
            out /= max(np.hypot(*out), 1e-9)
            best = None
            for i, v in enumerate(net.ways):
                if i != own and (v["P"].min(0) - q).max() < JOIN and (q - v["P"].max(0)).max() < JOIN:
                    d, s = nearest(v["P"], q)
                    ahead = (at(v["P"], s) - q) @ out / d if d > 0.3 else 1.0
                    if d < JOIN and ahead > -0.5 and (best is None or d * (1.6 - 0.6 * ahead) < best[0]):
                        best = d * (1.6 - 0.6 * ahead), d, i, s
            if best is None or not free(q, at(net.ways[best[2]]["P"], best[3])):
                continue
            _, d, i, s = best
            v, L = net.ways[i], length(net.ways[i]["P"])
            m = v["a"] if s < 1 else v["b"] if s > L - 1 else net.split(i, s)
            if m != n and net.far(n, m, 3 * JOIN) > 2.5 * max(d, 1) + 2:
                net.ways.append(dict(w, a=n, b=m, P=np.array([q, net.x[m]]), one=False))
                done += 1
        net.merge(0.4)
        if not done:
            return


def mark_crossings(net, road):
    """Splits the ways where they leave the sidewalk: a crossing reaches as far as any edge of the path lies on the road."""
    ways, net.ways = net.ways, []
    for w in ways:
        P = resample(w["P"], 0.2)
        if w["bridge"] or len(P) < 3:
            net.ways.append(w)
            continue
        across = normals(P)[:, None] * (np.linspace(-1, 1, 5) * (w["w"] / 2 + OFF))[:, None]
        d = road.away(P[:, None] + across)[0]
        on = ndimage.binary_closing(np.pad(d[:, 2] < 0, 20), iterations=10)[20:-20]        # islands up to 4 m
        touch = d.min(1) < 0
        for k in np.flatnonzero(np.diff(on.astype(int))):
            step, j = (-1, k) if on[k + 1] else (1, k + 1)
            while 0 <= j < len(on) and touch[j] and not on[j] and abs(j - k) < 20:
                on[j] = True
                j += step
        cuts = np.r_[0, np.flatnonzero(np.diff(on.astype(int))) + 1, len(P) - 1]
        first = w["a"]
        for a, b in zip(cuts, cuts[1:]):
            last = w["b"] if b == len(P) - 1 else net.node(P[b])
            if b > a:
                net.ways.append(dict(w, a=first, b=last, P=P[a:b + 1], cross="road" if on[a] else None))
                first = last


def middle(c):
    return (c["L"][0] + c["R"][0])[:2] / 2, (c["L"][-1] + c["R"][-1])[:2] / 2


def use_crosswalks(net, cw):
    """Crossings beside crosswalks of the map take their place, two of them with the island between them."""
    used = set()

    def put(ids, k, one, red):
        last = None
        for i, turn in ids:
            A, B = middle(cw[i])[::-1 if turn else 1]
            n, m = net.node(A), net.node(B)
            if last is not None:
                net.ways.append(dict(a=last, b=n, k=k, w=2.0, P=np.array([net.x[last], A]), one=one, red=red, bridge=False, cross=None))
            net.ways.append(dict(a=n, b=m, k=k, P=np.array([A, B]), one=one, red=red, bridge=False, cross=i, turn=turn,
                                 w=float(np.hypot(*(cw[i]["L"][0] - cw[i]["R"][0])[:2]))))
            used.add(i)
            last = m

    todo = [w for w in net.ways if w["cross"]]
    for w in sorted(todo, key=lambda w: min(nearest(w["P"], np.mean(middle(c), 0))[0] for c in cw.values())):
        d = w["P"][-1] - w["P"][0]
        d /= max(np.hypot(*d), 1e-9)
        found = []
        for i in set(cw) - used:
            A, B = middle(cw[i])
            far, s = nearest(w["P"], (A + B) / 2)
            along = (B - A) @ d / np.hypot(*(B - A))
            if far < ZEBRA and abs(along) > 0.7:
                found.append((s, i, bool(along < 0)))
        if found:
            net.ways = [v for v in net.ways if v is not w]
            put([q[1:] for q in sorted(found)], w["k"], w["one"], w["red"])
    for i in sorted(set(cw) - used):        # where OpenStreetMap has no crossing, but a path at both ends
        if all(min(nearest(w["P"], q)[0] for w in net.ways if not zebra(w)) < 8 for q in middle(cw[i])):
            put([(i, False)], "walk", False, None)
    net.drop_stubs()
    # the paths go to the ends of the crosswalks
    for i in [i for i, w in enumerate(net.ways) if zebra(w)]:
        for e, k in enumerate("ab"):
            c = net.ways[i]
            n, other = c[k], c["ba"[e]]
            if len(net.ends()[n]) > 1:
                continue
            out = net.x[n] - net.x[other]
            out /= np.hypot(*out)
            best = None
            for j, v in enumerate(net.ways):
                if not zebra(v):
                    d, s = nearest(v["P"], net.x[n])
                    ahead = (at(v["P"], s) - net.x[n]) @ out / d if d > 0.5 else 1.0
                    cost = d * (1.5 - 0.5 * ahead) + 2.5 * (v["k"] != "both" and (c["k"] == "walk") != (v["k"] == "walk"))
                    if d < 8 and (best is None or cost < best[0]):
                        best = cost, j, s
            if best is None:
                continue
            _, j, s = best
            v, L, ends = net.ways[j], length(net.ways[j]["P"]), net.ends()
            if len(ends[v["a"]]) == 1 and s < 6 and L > 4:              # a path that ends here ends at the crosswalk
                net.ways[j] = dict(v, a=n, P=np.vstack([net.x[n], cut(v["P"], min(s + 1.5, 0.6 * L), L)]))
            elif len(ends[v["b"]]) == 1 and L - s < 6 and L > 4:
                net.ways[j] = dict(v, b=n, P=np.vstack([cut(v["P"], 0, max(s - 1.5, 0.4 * L)), net.x[n]]))
            else:
                m = v["a"] if s < 1.5 else v["b"] if s > L - 1.5 else net.split(j, s)
                net.ways.append(dict(v, a=n, b=m, k=c["k"], P=np.array([net.x[n], net.x[m]]), one=False, cross=None, bridge=False))
    # what ends beside the middle of a crosswalk belongs to its end
    for w in [w for w in net.ways if zebra(w)]:
        c = cw[w["cross"]]
        ring = Path(np.vstack([c["L"], c["R"][::-1]])[:, :2])
        for n in [n for n in net.ends() if ring.contains_point(net.x[n]) and min(np.hypot(*(q - net.x[n])) for q in middle(c)) > 2]:
            m = min((w["a"], w["b"]), key=lambda m: np.hypot(*(net.x[m] - net.x[n])))
            for i, e in net.ends()[n]:
                if net.ways[i]["k"] == "walk" or w["k"] != "walk":      # a cycle path runs on through it
                    net.lead(i, e, net.x[m])
                    net.ways[i]["ab"[e]] = m
            net.ways = [v for v in net.ways if v["a"] != v["b"] or length(v["P"]) > 12]
    return used


def tidy(net):
    """Short ways between junctions disappear. The end of a crosswalk is joined to the junction beside it: the crosswalk
    gets longer, neither its own line nor the junction moves."""
    while True:
        ends, short = net.ends(), []
        fixed = {w[k] for w in net.ways if zebra(w) for k in "ab" if k not in w.get("joined", "")}
        for w in net.ways:
            a, b, L = w["a"], w["b"], length(w["P"])
            n = (a in fixed) + (b in fixed)
            if zebra(w) or w["cross"] and (n or L > 2.2) or a == b or n == 2 or min(len(ends[a]), len(ends[b])) < 2:
                continue                # (what is shorter than a lane is no crossing)
            if L < (4.5 if n and max(len(ends[a]), len(ends[b])) > 2 else 0 if n else 2.2):
                short.append((L, len(short), w))
        if not short:
            break
        w = min(short)[2]
        a, b = w["a"], w["b"]
        keep, gone = (b, a) if a in fixed or b not in fixed and len(ends[a]) < len(ends[b]) else (a, b)
        net.ways = [v for v in net.ways if v is not w]
        for i, e in net.ends()[gone]:
            v = net.ways[i]
            if gone in fixed and zebra(v):
                v["P"] = np.vstack([net.x[keep], v["P"]] if e == 0 else [v["P"], net.x[keep]])
                v["joined"] = v.get("joined", "") + "ab"[e]
            else:
                net.lead(i, e, net.x[keep])
            v["ab"[e]] = keep
        seen, left = set(), []              # two ways between the same nodes, nearly on each other
        for v in sorted(net.ways, key=lambda v: (not zebra(v), length(v["P"]))):
            key = min(v["a"], v["b"]), max(v["a"], v["b"]), bool(v["cross"])
            L = length(v["P"])
            if zebra(v) or not (key in seen and L < 15 or v["a"] == v["b"] and L < 12):
                seen.add(key)
                left.append(v)
        net.ways = left
    net.drop_stubs()
    ends = net.ends()
    for w in net.ways:              # between two crossings: straight over the island
        if not w["cross"] and length(w["P"]) < 12 and all(len(ends[w[k]]) == 2 and any(net.ways[i]["cross"] for i, _ in ends[w[k]]) for k in "ab"):
            w.update(island=True, P=np.array([net.x[w["a"]], net.x[w["b"]]]))


def make_room(net, road, solid, walls):
    """Moves junctions and lines off the road, out of the houses and away from what stands there."""
    held = {w[k] for w in net.ways if zebra(w) or w["bridge"] for k in "ab" if not (zebra(w) and k in w.get("joined", ""))}
    g = np.stack(np.meshgrid(*[np.arange(-3, 3.01, 0.15)] * 2), -1).reshape(-1, 2)
    g = g[np.argsort(np.hypot(*g.T))]
    for n, arms in net.ends().items():
        paths = [net.ways[i]["w"] / 2 for i, _ in arms if not net.ways[i]["cross"]]
        if n in held or not paths or len(arms) < 3 and len(paths) < len(arms):      # a crosswalk or the edge of the road
            continue
        X = net.x[n] + g
        need = min(max(paths), 1.0) + OFF
        cost = np.hypot(*g.T) + 20 * np.clip(need - road.away(X)[0], 0, None) + 20 * np.clip(BODY + 0.1 - solid.query(X)[0], 0, None) + 20 * walls(X)
        k = int(cost.argmin())
        if k:
            net.move(n, X[k])
    o = np.arange(-SHIFT, SHIFT + 0.05, 0.1)
    for w in net.ways:
        C = resample(w["P"], 0.5)
        if zebra(w) or w["bridge"] or w.get("island") or len(C) < 4:
            continue
        X = C[:, None] + normals(C)[:, None] * o[:, None]
        cost = 0.2 * np.abs(o) + 20 * np.clip(BODY - solid.query(X)[0], 0, None) + 8 * np.clip(w["w"] / 2 + OFF - road.away(X)[0], 0, None) + 10 * walls(X)
        if cost[:, len(o) // 2].max() < 0.01:
            w["cross"] = None           # what tidy() has moved off the road is no crossing any more
            continue
        cost[[0, -1]] += 1e3 * np.abs(o)
        total, back = cost[0], np.zeros(cost.shape, int)        # the shift changes slowly: least total cost (Viterbi)
        for i in range(1, len(C)):
            step = np.stack([np.r_[np.full(max(-j, 0), np.inf), total[max(j, 0):len(o) + min(j, 0)], np.full(max(j, 0), np.inf)] + 0.15 * abs(j)
                             for j in (-2, -1, 0, 1, 2)])
            back[i] = step.argmin(0) - 2
            total = step.min(0) + cost[i]
        j = [int(total.argmin())]
        for i in range(len(C) - 1, 0, -1):
            j.append(j[-1] + back[i, j[-1]])
        off = o[np.array(j[::-1])]
        soft = ndimage.gaussian_filter1d(off, 1.5, mode="nearest")
        soft = np.where(np.abs(off) > np.abs(soft), np.sign(off) * np.maximum(np.abs(soft), np.abs(off) - 0.1), soft)
        soft[[0, -1]] = 0
        P = C + normals(C) * soft[:, None]
        if w["cross"]:                  # a path that only cuts a corner of the road can go round it
            if road.away(P[1:-1])[0].min() < min(w["w"] / 2, 0.6):
                continue
            w["cross"] = None
        w["P"] = P
    for w in net.ways + net.ways:   # an end at a wall stops in front of it; what is still blocked is no way
        if w["cross"] or w["bridge"] or w.get("island") or not any(v is w for v in net.ways):
            continue
        ends = net.ends()
        for e, k in enumerate("ab"):
            if len(ends[w[k]]) == 1:
                P = w["P"][::-1 if e else 1]
                s = np.arange(0, min(4.0, 0.8 * length(P)), 0.1)
                far = solid.query(at(P, s))[0] > BODY
                w["P"] = cut(P, s[far.argmax()] if far.any() else 0, length(P))[::-1 if e else 1]
                net.x[w[k]] = w["P"][-e]
        P = resample(w["P"], 0.25)
        if (solid.query(P)[0] < BODY / 2).sum() > 2 or walls(P).sum() > 4 or any(
                len(ends[w[k]]) == 1 and np.hypot(*(np.array(DROP) - w["P"][-e]).T).min() < 3 for e, k in enumerate("ab")):
            net.ways = [v for v in net.ways if v is not w]
    ends = net.ends()
    for w in net.ways:              # narrower where there is no more room; an end at a crossing is at the road anyway
        if not w["cross"] and not w["bridge"]:
            s, L = np.arange(0.5, length(w["P"]) - 0.4, 0.5), length(w["P"])
            a, b = (3 * any(net.ways[i]["cross"] for i, _ in ends[w[k]]) for k in "ab")
            s = s[(s > a) & (L - s > b)]
            if len(s):
                w["w"] = float(np.clip(2 * (road.away(at(w["P"], s))[0].min() - OFF), min(1.2, w["w"]), w["w"]))


# ------------------------------------------------------------- lanelet2 map
class Lanelets:
    """The network as lanelets: pieces of the ways, and in the junctions one from every arm to every other."""

    def __init__(self, net, cw, road, first):
        self.net, self.road, self.next = net, road, first
        self.marked = {w["cross"] for w in net.ways if zebra(w)}
        self.points, self.lines, self.lanelets, self.turns = {}, {}, {}, set()
        self.given = {i: tuple(q) for c in cw.values() for k, K in (("l", "L"), ("r", "R")) for i, q in zip(c[k], c[K])}
        ends, trim, gate, line = net.ends(), {}, {}, {}
        for n, arms in ends.items():
            for i, e in arms:
                trim[i, e] = self.trim(arms, i, e)
        for i, w in enumerate(net.ways):
            line[i] = resample(cut(w["P"], trim[i, 0], length(w["P"]) - trim[i, 1]), 0.5)
            if zebra(w):                # its own corners, led on to where the road ends
                c = cw[w["cross"]]
                for e, k in ((0, 0), (1, -1)):
                    g = (c["r"][-1 - k], c["l"][-1 - k]) if w["turn"] else (c["l"][k], c["r"][k])
                    gate[i, e] = self.lead_on(g, middle(c)[(1 - e) if w["turn"] else e] - middle(c)[e if w["turn"] else (1 - e)], e)
                self.add(c["l"], c["r"], "walk", "crosswalk", number=w["cross"])
        for arms in ends.values():      # cross-sections at the ends of the ways, left and right in their direction
            if len(arms) == 2:          # one goes on in the other: the same two points
                (i, e), (j, f) = sorted(arms, key=lambda q: q not in gate)
                turn = slice(None, None, -1 if e == f else 1)
                if (i, e) not in gate:
                    a, b = self.section(line[i], e, net.ways[i]["w"]), self.section(line[j], f, net.ways[j]["w"])[turn]
                    gate[i, e] = tuple(self.point(q) for q in (a + b) / 2)
                gate.setdefault((j, f), gate[i, e][turn])
            for i, e in arms:
                if (i, e) not in gate:
                    gate[i, e] = tuple(self.point(q) for q in self.section(line[i], e, net.ways[i]["w"]))
        for i, w in enumerate(net.ways):
            if not zebra(w):
                self.along(w, line[i], gate[i, 0], gate[i, 1])
        self.push_off()
        for arms in ends.values():
            if len(arms) < 3:
                continue
            todo = [(p, q) for i, p in enumerate(arms) for q in arms[:i]]
            for strict in (True, False):        # at last what is needed to get from everywhere to everywhere, in any shape
                left = []
                for user in ("walk", "cycle"):
                    group = {q: q for q in arms if net.ways[q[0]]["k"] in (user, "both")}
                    for p, q in [t for t in todo if t[0] in group and t[1] in group]:
                        if not strict and group[p] == group[q]:
                            continue
                        if self.turn(p, q, gate, strict):
                            old = group[p]
                            group = {k: group[q] if v == old else v for k, v in group.items()}
                        else:
                            left.append((p, q))
                todo = left
        middle_of = lambda P: P[len(P) // 2] if len(P) > 2 else P.mean(0)  # noqa: E731
        for a, b, _ in self.lanelets.values():      # which side is left has to be clear from the shape
            L, R = (np.array([self.at(i) for i in self.lines[k]]) for k in (a, b))
            if not beside(L, middle_of(R)) < 0 < beside(R, middle_of(L)):
                for k in (a, b):
                    self.lines[k] = [self.lines[k][0], self.lines[k][-1]]

    def id(self):
        self.next += 1
        return self.next - 1

    def point(self, q):
        i = self.id()
        self.points[i] = np.array(q, float)[:2]
        return i

    def at(self, i):
        return self.points[i] if i in self.points else np.array(self.given[i][:2])

    def add(self, left, right, kind, subtype="walkway", one=False, number=None):
        """A lanelet for those who use this kind of way (one: one-way for cyclists)."""
        way = {"one_way": "no"} if not one else {"one_way": "yes"} if kind == "cycle" else {"one_way:pedestrian": "no", "one_way:bicycle": "yes"}
        sides = [self.id(), self.id()]
        self.lines.update(zip(sides, (left, right)))
        self.lanelets[number or self.id()] = (*sides, {"subtype": subtype, **{f"participant:{p}": "yes" for p in WHO[kind]}, **way})

    def trim(self, arms, i, e):
        """How far a way ends before a junction: where its edges are clear of those of the other arms."""
        w = self.net.ways[i]
        if len(arms) < 3 or zebra(w):
            return 0.0

        def heading(i, e):
            P = self.net.ways[i]["P"][::-1 if e else 1]
            q = at(P, min(4.0, length(P))) - P[0]
            return q / max(np.hypot(*q), 1e-9)
        need, u, h = 0.0, heading(i, e), w["w"] / 2
        for j, f in arms:
            if (j, f) != (i, e):
                v, g = heading(j, f), self.net.ways[j]["w"] / 2
                c, s = u @ v, abs(u[0] * v[1] - u[1] * v[0])
                need = max(need, (g + h * c) / max(s, 0.25) if c > -0.3 else g * s)
        need = min(need + TRIM, 9.0, 0.42 * length(w["P"]))
        if w["cross"]:                  # not beyond the edge of the road
            P = w["P"][::-1 if e else 1]
            for t in np.arange(0, need + 0.05, 0.1):
                if self.road.away(self.section(cut(P, t, length(P)), 0, w["w"]))[0].min() < OFF:
                    return max(t - 0.1, 0.0)
        return need

    @staticmethod
    def section(P, e, w):
        """Left and right end of a cross-section at the end of a line."""
        k = min(len(P) - 1, 3)
        t = P[k] - P[0] if e == 0 else P[-1] - P[-1 - k]
        n = np.array([-t[1], t[0]]) / max(np.hypot(*t), 1e-9) * w / 2
        return np.array([P[-e] + n, P[-e] - n])

    def lead_on(self, g, out, e):
        """A crosswalk that ends on the road goes on to its edge, narrower or turned if need be."""
        Q = np.array([self.at(i) for i in g])
        if self.road.away(Q)[0].min() >= 0:
            return g
        c, half, out = Q.mean(0), (Q[0] - Q[1]) / 2, out / np.hypot(*out)
        t, s, f, r = (q.ravel() for q in np.meshgrid(np.arange(0.1, 2.6, 0.1), np.arange(-1.6, 1.7, 0.2), (1.0, 0.75, 0.5), np.radians((-40, -20, 0, 20, 40))))
        way = half / np.hypot(*half)
        mid = c + out * t[:, None] + way * s[:, None]
        half = np.c_[half[0] * np.cos(r) - half[1] * np.sin(r), half[0] * np.sin(r) + half[1] * np.cos(r)] * f[:, None]
        ok = self.road.away(mid[:, None] + half[:, None] * np.linspace(-1, 1, 5)[:, None])[0].min(1) >= OFF
        cost = np.where(ok, t + np.abs(s) + 2 * (1 - f) + np.abs(r), np.inf)
        for k in np.argsort(cost)[:ok.sum()]:
            N = np.array([mid[k] + half[k], mid[k] - half[k]])
            l, r = (np.array([N[i], Q[i]] if e == 0 else [Q[i], N[i]]) for i in (0, 1))
            if beside(l, r.mean(0)) < 0 < beside(r, l.mean(0)):
                break
        else:
            return g
        new = self.point(N[0]), self.point(N[1])
        (l0, r0), (l1, r1) = (new, g) if e == 0 else (g, new)
        self.add([l0, l1], [r0, r1], "both", "crosswalk")
        return new

    def along(self, w, P, first, last):
        n = normals(P) * w["w"] / 2
        Q = np.c_[P + n, P - n]
        Q[0], Q[-1] = (np.r_[self.at(g[0]), self.at(g[1])] for g in (first, last))
        t = np.c_[n[:, 1], -n[:, 0]] / (w["w"] / 2)
        ahead = lambda a, b, k: min((Q[b] - Q[a]).reshape(2, 2) @ t[k]) > 0.05  # noqa: E731
        keep = [0]                      # no folds: both edges go forward
        for k in range(1, len(Q) - 1):
            if ahead(keep[-1], k, k):
                keep.append(k)
        while len(keep) > 1 and not ahead(keep[-1], -1, -1):
            keep.pop()
        Q = Q[keep + [len(Q) - 1]]
        Q = Q[needed(Q, 0.05)]
        mid = (Q[:, :2] + Q[:, 2:]) / 2
        n = np.ceil(np.diff(arc(mid)) / PIECE).astype(int)      # long straight stretches get cross-sections of their own
        Q = np.vstack([Q[:1]] + [Q[k] + (Q[k + 1] - Q[k]) * (np.arange(1, m + 1) / m)[:, None] for k, m in enumerate(n)])
        mid = (Q[:, :2] + Q[:, 2:]) / 2
        s, cuts = arc(mid), [0]
        for k in range(2, len(Q)):
            a = cuts[-1]
            chord = mid[k] - mid[a]
            bow = np.abs((mid[a:k + 1] - mid[a]) @ np.array([chord[1], -chord[0]])).max() / max(np.hypot(*chord), 1e-9)
            if s[k] - s[a] > PIECE + 0.1 or bow > BOW:
                cuts.append(k - 1)
        cuts.append(len(Q) - 1)
        l, r = ([first[k]] + [self.point(q[2 * k:2 * k + 2]) for q in Q[1:-1]] + [last[k]] for k in (0, 1))
        for a, b in zip(cuts, cuts[1:]):
            self.add(l[a:b + 1], r[a:b + 1], "both" if w.get("island") else w["k"], one=w["one"])

    def turn(self, p, q, gate, strict):
        """From the arm p of a junction into the arm q; False if the corners are too tight for it."""
        if (p, q) in self.turns:
            return True
        (a, d), (b, c) = gate[p][::1 if p[1] == 1 else -1], gate[q][::1 if q[1] == 0 else -1]
        P = np.array([self.at(i) for i in (a, b, c, d)])
        far = np.hypot(*(P[1] + P[2] - P[0] - P[3])) / 2
        u, v = (np.array([e[1], -e[0]]) / max(np.hypot(*e), 1e-9) for e in (P[0] - P[3], P[1] - P[2]))     # directions in and out
        if far < 0.05 or strict and (far < 0.3 or u @ v < -0.9):        # not back again
            return False
        l, r = ((a + b) / 2 + (u - v) * np.hypot(*(b - a)) / 8 for a, b in ((P[0], P[1]), (P[3], P[2])))     # half way through the curve
        shift = np.stack(np.meshgrid(*[np.arange(-1.5, 1.6, 0.3) * (1 if strict else 2)] * 2), -1).reshape(-1, 2)
        for e in shift[np.argsort(np.hypot(*shift.T))]:         # where the corners are tight, the middle has to move
            L, R = np.array([P[0], l + e, P[1]]), np.array([P[3], r + e, P[2]])
            if beside(L, R[1]) < 0 < beside(R, L[1]) and not (strict and (
                    crossing(L, R) or self.road.away(at(np.vstack([L, R[::-1]]), np.arange(0, 4 * far + 9, 0.2)))[0].min() < 0.01)):
                break
        else:
            return False
        kinds = {self.net.ways[i]["k"] for i, _ in (p, q)}
        self.add([a, self.point(L[1]), b], [d, self.point(R[1]), c], kinds.pop() if len(kinds) == 1 else (kinds - {"both"}).pop())
        self.turns.add((p, q))
        return True

    def push_off(self):
        """Corners that still lie on the road or too close to it are moved off."""
        edges = [(l[k], l[k + 1]) for a, b, t in self.lanelets.values() if t["subtype"] != "crosswalk"
                 for l in (self.lines[a], self.lines[b]) for k in range(len(l) - 1)]
        edges += [(self.lines[a][k], self.lines[b][k]) for a, b, t in self.lanelets.values() if t["subtype"] != "crosswalk" for k in (0, -1)]
        for _ in range(12):
            push = {}
            f = np.linspace(0, 1, 9)
            X = np.array([self.at(a) + (self.at(b) - self.at(a)) * f[:, None] for a, b in edges])
            d, out = self.road.away(X)
            for (a, b), e, o in zip(edges, d, out):
                k = int(e.argmin())
                if e[k] < OFF / 2:
                    for q, share in ((a, 1 - f[k]), (b, f[k])):
                        if q in self.points and share > 0:
                            v = o[k] * (OFF - e[k]) * min(2 * share, 1)
                            if np.hypot(*v) > np.hypot(*push.get(q, (0, 0))):
                                push[q] = v
            if not push:
                return
            for q, v in push.items():
                self.points[q] = self.points[q] + v

    def polygon(self, i):
        a, b, _ = self.lanelets[i]
        return np.array([self.at(q) for q in self.lines[a]] + [self.at(q) for q in self.lines[b][::-1]])

    def on_road(self):
        """Lanelets of paths that touch the road."""
        out = []
        for i, (_, _, t) in self.lanelets.items():
            if t["subtype"] != "crosswalk":
                P = self.polygon(i)
                if self.road.away(at(np.vstack([P, P[:1]]), np.arange(0, length(np.vstack([P, P[:1]])), 0.05)))[0].min() < 0:
                    out.append(i)
        return out

    def write(self, text, path, height):
        """The campus map and the paths in one file, not a byte of the map itself changes."""
        new = {i: q for i, q in sorted(self.lanelets.items()) if i not in self.marked}
        lines = {k: self.lines[k] for a, b, _ in new.values() for k in (a, b)}
        ids = sorted({q for l in lines.values() for q in l} - set(self.given))
        X = np.array([self.points[i] for i in ids])
        tag = lambda t: "".join(f'    <tag k="{k}" v="{v}" />\n' for k, v in t.items())  # noqa: E731
        parts = dict(
            node=[f'  <node id="{i}" lat="" lon="">\n' + tag(dict(local_x=f"{x:.4f}", local_y=f"{y:.4f}", ele=f"{z:.4f}")) + "  </node>\n"
                  for i, (x, y), z in zip(ids, X, height(X))],
            way=[f'  <way id="{i}">\n' + "".join(f'    <nd ref="{q}" />\n' for q in l) + tag(dict(type="virtual")) + "  </way>\n" for i, l in lines.items()],
            relation=[f'  <relation id="{i}">\n' + "".join(f'    <member type="way" role="{r}" ref="{k}" />\n' for r, k in (("left", a), ("right", b)))
                      + tag(dict(type="lanelet", **t, location="urban", source=SOURCE)) + "  </relation>\n" for i, (a, b, t) in new.items()])
        for kind, more in parts.items():
            k = text.rindex(f"</{kind}>") + len(kind) + 4
            text = text[:k] + "".join(more) + text[k:]
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace("<osm", NOTE + "\n<osm", 1) if NOTE not in text else text)


# -------------------------------------------------------------------- main
def heights():
    """Height of the surface somebody walks on: sidewalk, asphalt, grass or the deck of the bridge."""
    ground, walk, deck = (read_ground(os.path.join(MODELS, f"campus_gyor_{m}.obj"))
                          for m in ("ground/meshes/ground", "sidewalks/meshes/sidewalks", "street_details/meshes/collision"))

    def top(P, bridge=False, cross=False):
        g, s = (np.ma.filled(f(P[:, 0], P[:, 1]), np.nan) for f in (ground, walk))
        z = np.where(np.isnan(s) | (np.abs(s - g) > 0.6), g + ASPHALT * cross, s)
        if bridge:
            d = np.ma.filled(deck(P[:, 0], P[:, 1]), np.nan)
            z = np.where((d > 4) & (d < 6.6), d, z)
        ok = ~np.isnan(z)
        return np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok]) if ok.any() else z
    return ground, top


def summary(net, what):
    c = net.pieces()
    total = [sum(length(net.ways[i]["P"]) for i in q) for q in c]
    print(f"{what}: {len(net.ways)} ways, {sum(total):.0f} m, {len(c)} pieces, the largest {total[0]:.0f} m")


def write_network(net, height, path):
    """The network for the traffic: ways between numbered nodes."""
    nodes = {n: i for i, n in enumerate(sorted(net.ends()))}
    out = []
    for w in net.ways:
        P = resample(w["P"], 0.5)
        Q = np.c_[P, height(P, w["bridge"], bool(w["cross"]))]
        r = dict(a=nodes[w["a"]], b=nodes[w["b"]], k=w["k"], w=round(w["w"], 1), xyz=[[round(float(v), 2) for v in q] for q in Q[needed(Q, 0.05)]])
        r.update({k: v for k, v in (("one", int(w["one"])), ("zebra", int(zebra(w)))) if v})
        if w["red"] and not w["cross"]:         # the strip of the cyclists: from, to on the left of the line
            wide = w["w"] / 2
            a_, b_ = [wide - q for q in BRIDGE["lane"][::-1]] if w["bridge"] else (wide - np.clip(1.5 if w["one"] else 2.0, 0.6 * wide, 1.2 * wide), wide)
            r["red"] = [round(float(q), 1) for q in ((a_, b_) if w["red"] == "L" else (-b_, -a_))]
        if w["cross"]:
            r["cross"] = 1
        out.append(r)
    with open(path, "w") as f:
        f.write('{"source": "lines (c) OpenStreetMap contributors, ODbL 1.0, fitted to the lidar map", "ways": [\n'
                + ",\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n]}\n")
    print(f"{len(nodes)} nodes -> {path} ({os.path.getsize(path) / 1024:.0f} kB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lines", default=LINES)
    p.add_argument("--lanelet", default=os.path.expanduser("~/.cache/campus_gyor_gz/lanelet2_map_2026_12_28.osm"))
    p.add_argument("--out", help="network for the traffic (default: paths.json, but nothing with --lanelet-out)")
    p.add_argument("--lanelet-out", help="write the lanelet2 map with the paths in it")
    p.add_argument("--plot", help="overview PNG")
    a = p.parse_args()

    g = np.load(os.path.join(MODELS, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    size = float(g["x0"]), float(g["y0"]), g["land"].shape[1], g["land"].shape[0]
    land, walls = Mask(*size), Mask(*size)
    land.m = cv2.erode(np.kron((g["land"] & ~g["deck"]).astype(np.uint8), np.ones((int(1 / RES),) * 2, np.uint8)), np.ones((9, 9), np.uint8))
    with open(a.lanelet, encoding="utf-8") as f:
        osm = without_paths(f.read())
    lanes = [q["poly"] for q in read_lanelets(io.StringIO(osm)).values()]
    road, (cw, top) = Road(lanes), crosswalks(osm)
    ground, height = heights()
    houses(walls, ground)

    net = read_net(a.lines)
    on_ground(net, land, walls)
    net.merge(0.6)
    solid = solids(ground, [resample(w["P"], 1.0) for w in net.ways] + [resample(np.array(P), 1.0) for P in LINKS])
    add_links(net)
    join_ends(net, lambda p, q: not walls(np.linspace(p, q, 20)).any() and solid.query(np.linspace(p, q, 20))[0].min() > BODY / 2)
    summary(net, "paths")
    mark_crossings(net, road)
    used = use_crosswalks(net, cw)
    tidy(net)
    make_room(net, road, solid, walls)
    net.drop_stubs(STUB[1])
    net.ways = [net.ways[i] for i in net.pieces()[0]]
    summary(net, "with crossings")
    print(f"{len(used)} of {len(cw)} crosswalks of the map, {sum(w['cross'] == 'road' for w in net.ways)} crossings without one")
    left = [(i, w) for i, w in enumerate(net.ways) if not w["bridge"] and (solid.query(resample(w["P"], 0.25))[0] < BODY - 0.1).any()]
    print("something in the way:", *(f"({w['P'].mean(0)[0]:.0f}, {w['P'].mean(0)[1]:.0f})" for _, w in left) if left else "nowhere")

    if a.out or not a.lanelet_out:
        write_network(net, height, a.out or OUT)

    net.ways = [w for w in net.ways if w["cross"] != "road"]
    net.drop_stubs(STUB[1])
    summary(net, "in the lanelet2 map")
    M = Lanelets(net, cw, road, top + 1)
    kinds = collections.Counter(t["subtype"] for i, (_, _, t) in M.lanelets.items() if i not in M.marked)
    print(f"{sum(kinds.values())} lanelets {dict(kinds)}; on the road: {len(M.on_road())}",
          *(tuple(M.polygon(i).mean(0).round().astype(int)) for i in M.on_road()))
    if a.lanelet_out:
        M.write(osm, a.lanelet_out, height)
        print(f"wrote {a.lanelet_out} ({os.path.getsize(a.lanelet_out) / 1e6:.1f} MB)")
    if a.plot:
        plot(a.plot, net, M, lanes, walls)


def plot(path, net, M, lanes, walls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    walk, ride = ("participant:" + q for q in WHO["both"])
    colour = lambda t: "gold" if t["subtype"] == "crosswalk" else "tab:red" if walk not in t else "tab:purple" if ride in t else "tab:blue"  # noqa: E731
    fig, ax = plt.subplots(figsize=(30, 32))
    h, w = walls.m.shape
    ax.imshow(np.where(walls.m > 0, 0.85, np.nan), origin="lower", extent=[walls.o[0], walls.o[0] + w * RES, walls.o[1], walls.o[1] + h * RES],
              cmap="gray", vmin=0, vmax=1)
    ax.add_collection(PolyCollection(lanes, facecolor="0.7", edgecolor="0.6", lw=0.3))
    ax.add_collection(PolyCollection([M.polygon(i) for i in M.lanelets], facecolor=[colour(t) for _, _, t in M.lanelets.values()],
                                     edgecolor="k", lw=0.3, alpha=0.6))
    X = np.array([net.x[n] for n, e in net.ends().items() if len(e) == 1])
    ax.plot(*X.T, "ro", ms=5)
    ax.set_xlim(-480, 240)
    ax.set_ylim(-660, 330)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


if __name__ == "__main__":
    main()
