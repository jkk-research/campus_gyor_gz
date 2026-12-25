#!/usr/bin/env python3
"""Lane graph of the traffic simulation: lanelet2 map -> data for campus_gyor_gz_application.

Offline step, so the traffic node needs neither lanelet2 nor the .osm file.

  * only the lanelets one can always come back from are kept (largest strongly
    connected component: every road has a way back, no dead ends)
  * lanelets that lead through a building (or another mesh of the world with a
    collision) are left out
  * centreline sampled every ~STEP m (map frame), height = ground mesh + asphalt layer
  * conflicts: stretches where the centrelines of two lanelets come closer than
    CONFLICT m (crossings, merges, narrow two-way stretches). A car must reserve them
  * ring: the lanelet belongs to a roundabout (its traffic has priority)
  * left: 1 where the area OVERTAKE m to the left is road too, i.e. a stopped
    vehicle can be passed there

Usage: generate_traffic_lanes.py /path/to/lanelet2_map_2026_12_03.osm [--plot lanes.png]
"""
import argparse
import heapq
import json
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
from matplotlib.path import Path

STEP = 1.5
ASPHALT = 0.03      # generate_road.py: height of the road layer above the ground
CONFLICT = 2.2
PAD = 1.2           # added to both ends of a conflict (sampling, corners of the cars)
OVERTAKE = 3.2
CLEAR = 1.2         # no obstacle this close to the centreline ...
CLEAR_Z = (0.35, 1.5)  # ... at this height above the road
OBSTACLES = ("campus_gyor_buildings/meshes/buildings_collision.obj", "campus_gyor_detailed_buildings/meshes/collision.obj",
             "campus_gyor_street_details/meshes/collision.obj", "campus_gyor_trees/meshes/trunks.obj",
             "campus_gyor_gates_signs/meshes/collision.obj")
# Not used by the traffic: the access road of the parking deck. It joins the campus road where the
# Lexus is parked, so nobody can pass it there any more and the cars queue (seen in the offline simulation).
SKIP = {106250}
RING_LENGTH = 170.0  # longest cycle regarded as a roundabout


def tags(e):
    return {t.get("k"): t.get("v") for t in e.findall("tag")}


def resample(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]


def read_lanelets(osm):
    """id -> {left, right (node ids), poly, limit}, the bounds in driving direction."""
    root = ET.parse(osm).getroot()
    nodes = {n.get("id"): (float(t["local_x"]), float(t["local_y"]))
             for n in root.findall("node") for t in [tags(n)] if "local_x" in t}
    ways = {w.get("id"): [x.get("ref") for x in w.findall("nd")] for w in root.findall("way")}
    out = {}
    for rel in root.findall("relation"):
        t = tags(rel)
        if t.get("type") != "lanelet" or t.get("subtype") != "road":
            continue
        m = {x.get("role"): ways.get(x.get("ref")) for x in rel.findall("member") if x.get("type") == "way"}
        if not m.get("left") or not m.get("right"):
            continue
        left, right = m["left"], m["right"]

        def xy(ids):
            return np.array([nodes[i] for i in ids])

        def gap(i, j):
            return np.linalg.norm(xy([i])[0] - xy([j])[0])
        if gap(left[0], right[0]) + gap(left[-1], right[-1]) > gap(left[0], right[-1]) + gap(left[-1], right[0]):
            right = right[::-1]
        poly = np.vstack([xy(right), xy(left)[::-1]])
        x, y = poly.T
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:   # left must be on the left
            left, right = left[::-1], right[::-1]
        out[int(rel.get("id"))] = {"left": left, "right": right, "L": xy(left), "R": xy(right),
                                   "poly": poly, "limit": float(t.get("speed_limit", 30))}
    return out


def largest_scc(succ):
    pred = defaultdict(list)
    for a, bs in succ.items():
        for b in bs:
            pred[b].append(a)

    def reach(graph, start):
        seen, todo = {start}, [start]
        while todo:
            for b in graph[todo.pop()]:
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
        return seen
    left, best = set(succ), set()
    while left:
        a = next(iter(left))
        c = reach(succ, a) & reach(pred, a)
        left -= c
        best = max(best, c, key=len)
    return best


def read_obj(path):
    """Vertices and triangles."""
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                q = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                F += [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]
    return np.array(V), np.array(F)


class Surface:
    """Height of a triangle mesh at (x, y), masked where there is none; 4 m bins, any soup of triangles."""

    def __init__(self, T, cell=4.0):
        self.T, self.cell, self.bins = T, cell, defaultdict(list)
        lo, hi = (np.floor(f(1) / cell).astype(int) for f in (T[:, :, :2].min, T[:, :, :2].max))
        for k, (a, b) in enumerate(zip(lo, hi)):
            for i in range(a[0], b[0] + 1):
                for j in range(a[1], b[1] + 1):
                    self.bins[i, j].append(k)

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        shape, x, y = x.shape, x.ravel(), y.ravel()
        out = np.full(len(x), np.nan)
        key = np.c_[np.floor(x / self.cell), np.floor(y / self.cell)].astype(int)
        cells, inv = np.unique(key, axis=0, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        for c, idx in zip(cells, np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)):
            if tuple(c) not in self.bins:
                continue
            a, b, d = np.moveaxis(self.T[self.bins[tuple(c)]], 1, 0)
            e, f, p = b - a, d - a, np.c_[x[idx], y[idx]][:, None] - a[None, :, :2]
            det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
            u = (p[..., 0] * f[:, 1] - p[..., 1] * f[:, 0]) / det
            v = (e[:, 0] * p[..., 1] - e[:, 1] * p[..., 0]) / det
            hit = (u > -1e-6) & (v > -1e-6) & (u + v < 1 + 1e-6)
            z = np.where(hit, a[:, 2] + u * e[:, 2] + v * f[:, 2], -np.inf).max(1)
            out[idx] = np.where(np.isfinite(z), z, np.nan)
        return np.ma.masked_invalid(out.reshape(shape))


def read_ground(path):
    V, F = read_obj(path)
    a, b = V[F[:, 1], :2] - V[F[:, 0], :2], V[F[:, 2], :2] - V[F[:, 0], :2]
    F = F[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-8]
    return Surface(V[F])


def obstructed(P, Z, models):
    """Which points (n,2) with road height Z have an obstacle on the way of a car."""
    out = np.zeros(len(P), bool)
    for name in OBSTACLES:
        V, F = read_obj(os.path.join(models, name))
        for T in V[F]:
            lo, hi = T.min(0), T.max(0)
            near = np.flatnonzero(((P > lo[:2] - CLEAR) & (P < hi[:2] + CLEAR)).all(1)
                                  & (Z + CLEAR_Z[0] < hi[2]) & (Z + CLEAR_Z[1] > lo[2]))
            if not len(near):
                continue
            n = int(np.ceil((hi - lo).max() / 0.3))          # points on the triangle, <= 0.3 m apart
            i, j = (q[np.add(*np.mgrid[:n + 1, :n + 1]) <= n] / n for q in np.mgrid[:n + 1, :n + 1])
            Q = T[0] + i[:, None] * (T[1] - T[0]) + j[:, None] * (T[2] - T[0])
            for k in near[~out[near]]:
                h = Q[:, 2] - Z[k]
                if ((np.hypot(*(Q[:, :2] - P[k]).T) < CLEAR) & (h > CLEAR_Z[0]) & (h < CLEAR_Z[1])).any():
                    out[k] = True
    return out


def cycle_length(a, lanes, succ):
    """Shortest way from the end of lanelet a back to its end."""
    dist, todo = {}, [(lanes[b]["len"], b) for b in succ[a]]
    while todo:
        d, b = heapq.heappop(todo)
        if b == a:
            return d
        if b in dist or d > RING_LENGTH:
            continue
        dist[b] = d
        for c in succ[b]:
            heapq.heappush(todo, (d + lanes[c]["len"], c))
    return np.inf


def conflicts(lanes, succ):
    """[a, a0, a1, b, b0, b1]: stretches [m] of two lanelets that cannot be used at once."""
    pred = defaultdict(set)
    for a, bs in succ.items():
        for b in bs:
            pred[b].add(a)
    out, ids = [], sorted(lanes)
    for n, a in enumerate(ids):
        P = lanes[a]["P"]
        for b in ids[n + 1:]:
            Q = lanes[b]["P"]
            if (P.min(0) - Q.max(0)).max() > CONFLICT or (Q.min(0) - P.max(0)).max() > CONFLICT:
                continue
            if b in succ[a] or a in succ[b]:
                continue
            near = np.linalg.norm(P[:, None] - Q[None], axis=2) < CONFLICT
            rows = np.flatnonzero(near.any(1))
            if not len(rows):
                continue
            for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
                cols = np.flatnonzero(near[run].any(0))
                if pred[a] & pred[b] and run[0] == 0 and cols[0] == 0:
                    continue        # fork: the cars there simply follow each other
                sa, sb = lanes[a]["S"], lanes[b]["S"]
                out.append([a, max(0, sa[run[0]] - PAD), min(sa[-1], sa[run[-1]] + PAD),
                            b, max(0, sb[cols[0]] - PAD), min(sb[-1], sb[cols[-1]] + PAD)])
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("osm")
    p.add_argument("--ground", default=os.path.join(os.path.dirname(here), "models", "campus_gyor_ground", "meshes", "ground.obj"))
    p.add_argument("--out", default=os.path.join(repo, "campus_gyor_gz_application", "config", "traffic_lanes.json"))
    p.add_argument("--plot")
    args = p.parse_args()

    lanes = read_lanelets(args.osm)
    starts = defaultdict(list)
    for i, l in lanes.items():
        starts[l["left"][0], l["right"][0]].append(i)
    succ = {i: starts.get((l["left"][-1], l["right"][-1]), []) for i, l in lanes.items()}
    area = [Path(l["poly"]) for l in lanes.values()]     # all roads, also those without a way back


    def restrict(keep):
        return ({i: lanes[i] for i in sorted(keep)},
                {i: sorted(b for b in succ[i] if b in keep) for i in sorted(keep)})
    lanes, succ = restrict(largest_scc(succ))

    ground = read_ground(args.ground)
    for l in lanes.values():
        c = (resample(l["L"], 200) + resample(l["R"], 200)) / 2
        length = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        P = l["P"] = resample(c, max(3, int(round(length / STEP)) + 1))
        l["S"] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        l["len"] = l["S"][-1]
        z = ground(P[:, 0], P[:, 1])
        if np.ma.getmaskarray(z).any():
            raise SystemExit("lanelet off the ground mesh")
        l["Z"] = np.asarray(z) + ASPHALT
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        q = P + OVERTAKE * np.c_[-t[:, 1], t[:, 0]]
        l["left"] = q
        l["free"] = np.any([a.contains_points(q) for a in area], axis=0)
    models, owner = os.path.join(os.path.dirname(here), "models"), np.concatenate([[i] * len(l["P"]) for i, l in lanes.items()])
    Z = np.concatenate([l["Z"] for l in lanes.values()])
    walls = set(owner[obstructed(np.vstack([l["P"] for l in lanes.values()]), Z, models)].tolist())
    side = obstructed(np.vstack([l["left"] for l in lanes.values()]), Z, models)
    for i, l in lanes.items():
        l["free"] &= ~side[owner == i]
    print("obstacle on the way, left out:", *sorted(walls), "| by hand:", *sorted(SKIP))
    walls |= SKIP
    lanes, succ = restrict(set(lanes) - walls)
    lanes, succ = restrict(largest_scc(succ))
    ring = {i for i in lanes if cycle_length(i, lanes, succ) < RING_LENGTH}
    conf = conflicts(lanes, succ)

    data = {"source": os.path.basename(args.osm),
            "lanes": {str(i): {"limit": l["limit"], "ring": int(i in ring), "next": succ[i],
                               "xyz": [[round(float(v), 2) for v in q] for q in np.c_[l["P"], l["Z"]]],
                               "left": "".join(str(int(f)) for f in l["free"])} for i, l in lanes.items()},
            "conflicts": [[round(float(v), 1) if k % 3 else v for k, v in enumerate(c)] for c in conf]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(json.dumps(data, separators=(",", ":")).replace('},"', '},\n"') + "\n")
    print(f"{len(lanes)} lanelets, {sum(l['len'] for l in lanes.values()):.0f} m, {len(ring)} in roundabouts, "
          f"{len(conf)} conflicts -> {args.out} ({os.path.getsize(args.out) / 1024:.0f} kB)")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(18, 18))
        for i, l in lanes.items():
            col = "tab:purple" if i in ring else {5: "tab:red", 10: "tab:orange", 20: "tab:green"}.get(l["limit"], "tab:blue")
            plt.plot(*l["P"].T, color=col, lw=1)
            plt.text(*l["P"][len(l["P"]) // 2], str(i), fontsize=4)
        for a, a0, a1, b, b0, b1 in conf:
            for i, u, v in ((a, a0, a1), (b, b0, b1)):
                m = (lanes[i]["S"] >= u) & (lanes[i]["S"] <= v)
                plt.plot(*lanes[i]["P"][m].T, "k", lw=3, alpha=0.3)
        plt.axis("equal")
        plt.savefig(args.plot, dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
