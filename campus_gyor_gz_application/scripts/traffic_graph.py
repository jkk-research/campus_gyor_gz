"""Lane graph of the campus traffic (config/traffic_lanes.json) and start places. No ROS."""
import heapq
import json
import random
from collections import defaultdict

import numpy as np

# area -> (x min, y min, x max, y max) of the lanelets used, map frame
AREAS = {'campus': (-320.0, -260.0, 260.0, 230.0),
         'all': (-1e9, -1e9, 1e9, 1e9)}


class Lane:
    def __init__(self, key, data):
        self.id = key
        self.P = np.array(data['xyz'], float)
        self.S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P[:, :2], axis=0), axis=1))]
        self.length = float(self.S[-1])
        self.limit = data['limit'] / 3.6
        self.ring = bool(data['ring'])
        self.next = data['next']
        self.left = np.array([c == '1' and not self.ring for c in data['left']])   # no passing in a roundabout
        self.zones = []      # (conflict index, side, start, end)


class Graph:
    def __init__(self, path, area='campus'):
        with open(path) as fh:
            data = json.load(fh)
        x0, y0, x1, y1 = AREAS[area]
        lanes = {int(i): Lane(int(i), l) for i, l in data['lanes'].items()}
        inside = {i for i, l in lanes.items()
                  if (l.P[:, 0] >= x0).all() and (l.P[:, 0] <= x1).all()
                  and (l.P[:, 1] >= y0).all() and (l.P[:, 1] <= y1).all()}
        keep = self.scc(inside, lanes)
        self.lanes = {i: lanes[i] for i in sorted(keep)}
        for lane in self.lanes.values():
            lane.next = [n for n in lane.next if n in keep]
        self.conflicts = [c for c in data['conflicts'] if c[0] in keep and c[3] in keep]
        for k, (a, a0, a1, b, b0, b1) in enumerate(self.conflicts):
            self.lanes[a].zones.append((k, 0, a0, a1))
            self.lanes[b].zones.append((k, 1, b0, b1))
        self.usable = set(self.lanes)
        self.pred = defaultdict(list)
        for i, lane in self.lanes.items():
            for n in lane.next:
                self.pred[n].append(i)
        # where each conflict area is: points of both lanelets in it
        self.conflict_pts = []
        for a, a0, a1, b, b0, b1 in self.conflicts:
            self.conflict_pts.append(np.vstack([
                q.P[(q.S >= u - 0.1) & (q.S <= v + 0.1), :2] for q, u, v in ((self.lanes[a], a0, a1), (self.lanes[b], b0, b1))]))
        # all centreline points, to find the lanelets a vehicle is on
        self.pts = np.vstack([l.P for l in self.lanes.values()])
        self.pt_lane = np.concatenate([[i] * len(l.P) for i, l in self.lanes.items()])
        self.pt_s = np.concatenate([l.S for l in self.lanes.values()])
        self.pt_yaw = np.concatenate([np.arctan2(*np.gradient(l.P[:, :2], axis=0).T[::-1]) for l in self.lanes.values()])

    @staticmethod
    def scc(ids, lanes):
        """Largest set of lanelets from which every other one of the set can be reached."""
        succ = {i: [n for n in lanes[i].next if n in ids] for i in ids}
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
        left, best = set(ids), set()
        while left:
            a = min(left)
            c = reach(succ, a) & reach(pred, a)
            left -= c
            if len(c) > len(best):
                best = c
        return best

    def way(self, start, goal):
        """Quickest way: lanelets from start to goal, start included, goal not."""
        todo, best = [(0.0, start, None)], {}
        while todo:
            t, i, before = heapq.heappop(todo)
            if i in best:
                continue
            best[i] = before
            for n in self.lanes[i].next:
                if n == goal:
                    out = [i]
                    while best[out[-1]] is not None:
                        out.append(best[out[-1]])
                    return out[::-1]
                heapq.heappush(todo, (t + self.lanes[n].length / self.lanes[n].limit, n, i))
        raise ValueError(f'no way from {start} to {goal}')

    def close(self, blocked):
        """Take blocked lanelets out of the route choice; only what still has a way back stays."""
        self.usable = self.scc(set(self.lanes) - set(blocked), self.lanes)

    def can_pass(self, lane, s, behind, ahead):
        """Is there road on the left all along a stretch around s, on every way through?"""
        for reach, step in ((ahead, 1), (behind, -1)):
            todo = [(lane, s if step > 0 else self.lanes[lane].length - s)]    # start on the lanelet, in search direction
            while todo:
                i, start = todo.pop()
                q = self.lanes[i]
                along = (q.S if step > 0 else q.length - q.S) - start
                if not q.left[(along >= 0) & (along <= reach)].all():
                    return False
                if q.length - start < reach:
                    todo += [(n, start - q.length) for n in (q.next if step > 0 else self.pred[i])]
        return True

    def locate(self, x, y, yaw, dist=1.6, angle=0.8):
        """[(lanelet, s)] of the lanelets the pose is on, nearest first."""
        d = np.hypot(self.pts[:, 0] - x, self.pts[:, 1] - y)
        near = np.flatnonzero(d <= dist)
        out = {}
        for k in near[np.argsort(d[near])]:
            i, a = int(self.pt_lane[k]), self.pt_yaw[k]
            if abs((a - yaw + np.pi) % (2 * np.pi) - np.pi) < angle and i not in out:
                s = self.pt_s[k] + (x - self.pts[k, 0]) * np.cos(a) + (y - self.pts[k, 1]) * np.sin(a)
                out[i] = float(min(max(s, 0.0), self.lanes[i].length))
        return list(out.items())

    def spawn(self, count, keep_clear=(), seed=1, gap=16.0):
        """count start poses (x, y, z, yaw), spread evenly, away from conflicts and keep_clear points."""
        blocked = {i for x, y in keep_clear for i, _ in self.near(x, y)}
        usable = self.scc(set(self.lanes) - blocked, self.lanes)
        cand = []
        for i in sorted(usable):
            lane = self.lanes[i]
            if lane.ring:
                continue
            for k in range(1, len(lane.S) - 1, 3):
                if any(a - 6 < lane.S[k] < b + 6 for _, _, a, b in lane.zones):
                    continue
                t = lane.P[k + 1] - lane.P[k - 1]
                cand.append((*lane.P[k], float(np.arctan2(t[1], t[0]))))
        cand = np.array(cand)
        chosen = [np.array(p, float) for p in keep_clear]
        if not chosen:
            chosen = [cand[random.Random(seed).randrange(len(cand)), :2]]
        dist = np.min([np.hypot(*(cand[:, :2] - p).T) for p in chosen], axis=0)
        rng, out = random.Random(seed), []
        while len(out) < count:
            good = np.flatnonzero(dist > max(gap, 0.75 * dist.max()))
            if not len(good):
                break
            k = rng.choice(list(good))
            out.append(tuple(float(v) for v in cand[k]))
            dist = np.minimum(dist, np.hypot(*(cand[:, :2] - cand[k, :2]).T))
        return out

    def near(self, x, y, dist=1.6):
        d = np.hypot(self.pts[:, 0] - x, self.pts[:, 1] - y)
        return {(int(i), 0) for i in self.pt_lane[d < dist]}
