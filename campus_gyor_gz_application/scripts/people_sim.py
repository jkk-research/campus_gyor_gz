"""Pedestrians and cyclists of the campus: where they go and when they cross the road. No ROS.

  * they live around the egos: who has got too far away from all of them turns up again elsewhere, out of their sight
  * at a fork they go on somewhere, mostly straight on; who comes to the end of a path (a house, a car park) is gone,
    and somebody comes out at another end or from further away
  * pedestrians keep to the right of the paving, cyclists of the red strip; they step aside for each other
  * crosswalk: they step on the road as soon as every vehicle that comes can still stop, and the cars do stop.
    When cars have waited long enough, the next ones let them go first
  * other crossings: they wait for a gap, after a while they turn round
  * on the road they stop in front of a vehicle that will not stop; they go round the corner of a standing one,
    or back if there is no way past it
"""
import json
import math
import random
from bisect import bisect_right

import numpy as np

SIZE = {False: (0.65, 0.56, 1.75), True: (1.74, 0.55, 1.73)}     # length, width, height; True: cyclist
AHEAD = {False: 8.0, True: 25.0}     # [m] the way is known this far ahead
BRAKE = {False: 6.0, True: 3.0}      # [m/s^2] when it has to be
TURN = {False: 5.0, True: 2.5}       # [rad/s] at most, where the way has a sharp corner
STRIP = 1.25             # [m] half width of the strip a vehicle needs on a crossing
KERB, ISLAND = 0.9, 0.4  # [m] they wait this far from that strip: at the kerb, on an island
ROOM = 1.2               # [m] between two strips: enough to wait there
EXTRA = 3.0              # [m] beyond the ends of a lanelet
NOTICE = 60.0            # [m] vehicles further away do not matter
GAP = 2.5                # [s] to spare in front of a vehicle where there is no crosswalk
PATIENCE = 12.0          # [s] cars wait at a crosswalk before they go first
WAIT = 25.0              # [s] before somebody turns round ...
STUCK = 8.0              # ... on the road, in front of a vehicle that stands there
ROUND = 1.3              # [m] they step aside this far to get past the corner of a standing vehicle
CLEAR = 0.6              # [m] from the middle of a person
HIDDEN = (0.0, 0.0, -50.0, 0.0, 0.0)


def arc(P):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]


def apart(X, P):
    """Distance of points from a line."""
    a, d = P[:-1], np.diff(P, axis=0)
    r = X[..., None, :] - a
    r = r - ((r * d).sum(-1) / np.maximum((d ** 2).sum(-1), 1e-12)).clip(0, 1)[..., None] * d
    return np.hypot(r[..., 0], r[..., 1]).min(-1)


class Way:
    """Piece of a path between two junctions, or a crossing."""

    def __init__(self, data):
        P = np.array(data['xyz'], float)
        s = arc(P)
        self.ends, self.kind, self.width, self.length = (data['a'], data['b']), data['k'], data['w'], float(s[-1])
        self.one, self.red = bool(data.get('one')), data.get('red')          # one-way for cyclists; their strip
        self.crossing, self.zebra = 'cross' in data, 'zebra' in data
        u = np.linspace(0, s[-1], max(2, int(round(s[-1] / 0.5)) + 1))
        self.S, self.P = u, np.stack([np.interp(u, s, P[:, k]) for k in range(3)], 1)
        for _ in range(16 if self.crossing else 4):         # the way on to a crosswalk has a corner
            self.P[1:-1] = (self.P[:-2] + 2 * self.P[1:-1] + self.P[2:]) / 4
        t = np.gradient(self.P[:, :2], axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        self.right = np.c_[t[:, 1], -t[:, 0]]
        k = min(4, len(u) - 1)
        self.heading = [q / max(np.hypot(*q), 1e-9) for q in (self.P[k, :2] - self.P[0, :2], self.P[-1 - k, :2] - self.P[-1, :2])]
        self.meets = []          # crossing: (centre line, key) of the lanelets it leads over

    def open_to(self, bike, back):
        return self.kind != 'walk' and not (back and self.one) if bike else self.kind != 'cycle'

    def band(self, bike, back):
        """From, to: where one walks or rides, to the right of the line in the direction of travel."""
        a, b = -self.width / 2, self.width / 2
        if self.red:
            if bike:
                a, b = self.red
            elif self.red[0] - a > b - self.red[1]:
                b = self.red[0]
            else:
                a = self.red[1]
        return (a, b) if back else (-b, -a)


class Group:
    """Lanes of a crossing without room to wait between them."""

    def __init__(self, number, zebra):
        self.number, self.zebra, self.parts, self.go = number, zebra, [], False     # parts: (from, to, key) on the way


class Person:
    def __init__(self, name, bike, rng):
        self.name, self.bike, self.size, self.rng = name, bike, SIZE[bike], rng
        self.pace = rng.uniform(3.6, 5.0) if bike else min(max(rng.gauss(1.35, 0.15), 1.0), 1.7)
        self.side = rng.random()         # how far on the right
        self.hidden, self.retry = True, 0.0
        self.x = self.y = self.z = self.yaw = self.v = 0.0
        self.lag = 0.0                   # [rad] its heading minus that of the way

    def begin(self, net, i, back, s):
        self.P, self.S, self.ways, self.groups = np.zeros((0, 3)), np.zeros(0), [], []
        self.v = self.dodge = self.waited = self.free = 0.0
        self.halt = math.inf             # up to here it goes for sure: the kerb where there is no crosswalk
        self.hidden, self.last, self.queue = False, False, False
        self.append(net, i, back)
        self.s = min(max(s, 0.0), float(self.S[-1]) - 0.1)
        self.groups = [g for g in self.groups if g.parts[-1][1] > self.s]
        for g in self.groups:            # turned round on the road
            g.go = g.parts[0][0] < self.s
        self.extend(net)

    def append(self, net, i, back):
        w = net.ways[i]
        a, b = w.band(self.bike, back)
        half = max((b - a) / 2 - (0.4 if self.bike else 0.3), 0.0)
        off = (a + b) / 2 + half * ((self.side - 0.5) if self.bike and w.one else 0.2 + 0.8 * self.side)
        Q, right = (w.P[::-1], -w.right[::-1]) if back else (w.P, w.right)
        Q = Q.copy()
        Q[:, :2] += right * off
        n, start = len(self.P), 0.0
        if n:                    # from one line to the other where they come closest, and round off the corner
            k, m, r = min(max(n - 6, int(np.searchsorted(self.S, self.s + 1))), n - 1), min(6, len(Q)), 10 if self.bike else 6
            far = np.hypot(*(self.P[k:, None, :2] - Q[None, :m, :2]).transpose(2, 0, 1))
            far += 0.05 * (np.arange(n - k)[::-1, None] + np.arange(m))
            e, f = np.unravel_index(far.argmin(), far.shape)
            n, start = k + int(e) + 1, float(self.S[k + e] - w.S[f])
            P = np.vstack([self.P[:n], Q[f + 1:]])
            a, b = max(n - r, k, 1), min(n + r, len(P) - 1)
            for _ in range(12):
                P[a:b] = (P[a - 1:b - 1] + 2 * P[a:b] + P[a + 1:b + 1]) / 4
            self.S = np.r_[self.S[:a], self.S[a - 1] + np.cumsum(np.hypot(*np.diff(P[a - 1:, :2], axis=0).T))]
            self.P = P
        else:
            self.P, self.S = Q, arc(Q)
        self.ways.append((i, back, start))
        self.line, self.along = self.P.tolist(), self.S.tolist()
        if w.crossing:
            self.cross(i, w, start)
        if self.bike:            # slower in bends
            t = np.stack([np.interp(self.S + d, self.S, self.P[:, k]) for d in (-3, 0, 3) for k in (0, 1)], 1)
            a, b = t[:, 2:4] - t[:, :2], t[:, 4:] - t[:, 2:4]
            bend = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))) / 3
            v = np.sqrt(1.3 / np.maximum(bend, 1e-3)).clip(1.8, self.pace)
            for k in range(len(v) - 2, -1, -1):
                v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 1.6 * (self.S[k + 1] - self.S[k])))
            self.V = v

    def cross(self, i, w, start):
        """The strips of the vehicles on a crossing, on the way of this person."""
        u = np.arange(max(start - 1, self.S[0]), self.S[-1], 0.2)
        X = np.stack([np.interp(u, self.S, self.P[:, k]) for k in (0, 1)], 1)
        on = [(np.flatnonzero(apart(X, Q) < STRIP), key) for Q, key in w.meets]
        parts = [(float(u[k[0]]) - 0.1, float(u[k[-1]]) + 0.1, key) for k, key in on if len(k)]
        for a, b, key in sorted(parts) or [(start, float(self.S[-1]), (i, None))]:
            g = self.groups[-1] if self.groups else None
            if g is None or a > g.parts[-1][1] + ROOM or g.go:
                g = Group(i, w.zebra)
                self.groups.append(g)
            g.parts.append((a, max([b] + [q[1] for q in g.parts]), key))

    def extend(self, net):
        while not self.last and self.S[-1] < self.s + AHEAD[self.bike]:
            i, back, _ = self.ways[-1]
            n, t = net.ways[i].ends[0 if back else 1], -net.ways[i].heading[0 if back else 1]
            out = [(j, b) for j, b in net.out[self.bike].get(n, ()) if j != i]
            if not out:
                self.last = True
                return
            weight = [math.exp((4.0 if self.bike else 1.5) * float(t @ net.ways[j].heading[1 if b else 0]))
                      * (2.5 if net.ways[j].zebra else 0.6 if net.ways[j].crossing else 1.0)
                      * (1.0 if len(net.out[self.bike].get(net.ways[j].ends[0 if b else 1], ())) > 1 else 0.3) for j, b in out]
            self.append(net, *self.rng.choices(out, weight)[0])
        k = int(np.searchsorted(self.S, self.s - 8))
        if k > 20:               # forget what lies behind
            self.P, self.S = self.P[k:], self.S[k:]
            self.line, self.along = self.line[k:], self.along[k:]
            if self.bike:
                self.V = self.V[k:]
            self.ways = [w for w, after in zip(self.ways, self.ways[1:] + [None]) if after is None or after[2] > self.S[0]]

    def turn_round(self, net):
        i, back, start = next(w for w in reversed(self.ways) if w[2] <= self.s)
        w = net.ways[i]
        if not w.open_to(self.bike, not back) and not any(g.go for g in self.groups):
            return
        here, s = (self.x, self.y, self.at(self.s)[2]), w.length - (self.s - start)
        self.begin(net, i, not back, s)
        k = max(int(np.searchsorted(self.S, self.s + 1.0)), 1)               # from where it stands
        self.P = np.vstack([here, self.P[k:]])
        self.S = np.r_[self.s, self.s + np.cumsum(np.hypot(*np.diff(self.P[:, :2], axis=0).T))]
        self.line, self.along = self.P.tolist(), self.S.tolist()
        if self.bike:
            self.V = self.V[k - 1:]

    def at(self, s):
        k = min(max(bisect_right(self.along, s), 1), len(self.along) - 1)
        (x, y, z), (u, v, w) = self.line[k - 1], self.line[k]
        f = min(max((s - self.along[k - 1]) / max(self.along[k] - self.along[k - 1], 1e-9), 0.0), 1.0)
        return x + f * (u - x), y + f * (v - y), z + f * (w - z)

    def pose(self, ahead=0.0):
        """x, y, z, yaw, pitch so many seconds from now at the present speed."""
        if self.hidden:
            return HIDDEN
        s = min(self.s + self.v * ahead, max(self.halt, self.s), self.along[-1])
        reach = 0.53 if self.bike else 0.3
        (x, y, z), (u, v, w) = self.at(s - reach), self.at(s + reach)
        yaw, pitch = math.atan2(v - y, u - x), -math.atan2(w - z, math.hypot(u - x, v - y)) if self.bike else 0.0
        x, y, z = (x + u) / 2, (y + v) / 2, (z + w) / 2
        if not self.bike:        # up and down with every step
            z += 0.025 * abs(math.sin(math.pi * s / 0.7)) * min(self.v, 1.0)
        return x + self.dodge * math.sin(yaw), y - self.dodge * math.cos(yaw), z, yaw + self.lag, pitch


class People:
    def __init__(self, path, graph, pedestrians, cyclists, seed=1, reach=100.0):
        with open(path) as fh:
            self.ways = [Way(w) for w in json.load(fh)['ways']]
        self.graph, self.reach, self.rng, self.time = graph, reach, random.Random(seed), 0.0
        self.people = [Person(n, bike, self.rng) for bike, names in ((False, pedestrians), (True, cyclists)) for n in names]
        self.out, self.places, self.doors = {}, {}, {}
        for bike in (False, True):
            out = self.out[bike] = {}
            for i, w in enumerate(self.ways):
                for back in (False, True):
                    if w.open_to(bike, back):
                        out.setdefault(w.ends[1 if back else 0], []).append((i, back))
            on = [(i, k) for i, w in enumerate(self.ways) if not w.crossing and w.open_to(bike, False) for k in range(0, len(w.S), 4)]
            self.places[bike] = np.array([self.ways[i].P[k, :2] for i, k in on]), on
            # ends of the network from which one can set off
            self.doors[bike] = [(self.ways[i].P[-1 if back else 0, :2], i, back) for ends in out.values() if len(ends) == 1 for i, back in ends
                                if not self.ways[i].crossing]
        self.on_lane = {}        # lanelet -> [(from, to, key)]: where the crossings lie on it
        self.meet_lanes()
        self.coming, self.busy, self.held, self.touched = {}, set(), {}, {}

    def meet_lanes(self):
        """Where the crossings lead over the lanelets of the traffic."""
        for j, w in enumerate(self.ways):
            if not w.crossing:
                continue
            P = w.P[:, :2]
            for i, lane in self.graph.lanes.items():
                Q = lane.P[:, :2]
                if (Q.min(0) > P.max(0) + 1).any() or (Q.max(0) < P.min(0) - 1).any():
                    continue
                a, d, b, e = P[:-1, None], np.diff(P, axis=0)[:, None], Q[None, :-1], np.diff(Q, axis=0)[None]
                det = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
                r = b - a
                with np.errstate(divide='ignore', invalid='ignore'):
                    u, v = ((r[..., 0] * q[..., 1] - r[..., 1] * q[..., 0]) / det for q in (e, d))
                if not ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).any():
                    continue
                # straight on at both ends: the crossing may reach into the next lanelet
                t = np.array([Q[0] - Q[1], Q[-1] - Q[-2]])
                t *= EXTRA / np.hypot(*t.T)[:, None]
                Q = np.vstack([Q[0] + t[0], Q, Q[-1] + t[1]])
                w.meets.append((Q, (j, i)))
                # from where one corner of the front of a vehicle is on it until the last one has left it
                s = np.arange(-EXTRA, lane.length + EXTRA, 0.2)
                X = np.stack([np.interp(s, np.r_[-EXTRA, lane.S, lane.length + EXTRA], Q[:, k]) for k in (0, 1)], 1)
                t = np.gradient(X, axis=0)
                t *= 0.9 / np.hypot(*t.T)[:, None]
                front = X + np.array([-1, 0, 1])[:, None, None] * np.c_[-t[:, 1], t[:, 0]]
                on = np.flatnonzero((apart(front, P) < w.width / 2 + 0.3).any(0))
                self.on_lane.setdefault(i, []).append((float(s[on[0]]), float(s[on[-1]]), (j, i)))

    # -------------------------------------------------------------- vehicles
    def watch(self, traffic):
        """key -> [(way until the front of a vehicle reaches the crossing, negative: it is on it; speed, vehicle)]"""
        self.coming = {}

        def add(key, a, b, o):
            if b > 0 and a < NOTICE:
                self.coming.setdefault(key, []).append((a, abs(o.v), o))
        for car in traffic.cars:
            for a, b, key in traffic.crossings_ahead(car):
                add(key, a - car.s, b - car.s, car)
        for e in traffic.egos:
            if not e.seen:
                continue
            lanes = self.graph.locate(e.x, e.y, e.yaw)
            todo, seen = [(i, -s) for i, s in lanes], set()
            while todo:
                i, s = todo.pop()
                for a, b, key in self.on_lane.get(i, ()):
                    add(key, s + a - e.length / 2, s + b + e.length / 2, e)
                end = s + self.graph.lanes[i].length
                if end < NOTICE and i not in seen:
                    seen.add(i)
                    todo += [(n, end) for n in self.graph.lanes[i].next]
            if not lanes:        # it drives somewhere else: straight on
                c, s = math.cos(e.yaw), math.sin(e.yaw)
                for j, w in enumerate(self.ways):
                    if w.crossing and abs(w.P[0, 0] - e.x) < NOTICE and abs(w.P[0, 1] - e.y) < NOTICE:
                        r = w.P[:, :2] - (e.x, e.y)
                        x, y = r[:, 0] * c + r[:, 1] * s, r[:, 1] * c - r[:, 0] * s
                        k = np.flatnonzero((y[:-1] > 0) != (y[1:] > 0))
                        if len(k):
                            x = x[k[0]] - y[k[0]] * (x[k[0] + 1] - x[k[0]]) / (y[k[0] + 1] - y[k[0]])
                            add((j, None), x - w.width / 2 - e.length / 2, x + w.width / 2 + e.length / 2, e)

    def vehicles(self, key):
        return self.coming.get(key, []) + (self.coming.get((key[0], None), []) if key[1] is not None else [])

    def may_go(self, p, g, egos):
        pace = min(p.pace, 3.0)
        for a, b, key in g.parts:
            if g.zebra and self.held.get(key, 0.0) > PATIENCE:
                return False
            there, gone = max(a - p.s, 0.0) / pace, (b - p.s) / pace + 0.3
            for way, v, o in self.vehicles(key):
                if way < 0.2:                    # on it, or as good as; there may be a way round its nose
                    if g.zebra and way > -1.0 and o.stopped > 2.0:
                        continue
                    return False
                if v < 0.3:
                    if g.zebra or o.stopped > 2.0:
                        continue
                    return False
                late, brake = (1.0, 1.8) if o in egos else (0.4, 2.0)
                if g.zebra and way > v * late + v * v / (2 * brake) + 0.5:       # it can stop
                    continue
                if way / v < gone + (1.0 if g.zebra else GAP) and (way + o.length + 5) / v + 0.5 > there:
                    return False
        return True

    def must_wait(self, p, g):
        """On the way over the road: where to stop in front of a vehicle that does not, if so."""
        pace = max(p.v, 1.0)
        for a, b, key in g.parts:
            room = a + 0.1 - p.size[0] / 2 - p.s         # too late to stop: on, and out of the way
            if a > p.s + 0.1:
                for way, v, o in self.vehicles(key):
                    if way < 0 and o.stopped < 2.0 or (v > 1 and way < v * v / 6 + 0.3 * v and way / v < (b - p.s) / pace + 0.3
                                   and room > p.v ** 2 / (2 * BRAKE[p.bike])):
                        return a - 0.2
        return None

    # ---------------------------------------------------------------- places
    def renew(self, p, traffic, first=False):
        """Puts somebody on a path near one of the egos, or lets them come out of a house."""
        egos = [e for e in traffic.egos if e.seen]
        home = np.array([egos[self.people.index(p) % len(egos)].x, egos[self.people.index(p) % len(egos)].y]) if egos and self.reach else None
        X, on = self.places[p.bike]
        far = np.hypot(*(X - home).T) if home is not None else np.zeros(len(X))
        near = np.array([[q.x, q.y] for q in self.people if not q.hidden and q is not p] or [[1e6, 1e6]])
        cars = np.array([[o.x, o.y] for o in traffic.cars + egos] or [[1e6, 1e6]])

        def free(q):
            return np.hypot(*(near - q).T).min() > 1.5 and np.hypot(*(cars - q).T).min() > 5
        if not first and self.rng.random() < 0.6:
            doors = [d for d in self.doors[p.bike] if home is None or 12 < np.hypot(*(d[0] - home)) < self.reach]
            if doors:
                q, i, back = self.rng.choice(doors)
                if free(q):
                    p.begin(self, i, back, 0.0)
                    return
        lo = 6.0 if first else 0.82 * self.reach
        ok = np.flatnonzero((far >= lo) & (far <= self.reach)) if home is not None else np.arange(len(X))
        for _ in range(10 if len(ok) else 0):
            k = self.rng.choice(ok)
            i, m = on[k]
            back = self.rng.random() < 0.5 and self.ways[i].open_to(p.bike, True)
            if free(X[k]):
                w = self.ways[i]
                p.begin(self, i, back, w.length - w.S[m] if back else w.S[m])
                return
        p.hidden, p.retry = True, self.time + 2.0

    # ------------------------------------------------------------------ step
    def step(self, dt, traffic):
        first = self.time == 0.0
        self.time += dt
        self.watch(traffic)
        egos = [e for e in traffic.egos if e.seen]
        for p in self.people:
            away = egos and self.reach and not p.hidden and min(math.hypot(e.x - p.x, e.y - p.y) for e in egos) > self.reach + 15
            if first or away or not p.hidden and p.last and p.s > p.S[-1] - 0.1 or p.hidden and self.time > p.retry:
                self.renew(p, traffic, first)
                p.lag = 0.0
                p.x, p.y, p.z, p.yaw, _ = p.pose()
        out = [p for p in self.people if not p.hidden]
        if out:
            X, D = np.array([[p.x, p.y] for p in out]), np.array([[math.cos(p.yaw), math.sin(p.yaw)] for p in out])
            R = X[None] - X[:, None]
            ahead, aside = (R * D[:, None]).sum(2), D[:, None, 0] * R[..., 1] - D[:, None, 1] * R[..., 0]      # to the left
            same = D @ D.T
            V = [o for o in traffic.cars + egos if hasattr(o, 'edge')]
            E = np.vstack([o.edge for o in V]) if V else np.full((1, 2), 1e6)
            still = np.repeat([o.stopped > 1.0 for o in V] or [True], [len(o.edge) for o in V] or [1])
            r = E[None] - X[:, None]
            front, left = (r * D[:, None]).sum(2), D[:, None, 0] * r[..., 1] - D[:, None, 1] * r[..., 0]
            car = np.where((front > 0) & (np.abs(left) < CLEAR), front, np.inf).min(1)
            for i, p in enumerate(out):
                near = np.flatnonzero((np.abs(front[i]) < p.size[0] / 2 + 2.5) & (np.abs(left[i]) < 4))
                shift = self.way_round(p, front[i, near], left[i, near], still[near]) if len(near) else 0.0
                self.walk(p, dt, i, out, ahead[i], aside[i], same[i], float(car[i]), shift, egos)
        self.busy = {key for p in out for g in p.groups if g.go for _, b, key in g.parts if p.s < b + p.size[0] / 2}
        held = {}
        for key in self.busy:
            if any(v < 0.3 and way < 4 and o not in egos for way, v, o in self.coming.get(key, ())):
                held[key] = self.held.get(key, 0.0) + dt
        # who has waited goes on being first until it has gone
        for key, t in self.held.items():
            if key not in held and t > PATIENCE and any(way < 6 and o not in egos for way, _, o in self.coming.get(key, ())):
                held[key] = t
        self.held = held

    @staticmethod
    def way_round(p, front, left, still):
        """Sidestep (to the right) past the corner of a standing vehicle; 0: not needed, None: there is no way round."""
        m = front > -p.size[0] / 2 - 0.4
        y = left[m] - p.dodge            # from the line it follows
        if not m.any() or np.abs(y).min() > CLEAR:
            return 0.0
        a, b = CLEAR + 0.05 - y.min(), -(CLEAR + 0.05 + y.max())
        shift = float(a if a < -b else b)
        return shift if still[m].all() and abs(shift) < ROUND else None

    def walk(self, p, dt, i, out, ahead, aside, same, car, shift, egos):
        pace = p.pace if not p.bike else float(np.interp(p.s, p.S, p.V))
        brake = 1.5 if p.bike else 2.5
        half = p.size[0] / 2
        stop = line = p.halt = math.inf  # [m] to go
        p.groups = [g for g in p.groups if p.s < g.parts[-1][1] + 1.0]
        for g in p.groups:
            if g.go:
                q = self.must_wait(p, g)
                if q is not None:
                    stop = min(stop, q - half - p.s)
                continue
            line = g.parts[0][0] - (KERB if g is p.groups[0] or p.s < g.parts[0][0] - 6 else ISLAND) - half - p.s
            if line < (0.3 if not p.bike else p.v * 0.5 + p.v ** 2 / (2 * brake) + 1.0) and self.may_go(p, g, egos):
                g.go, line = True, math.inf
                continue
            stop = min(stop, line)
            if not g.zebra:
                p.halt = p.s + line
            break
        if car < half + 2.5:     # a vehicle in the way
            stop = min(stop, car - half - 0.4)
        dodge, p.queue = shift if shift and line > 1.5 else 0.0, line < 1.0
        # the others
        if p.waited > 4:         # not for ever in each other's way
            p.free = self.time + 3.0
        lateral = 0.75 if p.bike else 0.5
        for k in np.flatnonzero((ahead > 0) & (ahead < (7.0 if p.bike else 3.0)) & (np.abs(aside) < lateral)):
            o = out[k]
            gap = ahead[k] - half - o.size[0] / 2
            if same[k] < -0.3:                       # comes towards us: both step to the right
                dodge = 0.4
            elif o.v < p.v - 0.1 and gap < 1.5 and not p.bike and o.v > 0.3:       # overtake on the left
                dodge = -0.45
            if (self.time > p.free or o.queue and same[k] > 0.3) and (same[k] > -0.3 or gap < 0.3 and o.v < 0.1):
                pace = min(pace, max(0.0, o.v * max(float(same[k]), 0.0) + 1.2 * (gap - 0.3)))
        p.dodge += min(max(dodge - p.dodge, -0.7 * dt), 0.7 * dt)
        if stop < 20:
            pace = min(pace, math.sqrt(2 * brake * max(stop - 0.02, 0.0)))
        p.v = min(max(pace, p.v - BRAKE[p.bike] * dt), p.v + (1.0 if p.bike else 2.0) * dt)
        p.s = min(p.s + p.v * dt, float(p.S[-1]))
        p.extend(self)
        p.waited = p.waited + dt if p.v < 0.1 else max(0.0, p.waited - 2 * dt)
        if p.waited > (STUCK if any(g.go for g in p.groups) else WAIT * (1 + p.side)):
            p.turn_round(self)
            p.waited = 0.0
        p.x, p.y, p.z, yaw, _ = p.pose()
        lag = math.remainder(p.yaw - yaw + p.lag, 2 * math.pi)
        p.lag, yaw = math.copysign(max(abs(lag) - TURN[p.bike] * dt, 0.0), lag), yaw - p.lag
        p.yaw = yaw + p.lag

    def hits(self, traffic, slack=0.0):
        """People within the outline of a vehicle: [(person, vehicle)]."""
        found = []
        for o in traffic.cars + [e for e in traffic.egos if e.seen]:
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            for p in self.people:
                if not p.hidden and abs(p.x - o.x) < 5 and abs(p.y - o.y) < 5:
                    x, y = p.x - o.x, p.y - o.y
                    if abs(x * c + y * s) < o.length / 2 + 0.2 + slack and abs(y * c - x * s) < o.width / 2 + 0.2 + slack:
                        found.append((p, o))
        return found
