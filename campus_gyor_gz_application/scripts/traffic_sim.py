"""Behaviour of the campus traffic: following, right of way, passing, route choice. No ROS.

How jams are avoided:
  * routes are drawn at random but favour empty roads, only on roads with a way back
  * conflict areas (crossings, merges, narrows, roundabout entries) are reserved. All
    conflict areas without room to stop between them are reserved together, and only when
    there is room behind them: nobody ever stops on a junction. Roundabout traffic goes
    first; who has waited long gets the next turn
  * the ego vehicles are respected: they are followed and given way
  * a stopped ego is passed when the opposite lane is free; where there is no such lane
    its lanelet is closed for the route choice, the others turn off before it
  * a car that waits long takes another way at the next fork
  * a car nose to nose with a stopped ego backs off and lets it go
  * they stop at a crossing somebody is on, or steps on (people_sim.py), and do not stand on one
"""
import math
import random

import numpy as np

HORIZON = 110.0          # planned way ahead [m]
VIEW = 50.0              # look-ahead for other vehicles [m]
CORRIDOR = 1.15          # half width of the way a car needs [m] ...
BESIDE = 1.0             # ... past an ego that is parked beside it
GAP, HEADWAY = 2.2, 1.3  # standstill gap [m], time gap [s]
ACC, DEC = 1.4, 2.2
LATERAL = 1.8            # lateral acceleration in curves [m/s2]
PASS_OFFSET, PASS_SPEED, RAMP = 3.2, 4.0, 9.0
AXLE = 1.35
BOTH = 2                 # 'side' of a conflict area taken as a whole


def outline(x, y, yaw, length, width):
    """Points on the edge of a vehicle, at most ~1 m apart."""
    c, s = math.cos(yaw), math.sin(yaw)
    n = max(3, int(length) + 1)
    u = np.linspace(-length / 2, length / 2, n)
    q = np.vstack([np.c_[u, np.full(n, width / 2)], np.c_[u, np.full(n, -width / 2)],
                   [[length / 2, 0], [-length / 2, 0]]])
    return np.c_[x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]]


def obstacles(car, others):
    """[(gap from the front bumper, speed along the way, vehicle, s of its rear)] in the corridor."""
    m = (car.S > car.s - 3) & (car.S < car.s + VIEW + 5)
    S, P = car.S[m], car.P[m, :2]
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    out = []
    for o in others:
        if (o.x - car.x) ** 2 + (o.y - car.y) ** 2 > (VIEW + 8) ** 2:
            continue
        wide = BESIDE if o.stopped > 3.0 and not isinstance(o, Car) else CORRIDOR
        for pts, moving in [(o.edge, True)] + ([(o.claim, False)] if getattr(o, 'claim', None) is not None else []):
            r = pts[:, None] - P[None]
            k = np.argmin((r ** 2).sum(2), axis=1)
            r = r[np.arange(len(k)), k]
            s = S[k] + (r * t[k]).sum(1)
            hit = (np.abs(r[:, 0] * -t[k, 1] + r[:, 1] * t[k, 0]) < wide) & (s > car.s + 0.5) & (s < S[-1])
            if hit.any():
                j = k[hit][0]
                speed = max(0.0, o.v * float(math.cos(o.yaw) * t[j, 0] + math.sin(o.yaw) * t[j, 1])) if moving else 0.0
                out.append((float(s[hit].min()) - car.s - car.length / 2, speed, o, float(s[hit].min())))
    return sorted(out, key=lambda q: q[0])


class Body:
    """A vehicle as the others see it (centre pose)."""

    def __init__(self, name, length, width, height):
        self.name, self.length, self.width, self.height = name, length, width, height
        self.x = self.y = self.z = self.yaw = self.pitch = self.v = 0.0
        self.stopped = 0.0       # [s] at standstill
        self.seen = False

    def move(self, x, y, z, yaw, v, dt):
        self.x, self.y, self.z, self.yaw, self.v = x, y, z, yaw, v
        self.stopped = self.stopped + dt if abs(v) < 0.2 else 0.0
        self.seen = True


class Car(Body):
    def __init__(self, name, kind):
        super().__init__(name, 4.5, 1.76, 1.45)
        self.kind = kind
        self.route = []          # [(lanelet, s of its start on the way)]
        self.s = 0.0
        self.acc = 0.0
        self.held = []           # [(start, end, {(conflict, side)})] reserved, on the way s
        self.wait = 0.0          # [s] waiting for a reservation
        self.replanned = 0.0
        self.passing = None      # (start, end) of the passing manoeuvre on the way s
        self.knots = []          # its shape, see Traffic.bend
        self.back = None         # s to back off to
        self.backed = -math.inf  # time of the last time it did
        self.hold = False        # pushed off its way: wait
        self.stop_at = math.inf  # s of the stop point, for the prediction

    def pose(self, s):
        """Both axles on the way: position, yaw and pitch come from them."""
        a, b = self.at(s - AXLE), self.at(s + AXLE)
        d = b - a
        return (*((a + b) / 2), math.atan2(d[1], d[0]), -math.atan2(d[2], math.hypot(d[0], d[1])))

    def at(self, s):
        return np.array([np.interp(s, self.S, self.P[:, k]) for k in range(3)])


class Traffic:
    def __init__(self, graph, seed=1, speed_factor=0.9):
        self.graph, self.rng, self.speed_factor = graph, random.Random(seed), speed_factor
        self.cars, self.egos = [], []
        self.locks = {}          # conflict -> {car name: side}
        self.waiting = {}        # (conflict, side) -> longest wait
        self.crossings = {}      # lanelet -> [(from, to, key)] of the pedestrians and cyclists ...
        self.busy = set()        # ... and the keys of those with somebody on them
        self.closed = set()
        self.time = 0.0
        self.passes = self.replans = 0

    # ---------------------------------------------------------------- routes
    def add_car(self, name, kind, x, y, yaw):
        """Put a car on the lanelet at its pose; False if there is none."""
        found = self.graph.locate(x, y, yaw, dist=4.0)
        if not found:
            return False
        car = Car(name, kind)
        lane, s = found[0]
        car.route = [(lane, 0.0)]
        car.s = max(s, AXLE + 0.1)
        self.rebuild(car)
        self.extend(car)
        car.move(*car.pose(car.s)[:4], 0.0, 0.0)
        self.cars.append(car)
        for zone in self.groups(car):        # a car that starts on a conflict area holds it
            if zone[0] - 2 < car.s < zone[1]:
                self.take(car, zone)
        return True

    def rebuild(self, car):
        """Points of the way from the lanelets of the route."""
        P, S, V, L = [], [], [], []
        for i, s0 in car.route:
            lane = self.graph.lanes[i]
            k = 1 if P else 0
            P.append(lane.P[k:])
            S.append(lane.S[k:] + s0)
            V.append(np.full(len(lane.S) - k, lane.limit * self.speed_factor))
            L.append(lane.left[k:])
        car.P, car.S, car.V, car.left = np.vstack(P), np.concatenate(S), np.concatenate(V), np.concatenate(L)
        for _ in range(2):       # round the corners between the lanelets, sideways only: S stays true
            d = (car.P[:-2] - 2 * car.P[1:-1] + car.P[2:]) / 4
            t = car.P[2:] - car.P[:-2]
            t /= np.linalg.norm(t, axis=1)[:, None]
            car.P[1:-1] += d - (d * t).sum(1)[:, None] * t
        self.limit_curves(car)

    @staticmethod
    def limit_curves(car):
        t = np.gradient(car.P[:, :2], car.S, axis=0)
        yaw = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        kappa = np.abs(np.gradient(yaw, car.S))
        v = np.minimum(car.V, np.sqrt(LATERAL / np.maximum(kappa, 1e-3)))
        for k in range(len(v) - 2, -1, -1):      # brake in time
            v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2 * 1.2 * (car.S[k + 1] - car.S[k])))
        car.vmax = np.maximum(v, 1.0)

    def load(self):
        """Cars per lanelet, now and planned."""
        n = {}
        for car in self.cars:
            for i, s0 in car.route:
                if s0 + self.graph.lanes[i].length > car.s:
                    n[i] = n.get(i, 0) + 1
        return n

    def choose(self, lane, load, avoid=None):
        options = self.graph.lanes[lane].next
        good = [n for n in options if n in self.graph.usable] or [n for n in options if n not in self.closed] or options
        if avoid in good and len(good) > 1:
            good = [n for n in good if n != avoid]
        if len(good) == 1:
            return good[0]
        weight = []
        for n in good:       # look down each branch
            cars, length, limit, i = 0, 0.0, [], n
            while length < 120:
                q = self.graph.lanes[i]
                cars += load.get(i, 0)
                length += q.length
                limit.append(q.limit * q.length)
                i = max(q.next, key=lambda m: (m in self.graph.usable, self.graph.lanes[m].limit))
            weight.append((sum(limit) / length) ** 1.5 / (1 + cars) ** 1.5)
        return self.rng.choices(good, weight)[0]

    def extend(self, car):
        """Drop what lies behind, plan on to the horizon. The way keeps its s."""
        changed = False
        while len(car.route) > 1 and car.route[1][1] < car.s - 12 and not (car.passing and car.passing[0] < car.route[1][1]):
            car.route.pop(0)
            changed = True
        load = None
        while car.route[-1][1] + self.graph.lanes[car.route[-1][0]].length < car.s + HORIZON:
            load = self.load() if load is None else load
            i, s0 = car.route[-1]
            car.route.append((self.choose(i, load), s0 + self.graph.lanes[i].length))
            changed = True
        if changed:
            self.rebuild(car)
            if car.passing:
                self.shift(car)

    def replan(self, car, avoid=True):
        """Another way from the next fork that is far enough to turn off."""
        near = max([car.s + car.v ** 2 / (2 * DEC) + 4] + [z[1] for z in car.held] + ([car.passing[1]] if car.passing else []))
        for k in range(len(car.route) - 1):
            i, _ = car.route[k]
            following, start = car.route[k + 1]
            if start < near or len(self.graph.lanes[i].next) < 2:
                continue
            new = self.choose(i, self.load(), following if avoid else None)
            if new != following:
                car.route = car.route[:k + 1] + [(new, start)]
                self.rebuild(car)
                if car.passing:
                    self.shift(car)
                self.extend(car)
                self.replans += 1
                return True
        return False

    # ---------------------------------------------------------- right of way
    def groups(self, car):
        """Conflict areas ahead, joined where a car has no room to stop between them."""
        zones = []
        for i, s0 in car.route:
            for k, side, a, b in self.graph.lanes[i].zones:
                if s0 + b + car.length / 2 > car.s:
                    zones.append((s0 + a - car.length / 2, s0 + b + car.length / 2 + 0.5, (k, side)))
        out = []
        for a, b, key in sorted(zones):
            if out and a - 1.5 < out[-1][1]:
                out[-1][1] = max(b, out[-1][1])
                out[-1][2].add(key)
            else:
                out.append([a, b, {key}])
        return out

    def crossings_ahead(self, car):
        """[(s where the front of the car reaches a crossing, s where its rear has left it, key)]"""
        return [(s0 + a - car.length / 2, s0 + b + car.length / 2, key) for i, s0 in car.route for a, b, key in self.crossings.get(i, ())
                if car.s < s0 + b + car.length / 2 and s0 + a < car.s + 70]

    def take(self, car, zone):
        car.held.append(zone)
        for k, side in zone[2]:
            self.locks.setdefault(k, {})[car.name] = side

    def release(self, car):
        done = [z for z in car.held if car.s > z[1]]
        if done:
            car.held = [z for z in car.held if car.s <= z[1]]
            keep = {k for z in car.held for k, _ in z[2]}
            for z in done:
                for k, _ in z[2]:
                    if k not in keep:
                        self.locks.get(k, {}).pop(car.name, None)

    def is_free(self, car, zone, ego_sides, slow):
        for k, side in zone[2]:
            if any(other != side for name, other in self.locks.get(k, {}).items() if name != car.name):
                return False
            if (k, 1 - side) in ego_sides:
                return False
            # the other side has waited longer: let it go first
            if self.waiting.get((k, 1 - side), 0) > max(8.0, car.wait):
                return False
        # room for this car, and for those that go there before it, behind the conflict areas
        ahead = sum(1 for o in self.cars if o is not car and any(z[2] & zone[2] for z in o.held))
        return slow - zone[1] > (ahead + 1) * (car.length + GAP) - car.length / 2 or slow == math.inf

    # -------------------------------------------------------------- vehicles
    @staticmethod
    def bend(car, S):
        """Share of PASS_OFFSET along the way: smooth steps between the knots (s, share)."""
        w = np.zeros(len(S))
        for (a, u), (b, v) in zip(car.knots, car.knots[1:]):
            m = (S >= a) & (S <= b)
            q = (S[m] - a) / max(b - a, 1e-6)
            w[m] = u + (v - u) * q * q * (3 - 2 * q)
        return w

    def shift(self, car):
        """Bend the way to the left around a stopped vehicle."""
        a, b = car.passing
        t = np.gradient(car.P[:, :2], car.S, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        car.P = car.P.copy()
        car.P[:, :2] += PASS_OFFSET * self.bend(car, car.S)[:, None] * np.c_[-t[:, 1], t[:, 0]]
        car.V = np.where((car.S > a - 2) & (car.S < b + 2), np.minimum(car.V, PASS_SPEED), car.V)
        self.limit_curves(car)

    def try_pass(self, car, rear, ego, others):
        """Plan the way around a stopped ego; also used again when it has moved on meanwhile."""
        share = float(self.bend(car, np.array([car.s]))[0]) if car.passing else 0.0
        old = car.passing, car.knots
        a, end = car.s + AXLE + 0.2, rear + ego.length + 1.0 + car.length / 2 + RAMP
        if car.passing:
            self.rebuild(car)       # the straight way again
            car.passing, start = None, car.passing[0]
            knots = [(car.s - 6, share), (a, share), (a + 1 + RAMP * (1 - share), 1.0), (end - RAMP, 1.0), (end, 0.0)]
        else:
            ramp = min(RAMP, max(4.5, rear - a - 0.5))      # shorter when there is little room
            start, knots = a, [(a, 0.0), (a + ramp, 1.0), (end - RAMP, 1.0), (end, 0.0)]
        if end - RAMP < knots[-3][0]:
            end = knots[-3][0] + RAMP
            knots[-2:] = [(end - RAMP, 1.0), (end, 0.0)]
        if self.may_pass(car, a, end, rear, ego, others):
            car.passing, car.knots = (start, end), knots
            self.passes += old[0] is None
            self.shift(car)
            return True
        car.passing, car.knots = old
        if car.passing:
            self.shift(car)
        return False

    def ahead_of(self, car, ego):
        """Does the ego stand in the lane of the car or half in it, in its direction?"""
        near = np.linalg.norm(car.P[:, :2] - [ego.x, ego.y], axis=1)
        k = int(np.clip(np.argmin(near), 1, len(near) - 2))
        d = car.P[k + 1, :2] - car.P[k - 1, :2]
        turn = (math.atan2(d[1], d[0]) - ego.yaw + math.pi) % (2 * math.pi) - math.pi
        return near[k] < 2.1 and abs(turn) < 0.5

    def back_off(self, car, others, dt):
        """Drive back slowly along the way, while there is room behind."""
        m = car.S < car.s + 1
        S, P = car.S[m], car.P[m, :2]
        room = True
        for o in others:
            d = np.linalg.norm(o.edge[:, None] - P[None], axis=2)
            k = np.argmin(d, axis=1)
            behind = car.s - car.length / 2 - S[k]
            room &= not ((d.min(1) < CORRIDOR + 0.2) & (behind > -0.8) & (behind < 1.8)).any()
        car.acc, car.stop_at = 0.0, car.s
        if room and car.s > max(car.back, car.S[0] + AXLE + 0.3):
            v = max(-0.8, car.v - 0.5 * dt)
            car.s += v * dt
            x, y, z, yaw, car.pitch = car.pose(car.s)
            car.move(x, y, z, yaw, v, dt)
            return
        car.back, car.backed, car.replanned, car.v = None, self.time, 0.0, 0.0
        if car.passing and car.s < car.passing[0] + 0.5:
            car.passing = None
            self.rebuild(car)
        for z in [z for z in car.held if not car.passing and z[0] > car.s - 0.5]:   # in front of the junction again
            car.held.remove(z)
            for k, _ in z[2]:
                self.locks.get(k, {}).pop(car.name, None)

    def may_pass(self, car, a, end, rear, ego, others):
        m = (car.S > a + 2) & (car.S < end - 2)
        if end > car.S[-1] - 5 or not car.left[m].all():
            return False
        if any(o.passing for o in self.cars if o is not car):
            return False
        # the opposite lane must be free, also of those who would arrive meanwhile
        far = end + 45
        q = (car.S > a) & (car.S < far)
        t = np.gradient(car.P[:, :2], car.S, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        lane = (car.P[:, :2] + PASS_OFFSET * np.c_[-t[:, 1], t[:, 0]])[q]
        for o in others:
            if o is not ego and np.linalg.norm(o.edge[:, None] - lane[None], axis=2).min() < 1.5:
                return False
        # conflict areas on the way or beside it are taken for both sides, up to where the car may stop again
        groups = [z for z in self.groups(car) if z[0] < end + 2 and z[1] > a]
        own = {key for z in groups for key in z[2]}
        areas = {k for k, _ in own} | {k for k, pts in enumerate(self.graph.conflict_pts)
                                       if np.linalg.norm(pts[:, None] - lane[None], axis=2).min() < 2.5}
        if any(name != car.name for k in areas for name in self.locks.get(k, {})):
            return False
        if any(key in self.busy and a - 2 < end for a, _, key in self.crossings_ahead(car)):
            return False
        # and the own lane behind the ego, to come back
        last = max([end] + [z[1] for z in groups])
        if any(o is not ego and rear < s < last + car.length + GAP for _, _, o, s in obstacles(car, others)):
            return False
        car.held.append([min([a] + [z[0] for z in groups]), last, own | {(k, BOTH) for k in areas}])
        for k in areas:
            self.locks.setdefault(k, {})[car.name] = BOTH
        return True

    # ------------------------------------------------------------------ step
    def step(self, dt):
        self.time += dt
        everyone = self.cars + [e for e in self.egos if e.seen]
        for o in everyone:
            o.edge = outline(o.x, o.y, o.yaw, o.length, o.width)
        for car in self.cars:
            if car.passing and car.s > car.passing[1]:
                car.passing = None
            m = (car.S > car.s) & (car.S < car.passing[1] + 1) if car.passing else None
            car.claim = car.P[m, :2] if m is not None and m.any() else None
        ego_sides = self.watch_egos()

        plan = []
        for car in self.cars:
            self.release(car)
            self.extend(car)
            others = [o for o in everyone if o is not car]
            obs = obstacles(car, others)
            taken = {frozenset(z[2]) for z in car.held}
            zone = next((z for z in self.groups(car) if frozenset(z[2]) not in taken and not self.covered(car, z)), None)
            plan.append((car, others, obs, zone))

        # reservations: longest waiting first, then roundabout traffic, then the nearest
        asking = []
        for car, _, obs, zone in plan:
            if zone is None:
                car.wait = 0.0
                continue
            dist = zone[0] - car.s
            ring = self.graph.lanes[self.lane_at(car, car.s)].ring
            if dist < car.v ** 2 / (2 * 1.5) + (14 if ring else 7) and not any(s < zone[0] and v < 0.5 for _, v, _, s in obs):
                asking.append((-max(0.0, car.wait - 8), not ring, dist, car.name, car, obs, zone))
        for *_, car, obs, zone in sorted(asking, key=lambda q: q[:4]):
            slow = min([s for _, v, _, s in obs if v < 2.0 and s > zone[0]]
                       + [s + car.length / 2 + 1.0 for s, _, key in self.crossings_ahead(car) if key in self.busy and s > zone[0]],
                       default=math.inf)
            if self.is_free(car, zone, ego_sides, slow):
                self.take(car, zone)
        self.waiting = {}
        for car, _, _, zone in plan:
            if zone is None:
                continue
            if zone in car.held:
                car.wait = 0.0
            elif car.v < 0.3 and zone[0] - car.s < 6:
                car.wait += dt
                for key in zone[2]:
                    self.waiting[key] = max(self.waiting.get(key, 0), car.wait)

        for car, others, obs, zone in plan:
            self.drive(car, others, obs, zone, dt)

    def covered(self, car, zone):
        """The group is held already (its extent may change while the way is planned on)."""
        keys = {q for z in car.held for q in z[2]}
        if not zone[2] <= keys and zone[2] & keys and car.s > zone[0] - 0.5:
            self.take(car, zone)         # inside already: take the rest too
            return True
        return zone[2] <= keys and any(z[0] - 3 < zone[0] < z[1] + 3 for z in car.held)

    def lane_at(self, car, s):
        return next((i for i, s0 in reversed(car.route) if s0 <= s), car.route[0][0])

    def watch_egos(self):
        """Conflict sides an ego is about to use; closes the lanelets a parked ego blocks."""
        sides, blocked = set(), set()
        for e in self.egos:
            if not e.seen:
                continue
            for i, s in self.graph.locate(e.x, e.y, e.yaw):
                if e.stopped > 3.0:
                    if not self.graph.can_pass(i, s, e.length / 2 + RAMP + 8, e.length / 2 + RAMP + 6):
                        blocked.add(i)
                    continue
                reach = e.length / 2 + 2 + 3.5 * abs(e.v)
                todo = [(i, -s)]
                while todo:
                    j, s0 = todo.pop()
                    for k, side, a, b in self.graph.lanes[j].zones:
                        if s0 + b > -e.length / 2 and s0 + a < reach:
                            sides.add((k, side))
                    end = s0 + self.graph.lanes[j].length
                    if end < reach:
                        todo += [(n, end) for n in self.graph.lanes[j].next]
        if blocked != self.closed:
            self.closed = blocked
            self.graph.close(blocked)
            for car in self.cars:
                for _ in range(4):
                    if not any(i in blocked or i not in self.graph.usable for i, s0 in car.route if s0 > car.s):
                        break
                    if not self.replan(car, avoid=False):
                        break
        return sides

    def drive(self, car, others, obs, zone, dt):
        if car.back is not None:
            self.back_off(car, others, dt)
            return
        if (car.stopped > 15.0 and obs and obs[0][2] in self.egos and obs[0][0] < 3.0 and obs[0][2].stopped > 5.0
                and self.time - car.backed > 30.0):
            car.back = car.passing[0] - 1.0 if car.passing else car.s - 7.0
            return
        if car.v > 0.5:
            car.replanned = 0.0
        else:
            car.replanned += dt
            if car.replanned > 15.0 and not car.passing:     # stuck: try another way
                car.replanned = 0.0
                self.replan(car)
        if obs and car.v < 0.5:
            gap, _, o, rear = obs[0]
            if car.passing:      # the rear of the ego may be beside the car already
                rear = car.s + (o.x - car.x) * math.cos(car.yaw) + (o.y - car.y) * math.sin(car.yaw) - o.length / 2
            if o in self.egos and o.stopped > 4.0 and gap < (4 if car.passing else 12) and (car.passing or self.ahead_of(car, o)):
                if self.try_pass(car, rear, o, others):
                    obs = obstacles(car, others)

        v0 = float(np.interp(car.s, car.S, car.vmax))
        acc = ACC * (1 - (car.v / max(v0, 0.1)) ** 4) if car.v <= v0 else max(-DEC, (v0 - car.v) / 0.8)
        car.stop_at = math.inf

        def follow(gap, v, rest):
            want = rest + max(0.0, car.v * HEADWAY + car.v * (car.v - v) / (2 * math.sqrt(ACC * DEC)))
            return ACC * (1 - (car.v / max(v0, 0.1)) ** 4 - (want / max(gap, 0.1)) ** 2)
        for gap, v, o, _ in obs:
            # stay further behind an ego, there must be room to pull out
            rest = 6.0 if o in self.egos and v < 1.0 and not car.passing else GAP
            acc = min(acc, follow(gap, v, rest))
            if v < 0.3:
                car.stop_at = min(car.stop_at, car.s + gap - rest)
        lines = [zone[0]] if zone is not None and zone not in car.held else []
        for a, b, key in self.crossings_ahead(car):
            jam = any(v < 1.0 and s - GAP - car.length / 2 < b and s > a for _, v, o, s in obs if o not in self.egos)
            if (key in self.busy or jam) and car.v ** 2 / (2 * max(a - car.s, 0.05)) < 5:
                lines.append(a)
        for line in lines:
            stop = line - car.s - 0.7
            if stop > -0.7:
                car.stop_at = min(car.stop_at, line - 0.7)
                if car.v ** 2 / (2 * max(stop, 0.05)) > 0.8 or stop < 1.0:
                    acc = min(acc, -min(6.0, car.v ** 2 / (2 * max(stop, 0.05))) if stop < 40 else acc)
                    if stop < 0.3:
                        acc = min(acc, -3.0)
        car.acc = max(-7.0, min(acc, -4.0) if car.hold else acc)
        v = max(0.0, car.v + car.acc * dt)
        car.s += (car.v + v) / 2 * dt
        x, y, z, yaw, car.pitch = car.pose(car.s)
        car.move(x, y, z, yaw, v, dt)

    def predict(self, car, times):
        """Poses (x, y, z, yaw) at the given times ahead: the planned way, current acceleration."""
        s, v, t, out = car.s, car.v, 0.0, []
        for target in times:
            while t < target - 1e-6:
                h = min(0.1, target - t)
                a = car.acc if t < 1.0 else (0.5 if car.stop_at == math.inf else 0.0)
                if car.stop_at < math.inf and v > 0:
                    a = min(a, -v * v / (2 * max(car.stop_at - s, 0.2)))
                v = min(max(0.0, v + a * h), float(np.interp(s, car.S, car.vmax)))
                s = min(s + v * h, car.S[-1] - AXLE)
                t += h
            out.append(car.pose(s)[:4])
        return out
