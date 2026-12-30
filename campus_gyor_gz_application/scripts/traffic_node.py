#!/usr/bin/env python3
"""Moves the traffic of the Gyor campus in Gazebo, cars, pedestrians and cyclists, and publishes ground truth.

  in   /traffic/<name>/odom, /<ego>/odom          nav_msgs/Odometry (map frame, from Gazebo)
  out  /traffic/<name>/cmd_vel                    geometry_msgs/Twist (body frame, to Gazebo)
       /traffic/poses                             tf2_msgs/TFMessage, where all pedestrians and cyclists are, 20 Hz:
                                                  pose_bridge puts them there
       /traffic/<name>/predicted_path             nav_msgs/Path, planned way: the pose stamps lie in the future
       /<ego>/ground_truth/objects                vision_msgs/Detection3DArray, everybody around the ego,
                                                  nearest first, map frame, stamp = odometry of the ego
       /<ego>/ground_truth/markers                visualization_msgs/MarkerArray

The poses of the ground truth are the true ones of Gazebo, the behaviour is in traffic_sim.py and people_sim.py.
Time is taken from the odometry stamps (simulation time).
"""
import math
import signal

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_msgs.msg import TFMessage
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from people_sim import People, Person
from traffic_graph import Graph
from traffic_sim import Body, Traffic

STEP = 0.04         # [s] period of the behaviour and of cmd_vel
WALK = 0.05         # [s] period of the pedestrians and cyclists
EGO_COLOURS = (1.0, 0.8, 0.1, 1.0), (0.3, 0.9, 0.3, 1.0)     # RViz2 marker of each ego
COLOURS = {'car': (0.1, 0.7, 1.0, 0.6), 'pedestrian': (1.0, 0.35, 0.55, 0.8), 'bicycle': (0.75, 0.45, 1.0, 0.8)}
LOST = 1.0          # [m] a car pushed away further than this waits until it is back on its way


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def to_stamp(t):
    ns = int(round(t * 1e9))
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return Quaternion(x=-sy * sp, y=cy * sp, z=sy * cp, w=cy * cp)


def from_yaw_pitch(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])


class Truth:
    """True state of a vehicle from its odometry."""

    def __init__(self, length, width, height, x=0.0, z=0.0):
        self.size, self.offset, self.msg = (length, width, height), (x, z), None

    def update(self, msg):
        p, v = msg.pose.pose.position, msg.twist.twist.linear
        self.t, self.R = seconds(msg.header.stamp), matrix(msg.pose.pose.orientation)
        self.p = np.array([p.x, p.y, p.z])
        self.v, self.speed = self.R @ [v.x, v.y, v.z], v.x
        self.yaw = math.atan2(self.R[1, 0], self.R[0, 0])
        self.yaw_rate, self.msg = msg.twist.twist.angular.z, msg

    def at(self, t):
        """Position of the odometry frame at a time close to the last message."""
        return self.p + self.v * max(-0.15, min(0.15, t - self.t))

    def ground(self, t):
        """Point on the road below the centre of the vehicle."""
        return self.at(t) + self.R @ [self.offset[0], 0, self.offset[1]]


class TrafficNode(Node):
    def __init__(self):
        super().__init__('traffic_node')
        p = self.declare_parameter
        self.names = [n for n in p('vehicles', ['']).value if n]
        kinds = p('kinds', ['']).value
        self.graph_args = p('lanes_file', '').value, p('area', 'campus').value
        self.pedestrians, self.cyclists = ([n for n in p(kind, ['']).value if n] for kind in ('pedestrians', 'cyclists'))
        self.paths_file, self.people_range = p('paths_file', '').value, p('people_range', 100.0).value
        self.seed, self.speed_factor = p('seed', 1).value, p('speed_factor', 0.9).value
        self.range = p('ground_truth_range', 80.0).value
        self.label_size = p('label_size', 3.0).value
        self.gt_period = 1.0 / p('ground_truth_rate', 10.0).value
        step, horizon = p('prediction_step', 0.5).value, p('prediction_horizon', 5.0).value
        self.times = [step * k for k in range(int(round(horizon / step)) + 1)]
        self.kinds = dict(zip(self.names, kinds))

        self.truth, self.cmd, self.path = {}, {}, {}
        for n in self.names:
            self.truth[n] = Truth(4.5, 1.76, 1.45)
            self.cmd[n] = self.create_publisher(Twist, f'/traffic/{n}/cmd_vel', 1)
            self.path[n] = self.create_publisher(Path, f'/traffic/{n}/predicted_path', 1)
            self.create_subscription(Odometry, f'/traffic/{n}/odom', lambda m, n=n: self.on_car(n, m), qos_profile_sensor_data)
        for n in self.pedestrians + self.cyclists:
            self.path[n] = self.create_publisher(Path, f'/traffic/{n}/predicted_path', 1)
        self.poses = self.create_publisher(TFMessage, '/traffic/poses', 1)
        self.objects, self.markers, self.last_gt = {}, {}, {}
        self.egos = [e for e in p('egos', ['nissan9', 'lexus3']).value if e]
        for e in self.egos:
            self.truth[e] = Truth(*p(e, [4.5, 1.8, 1.6, 1.4, -0.3]).value)
            self.objects[e] = self.create_publisher(Detection3DArray, f'/{e}/ground_truth/objects', 5)
            self.markers[e] = self.create_publisher(MarkerArray, f'/{e}/ground_truth/markers', 1)
            self.create_subscription(Odometry, f'/{e}/odom', lambda m, e=e: self.on_ego(e, m), qos_profile_sensor_data)
        self.reset()

    def reset(self):
        self.traffic, self.people, self.first, self.last, self.count, self.logged = None, None, None, None, 0, 0.0
        self.walked, self.touched = None, {}
        self.last_gt = {e: -1.0 for e in self.egos}
        for t in self.truth.values():
            t.msg = None

    # --------------------------------------------------------------- driving
    def on_car(self, name, msg):
        now = seconds(msg.header.stamp)
        self.check(now)
        self.truth[name].update(msg)
        self.tick(now)

    def check(self, now):
        if self.last is not None and now < self.last - 1.0:
            self.get_logger().info('simulation time jumped back: starting again')
            self.reset()

    def tick(self, now, drive=True):
        if self.traffic is None:
            self.first = now if self.first is None else self.first
            if all(self.truth[n].msg for n in self.names + self.egos) or now - self.first > (5.0 if self.names else 1.0):
                self.start(now)
            self.last = self.due = now
            return
        if self.people and now >= self.due - 1e-4:      # first: they are shown as late as this message leaves
            self.due = max(self.due + WALK, now + WALK / 2)
            self.walk(now)
        if drive and now - self.last >= STEP - 1e-6:
            dt, self.last = min(now - self.last, 0.2), now
            self.step(now, dt)

    def start(self, now):
        self.traffic = Traffic(Graph(*self.graph_args), self.seed, self.speed_factor)
        self.traffic.egos = [Body(e, *self.truth[e].size) for e in self.egos]
        self.see_egos(now, 0.0)
        for n in self.names:
            t = self.truth[n]
            if t.msg is None:
                self.get_logger().warning(f'{n}: no odometry, not driven')
            elif not self.traffic.add_car(n, self.kinds.get(n, 'car'), *t.p[:2], t.yaw):
                self.get_logger().warning(f'{n}: not on a lanelet, not driven')
        if self.pedestrians or self.cyclists:
            # the crossings of all roads, also where the traffic does not go: an ego may
            self.people = People(self.paths_file, Graph(self.graph_args[0], 'all'), self.pedestrians, self.cyclists, self.seed, self.people_range)
            self.traffic.crossings = self.people.on_lane
        self.get_logger().info(f'{len(self.traffic.cars)} cars on {len(self.traffic.graph.lanes)} lanelets, '
                               f'{len(self.pedestrians)} pedestrians, {len(self.cyclists)} cyclists')

    def see_egos(self, now, dt):
        for body in self.traffic.egos:
            t = self.truth[body.name]
            if t.msg is not None:
                body.move(*t.ground(now), t.yaw, t.speed, dt)

    def step(self, now, dt):
        self.see_egos(now, dt)
        self.traffic.step(dt)
        self.count += 1
        for car in self.traffic.cars:
            t = self.truth[car.name]
            target = np.array([car.x, car.y, car.z])
            error = target - t.at(now)
            lost = np.linalg.norm(error) > LOST
            if lost and not car.hold:
                self.get_logger().warning(f'{car.name} was pushed off its way at x {t.p[0]:.1f}, y {t.p[1]:.1f}: collision?')
            car.hold = lost
            # speed along the way + correction of the position
            ahead = car.pose(car.s + max(car.v, 0.5) * STEP)
            along = (np.array(ahead[:3]) - target) / (max(car.v, 0.5) * STEP) * car.v
            pull = 3.0 * error
            size = np.linalg.norm(pull)
            v = t.R.T @ (along + (pull * min(1.0, 3.0 / size) if size > 0 else pull))
            # rotation vector from the true to the wanted attitude, in the body frame
            E = t.R.T @ from_yaw_pitch(ahead[3], ahead[4])
            w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            turn = (ahead[3] - car.yaw + math.pi) % (2 * math.pi) - math.pi
            w = 4.0 * w + [0, 0, turn / (max(car.v, 0.5) * STEP) * car.v]
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.linear.z = (float(q) for q in v)
            cmd.angular.x, cmd.angular.y, cmd.angular.z = (float(np.clip(q, -2, 2)) for q in w)
            self.cmd[car.name].publish(cmd)
        if self.count % 5 == 0:
            self.publish_paths(now)
        if now - self.logged > 60.0:
            self.logged = now
            cars = self.traffic.cars
            if cars:
                self.get_logger().info(
                    f'mean speed {3.6 * sum(c.v for c in cars) / len(cars):.0f} km/h, longest standstill '
                    f'{max(c.stopped for c in cars):.0f} s, passed parked vehicles: {self.traffic.passes}, '
                    f'other way taken: {self.traffic.replans}')

    def walk(self, now):
        """One step of the pedestrians and cyclists. Gazebo shows them where they are in the middle of the period."""
        self.people.step(min(now - self.walked, 0.2) if self.walked is not None else WALK, self.traffic)
        self.walked, self.traffic.busy = now, self.people.busy
        out = TFMessage()
        for p in self.people.people:
            x, y, z, yaw, pitch = p.pose(WALK / 2)
            t = TransformStamped(child_frame_id=p.name)
            t.header.frame_id, t.header.stamp = 'map', to_stamp(now)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
            t.transform.rotation = quaternion(yaw, pitch)
            out.transforms.append(t)
        self.poses.publish(out)
        for p, o in self.people.hits(self.traffic):
            if now - self.touched.get((p.name, o.name), -10.0) > 10.0:
                self.get_logger().warning(f'{o.name} hit {p.name} at x {p.x:.1f}, y {p.y:.1f}')
            self.touched[p.name, o.name] = now

    def publish_paths(self, now):
        self.predicted = {}
        shown = any(m.get_subscription_count() for m in self.markers.values())
        for o in self.traffic.cars + [p for p in (self.people.people if self.people else ()) if not p.hidden]:
            wanted = self.path[o.name].get_subscription_count()
            if not wanted and not shown:
                continue
            poses = [o.pose(t)[:4] for t in self.times] if isinstance(o, Person) else self.traffic.predict(o, self.times)
            self.predicted[o.name] = poses
            if not wanted:
                continue
            path = Path()
            path.header.frame_id, path.header.stamp = 'map', to_stamp(now)
            for dt, (x, y, z, yaw) in zip(self.times, poses):
                q = PoseStamped()
                q.header.frame_id, q.header.stamp = 'map', to_stamp(now + dt)
                q.pose.position.x, q.pose.position.y, q.pose.position.z = float(x), float(y), float(z)
                q.pose.orientation.z, q.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                path.poses.append(q)
            self.path[o.name].publish(path)

    # ---------------------------------------------------------- ground truth
    def on_ego(self, ego, msg):
        t = self.truth[ego]
        self.check(seconds(msg.header.stamp))
        t.update(msg)
        self.tick(t.t, drive=not self.names)
        if t.t - self.last_gt[ego] < self.gt_period - 1e-3 and t.t >= self.last_gt[ego]:
            return
        self.last_gt[ego] = t.t
        shown = self.markers[ego].get_subscription_count()
        if not shown and not self.objects[ego].get_subscription_count():
            return
        near = []        # distance, name, kind, size, centre, attitude, speed
        for n, o in self.truth.items():
            if n != ego and o.msg is not None and abs(o.t - t.t) < 1.0:
                p = o.ground(t.t)
                d = math.hypot(*(p - t.p)[:2])
                if d <= self.range:
                    near.append((d, n, 'car', o.size, p + o.R @ [0, 0, o.size[2] / 2], o.msg.pose.pose.orientation, o.speed))
        for o in self.people.people if self.people else ():
            d = math.hypot(o.x - t.p[0], o.y - t.p[1])
            if d <= self.range and not o.hidden:
                x, y, z, yaw, pitch = o.pose(t.t - (self.walked or t.t))
                near.append((d, o.name, 'bicycle' if o.bike else 'pedestrian', o.size, (x, y, z + o.size[2] / 2), quaternion(yaw, pitch), o.v))
        near.sort(key=lambda q: q[0])
        out = Detection3DArray()
        out.header.frame_id, out.header.stamp = 'map', msg.header.stamp
        for _, n, kind, size, centre, attitude, _ in near:
            d = Detection3D(header=out.header, id=n)
            d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z = (float(q) for q in centre)
            d.bbox.center.orientation = attitude
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = (float(q) for q in size)
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = kind, 1.0
            h.pose.pose = d.bbox.center
            d.results.append(h)
            out.detections.append(d)
        self.objects[ego].publish(out)
        if shown:
            self.markers[ego].publish(self.make_markers(out, near, t, EGO_COLOURS[self.egos.index(ego) % len(EGO_COLOURS)]))

    def make_markers(self, objects, near, ego, colour):
        out = MarkerArray()

        def marker(ns, k, kind, rgba):
            m = Marker(header=objects.header, ns=ns, id=k, type=kind, action=Marker.ADD)
            m.lifetime = Duration(nanosec=400_000_000)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            m.pose.orientation.w = 1.0
            out.markers.append(m)
            return m
        # the ego itself: box and an arrow on its roof, a little larger than its box in the list of the other ego
        length, _, height = ego.size
        for k, (kind, rgba, up, size) in enumerate((
                (Marker.CUBE, colour, height / 2, [q + 0.05 for q in ego.size]),
                (Marker.ARROW, (0.05, 0.05, 0.05, 1.0), height + 0.3, (0.4, 1.3, 1.5)))):
            m = marker('ego', k, kind, rgba)
            p = ego.ground(ego.t) + ego.R @ [0, 0, up]
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(q) for q in p)
            m.pose.orientation = ego.msg.pose.pose.orientation
            m.scale.x, m.scale.y, m.scale.z = (float(q) for q in size)
        m.points = [Point(x=-0.4 * length), Point(x=0.4 * length)]
        for k, ((_, n, kind, _, centre, _, speed), d) in enumerate(zip(near, objects.detections)):
            m = marker('box', k, Marker.CUBE, COLOURS[kind])
            m.pose, m.scale = d.bbox.center, d.bbox.size
            m = marker('label', k, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0))
            letters = self.label_size * (1.0 if kind == 'car' else 0.4)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(q) for q in (centre[0], centre[1], centre[2] + 1 + letters))
            m.scale.z, m.text = letters, f'{n}\n{3.6 * abs(speed):.0f} km/h'
            poses = getattr(self, 'predicted', {}).get(n)
            if poses and abs(speed) > 0.2:
                m = marker('predicted_path', k, Marker.LINE_STRIP, (1.0, 0.6, 0.1, 0.9))
                m.scale.x = 0.25 if kind == 'car' else 0.12
                m.points = [Point(x=float(q[0]), y=float(q[1]), z=float(q[2]) + 0.2) for q in poses]
        return out


def main():
    rclpy.init()
    node = TrafficNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():           # publishing while the launch shuts down is no error
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C and the launch both send one
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
