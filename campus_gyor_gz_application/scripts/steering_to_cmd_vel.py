#!/usr/bin/env python3
"""Between the controllers of wayp_plan_tools and an Ackermann vehicle of the simulation.

  in   cmd_steering            geometry_msgs/Twist, linear.x = speed, angular.z = STEERING ANGLE [rad]
       waypointarray           geometry_msgs/PoseArray, the route
       metrics_wayp            std_msgs/Float32MultiArray of waypoint_to_target
       odom                    nav_msgs/Odometry
       ground_truth/objects    vision_msgs/Detection3DArray of traffic_node.py (optional)
       /traffic/<name>/predicted_path  nav_msgs/Path of the cars in it
  out  cmd_vel                 geometry_msgs/Twist, angular.z = YAW RATE [rad/s], as Gazebo expects it
       control_reinit          std_msgs/Bool, see below

The controllers follow the route only, they do not look at the traffic. Therefore the speed is
limited here so that the vehicle keeps its distance to what is ahead on the route and does not
drive into the way of a crossing car (keep_distance:=false switches this off). It stops when the controller falls silent.

The Ackermann plugin of Gazebo Fortress turns the wheels with a fixed gain of 1/s, i.e. one
second late, and path following controllers swing with that. The node knows this lag and
steers further than asked until the wheels are there (steering_lag:=0.0 switches it off).

waypoint_to_target looks for its place on the route once at the start and then only nearby. If
it did so before the first transform arrived, it follows a wrong place and gives its speed. The
node notices this, asks for a new search (control_reinit) and does not drive off before.

Everything is computed at the odometry messages, in simulation time: the simulation may run
slower than real time.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, Float32MultiArray
from vision_msgs.msg import Detection3DArray

from traffic_sim import Body, obstacles, outline

PERIOD = 0.04      # [s] of cmd_vel
MAX_STEER = 0.6    # steering_limit of the vehicle models [rad]
FORESIGHT = 3.0    # [s] of the predicted paths of the others that is watched
AHEAD = 60.0       # [m] of the route that is watched


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class SteeringToCmdVel(Node):
    def __init__(self):
        super().__init__('steering_to_cmd_vel')
        p = self.declare_parameter
        self.wheelbase = p('wheelbase', 2.7).value
        self.acc, self.dec = p('max_acceleration', 1.5).value, p('max_deceleration', 4.0).value
        self.keep, self.gap = p('keep_distance', True).value, p('standstill_gap', 3.5).value
        self.lag, self.response, self.steer = p('steering_lag', 1.0).value, p('steering_response', 0.2).value, 0.0
        self.centre = p('centre', 1.495).value         # vehicle centre ahead of the rear axle [m]
        self.ego = Body('ego', p('length', 4.53).value, p('width', 1.76).value, 1.5)
        self.command, self.heard, self.speed, self.last = Twist(), -math.inf, 0.0, None
        self.route, self.index, self.others, self.reason = None, None, {}, ''
        self.lost, self.asked, self.doubt = True, 0, 0
        self.paths, self.path_subs = {}, {}
        self.pub = self.create_publisher(Twist, 'cmd_vel', 1)
        self.reinit = self.create_publisher(Bool, 'control_reinit', 1)
        self.create_subscription(Float32MultiArray, 'metrics_wayp', self.on_metrics, 1)
        self.create_subscription(Twist, 'cmd_steering', self.on_command, 1)
        self.create_subscription(PoseArray, 'waypointarray', self.on_route, 1)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Detection3DArray, 'ground_truth/objects', self.on_objects, 5)

    def on_command(self, msg):
        self.command, self.heard = msg, time.monotonic()

    def on_route(self, msg):
        P = np.array([[q.position.x, q.position.y] for q in msg.poses])
        if self.route is None or self.route.shape != P.shape or not np.array_equal(self.route, P):
            self.route, self.index = P, None
            self.closed = np.hypot(*(P[0] - P[-1])) < 4.0

    def on_metrics(self, msg):
        if self.route is None or not self.ego.seen or len(msg.data) < 2:
            return
        rear = [self.ego.x - self.centre * math.cos(self.ego.yaw), self.ego.y - self.centre * math.sin(self.ego.yaw)]
        wrong = msg.data[1] > np.hypot(*(self.route - rear).T).min() + 5.0
        self.doubt = self.doubt + 1 if wrong else 0
        # where a closed route begins again it is ahead of the car for a moment: wait 4 s (20 Hz)
        self.lost = wrong and (self.lost or self.doubt > 80)
        self.asked = max(0, self.asked - 1)
        if self.lost and self.asked == 0:
            self.get_logger().info('waypoint_to_target is at a wrong place of the route: asking for a new search')
            self.reinit.publish(Bool(data=True))
            self.asked = 40          # messages, about 2 s

    def on_odom(self, msg):
        q, e = msg.pose.pose, self.ego
        e.yaw, e.v, e.seen = yaw_of(q.orientation), msg.twist.twist.linear.x, True
        e.x = q.position.x + self.centre * math.cos(e.yaw)
        e.y = q.position.y + self.centre * math.sin(e.yaw)
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last is None or now < self.last:        # start, or the simulation was reset
            self.last, self.speed, self.steer = now, 0.0, 0.0
        elif now - self.last >= PERIOD - 1e-3:
            dt, self.last = min(now - self.last, 0.2), now
            self.loop(dt)

    def on_objects(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = {}
        for d in msg.detections:
            c, s = d.bbox.center, d.bbox.size
            o = Body(d.id, s.x, s.y, s.z)
            o.x, o.y, o.yaw, o.t = c.position.x, c.position.y, yaw_of(c.orientation), t
            old = self.others.get(d.id)
            if old is not None and 0 < t - old.t < 1.0:      # the message has no speed
                v = ((o.x - old.x) * math.cos(o.yaw) + (o.y - old.y) * math.sin(o.yaw)) / (t - old.t)
                o.v = 0.5 * old.v + 0.5 * v
            o.edge = outline(o.x, o.y, o.yaw, o.length, o.width)
            now[d.id] = o
            if d.id not in self.path_subs:
                self.path_subs[d.id] = self.create_subscription(
                    Path, f'/traffic/{d.id}/predicted_path', lambda m, n=d.id: self.paths.update({n: m}), 1)
        self.others = now

    def limit(self):
        """Highest speed from which the vehicle can still stop behind what is ahead of it."""
        e, n = self.ego, len(self.route)
        d = np.hypot(*(self.route - [e.x, e.y]).T)
        if self.index is not None:       # stay on the own branch where the route crosses itself
            away = np.abs(np.arange(n) - self.index)
            away = np.minimum(away, n - away) if self.closed else away
            if d[away < 30].min() < 5.0:
                d = np.where(away < 30, d, np.inf)
        self.index = i = int(np.argmin(d))
        k = np.arange(i - 4, i + int(AHEAD / 1.0))
        k = k % n if self.closed else k[(k >= 0) & (k < n)]
        e.P = self.route[k]
        e.S = np.r_[0, np.cumsum(np.hypot(*np.diff(e.P, axis=0).T))]
        e.s = float(e.S[int(np.argmin(np.hypot(*(e.P - [e.x, e.y]).T)))])
        found = obstacles(e, list(self.others.values())) + self.crossing()
        best, why = math.inf, ''
        for gap, v, o, _ in found:
            b = 2.0
            u = -b * 0.8 + math.sqrt(max(0.0, (b * 0.8) ** 2 + v * v + 2 * b * (gap - self.gap)))
            if u < best:
                best, why = max(0.0, u), o.name
        return best, why

    def crossing(self):
        """Obstacles where others will be at the time the vehicle gets there."""
        e, out = self.ego, []
        for o in self.others.values():
            path = self.paths.get(o.name)
            if path is None or o.v < 0.3:
                continue
            ahead = (o.x - e.x) * math.cos(e.yaw) + (o.y - e.y) * math.sin(e.yaw)
            turn = (o.yaw - e.yaw + math.pi) % (2 * math.pi) - math.pi
            if ahead < 0 and abs(turn) < 0.7:       # it follows
                continue
            t0 = path.header.stamp.sec + path.header.stamp.nanosec * 1e-9
            if abs(o.t - t0) > 1.0:
                continue
            for q in path.poses:
                t = q.header.stamp.sec + q.header.stamp.nanosec * 1e-9 - o.t
                if not 0.2 < t <= FORESIGHT:
                    continue
                g = Body(o.name, o.length, o.width, o.height)
                g.x, g.y, g.yaw, g.v = q.pose.position.x, q.pose.position.y, yaw_of(q.pose.orientation), o.v
                g.edge = outline(g.x, g.y, g.yaw, g.length, g.width)
                for hit in obstacles(e, [g]):
                    arrival = max(hit[0], 0.0) / max(e.v, 2.0)
                    if t - 2.0 < arrival < t + 1.0:
                        out.append(hit)
        return out

    def loop(self, dt):
        heard = time.monotonic() - self.heard < 0.5      # the controllers run in real time
        want, why = self.command.linear.x if heard and not self.lost else 0.0, ''
        if self.keep and self.route is not None and self.ego.seen and want > 0:
            most, why = self.limit()
            want, why = (most, why) if most < want else (want, '')
        if want < 0.3 and self.reason != why:
            self.get_logger().info(f'waiting for {why}' if why else 'stopped')
        self.reason = why if want < 0.3 else ''
        self.speed += min(self.acc * dt, max(-self.dec * dt, want - self.speed))
        steer = max(-MAX_STEER, min(MAX_STEER, self.command.angular.z))
        if self.lag > 0:         # self.steer: where the wheels are now
            steer = max(-MAX_STEER, min(MAX_STEER, self.steer + self.lag / self.response * (steer - self.steer)))
            if self.speed > 0.05:       # the plugin does not steer at standstill
                self.steer += (steer - self.steer) * dt / self.lag
        out = Twist()
        out.linear.x = float(self.speed)
        out.angular.z = float(self.speed * math.tan(steer) / self.wheelbase)
        self.pub.publish(out)


def main():
    rclpy.init()
    node = SteeringToCmdVel()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():           # publishing while the launch shuts down is no error
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
