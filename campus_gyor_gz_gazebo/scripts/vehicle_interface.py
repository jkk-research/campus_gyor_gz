#!/usr/bin/env python3
"""The interface of the real cars (nissan_bridge, lexus_bringup, NovAtel driver) on the Gazebo models.

  in   /<vehicle>/cmd_vel                      geometry_msgs/Twist: linear.x [m/s], angular.z = yaw rate [rad/s];
                                               holds until the next one. Below 1 mm/s the car stands and only turns
                                               its front wheels to the curve angular.z / linear.x
       /<vehicle>/wheel_odom                   nav_msgs/Odometry of the Ackermann plugin, from the wheels and the steering
       /<vehicle>/odom                         nav_msgs/Odometry, true pose
  out  /<vehicle>/cmd_vel_gazebo               geometry_msgs/Twist, to the Ackermann plugin
       /<vehicle>/vehicle_status               geometry_msgs/TwistStamped: wheel speed [m/s], yaw rate [rad/s]
                                               (the real Lexus still puts the angle of its steering wheel there)
       /<vehicle>/vehicle_steering_tire_angle  std_msgs/Float64, angle of the front wheels [rad]
       /<vehicle>/vehicle_speed_kmph           std_msgs/Float64 (lexus3: Float32)
       /<vehicle>/gps/nova/fix                 sensor_msgs/NavSatFix, WGS84
       /<vehicle>/gps/nova/current_pose        geometry_msgs/PoseStamped, map frame
       /<vehicle>/gps/nova/imu/data_raw        sensor_msgs/Imu: acceleration with gravity, no orientation
       /<vehicle>/gps/nova/imu/data            sensor_msgs/Imu: orientation, acceleration without gravity

All values belong to base_link (middle of the rear axle), 50 Hz, stamped in simulation time; what nobody
listens to is not computed. They are free of noise; with the parameter noise the GNSS and the IMU err as
much as those of the real car do.

Steering: the Ackermann plugin of Gazebo Fortress turns the front wheels with a fixed gain of 1/s, a
second late, and straightens them at standstill. Here it is asked for more until the wheels are where
cmd_vel wants them. Parameters: <vehicle>.steering_response, time constant [s]; <vehicle>.steering_rate,
limit [rad/s], 0 = none (3.3 / 14.8 = 0.22 in the speed_control of the real Lexus).
"""
import math
import random

import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Float32, Float64

WHEELBASE = {'nissan9': 2.7, 'lexus3': 2.789}      # [m]
SPEED = -5.0, 15.0                                 # [m/s] and
SPEED_UP, SLOW_DOWN = 3.0, 6.0                     # [m/s2], the limits of the plugin (model.sdf)
LOCK = math.atan(math.sin(0.6))                    # [rad], furthest angle of the plugin with its steering_limit 0.6
STAND = 0.001                                      # [m/s], slower commands only turn the front wheels
TURN = 0.002                                       # [rad/s], yaw rate that turns the wheels to the lock at standstill
HOLD = 1.0                                         # [s] after the last cmd_vel the wheels are held at standstill
MAP_ORIGIN = 697237.0, 5285644.0                   # UTM 33N of the map frame (map_gyor_0) [m]
MAP_HEIGHT = 159.35                                # [m] above the ellipsoid, median of a drive with GNSS
SMOOTHING = 0.15                                   # [s] of the accelerations: the models have no suspension
GRAVITY = 9.81
# with noise: errors of the position [m] and of roll, pitch, yaw [rad] wander within WANDER seconds, those of the
# IMU [rad/s], [m/s2] jump. Position and RATE as the receiver of the real car had them on 3 December 2026, the others
# are guesses
WANDER, POSITION, ANGLES = 60.0, (0.01, 0.01, 0.02), (0.0005, 0.0005, 0.002)
RATE, ACCELERATION = 0.0003, 0.02


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def within(x, limit):
    return max(-limit, min(limit, x))


def approach(x, goal, up, down):
    return min(goal, x + up) if goal > x else max(goal, x - down)


def turned(q, roll, pitch, yaw):
    """q after a turn by small angles about the axes of the car."""
    out, (x, y, z) = Quaternion(), (roll / 2, pitch / 2, yaw / 2)
    out.x, out.y, out.z = q.x + q.w * x + q.y * z - q.z * y, q.y + q.w * y + q.z * x - q.x * z, q.z + q.w * z + q.x * y - q.y * x
    out.w = q.w - q.x * x - q.y * y - q.z * z
    return out


def latitude_longitude(east, north):
    """UTM 33N -> WGS84 [deg], Krueger series (better than 1 mm)."""
    f, k = 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    a = 6378137.0 / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64) * k
    x, y = north / a, (east - 500000.0) / a
    beta = n / 2 - 2 * n ** 2 / 3 + 37 * n ** 3 / 96, n ** 2 / 48 + n ** 3 / 15, 17 * n ** 3 / 480
    delta = 2 * n - 2 * n ** 2 / 3 - 2 * n ** 3, 7 * n ** 2 / 3 - 8 * n ** 3 / 5, 56 * n ** 3 / 15
    u = x - sum(b * math.sin(2 * j * x) * math.cosh(2 * j * y) for j, b in enumerate(beta, 1))
    v = y - sum(b * math.cos(2 * j * x) * math.sinh(2 * j * y) for j, b in enumerate(beta, 1))
    chi = math.asin(math.sin(u) / math.cosh(v))
    lat = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(delta, 1))
    return math.degrees(lat), 15.0 + math.degrees(math.atan2(math.sinh(v), math.cos(u)))


class Vehicle:
    def __init__(self, node, name):
        self.name, self.log = name, node.get_logger()
        self.wheelbase = node.declare_parameter(f'{name}.wheelbase', WHEELBASE.get(name, 2.7)).value
        self.rate = node.declare_parameter(f'{name}.steering_rate', 0.0).value or math.inf
        self.response = node.declare_parameter(f'{name}.steering_response', 0.2).value
        self.wish, self.heard, self.active = (0.0, 0.0), 0.0, False      # (speed, angle) of cmd_vel, its time, not there yet
        self.speed = self.steer = 0.0              # on the way to the wish
        self.wheels = self.angle = 0.0             # measured: speed, angle of the front wheels
        self.sent = 0.0, 0.0                       # last command to the plugin
        self.time, self.pose_time, self.smooth = None, None, None
        self.noise = node.noise
        self.errors = [random.gauss(0, s) for s in POSITION + ANGLES]

        def out(kind, topic):
            return node.create_publisher(kind, f'/{name}/{topic}', 10)
        self.command = out(Twist, 'cmd_vel_gazebo')
        self.status = out(TwistStamped, 'vehicle_status')
        self.tire_angle = out(Float64, 'vehicle_steering_tire_angle')
        self.kmph_type = Float32 if name == 'lexus3' else Float64
        self.kmph = out(self.kmph_type, 'vehicle_speed_kmph')
        self.fix, self.pose = out(NavSatFix, 'gps/nova/fix'), out(PoseStamped, 'gps/nova/current_pose')
        self.imu_raw, self.imu = out(Imu, 'gps/nova/imu/data_raw'), out(Imu, 'gps/nova/imu/data')
        node.create_subscription(Twist, f'/{name}/cmd_vel', self.on_command, 10)
        node.create_subscription(Odometry, f'/{name}/wheel_odom', self.on_wheels, qos_profile_sensor_data)
        self.node, self.looked, self.odometry = node, -math.inf, None

    # --------------------------------------------------------------- driving
    def on_command(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            self.log.warning(f'/{self.name}/cmd_vel: not a number, ignored', throttle_duration_sec=5.0)
            return
        if not self.active:                        # somebody else may have driven in between (Teleop panel)
            self.speed, self.steer = self.wheels, self.angle
        # the curve that belongs to v and w, also while the speed is still on its way; v = 0 has none: wheels stay
        angle = within(math.atan(self.wheelbase * w / v), LOCK) if v else self.steer
        v = max(SPEED[0], min(SPEED[1], v)) if abs(v) > STAND else 0.0
        self.wish, self.heard, self.active = (v, angle), self.time or 0.0, True

    def on_wheels(self, msg):
        t, v, w = seconds(msg.header.stamp), msg.twist.twist.linear.x, msg.twist.twist.angular.z
        dt = t - self.time if self.time is not None else 0.0
        self.time, self.wheels = t, v
        if not 0.0 <= t - self.looked < 0.2:
            self.looked = t
            self.look_for_listeners()
        if not 0.0 < dt < 0.5:                     # start, or the simulation was reset
            return
        if abs(v) > 0.05:
            self.angle = math.atan(self.wheelbase * w / v)
        else:                                      # not seen at standstill: what the plugin does with the command
            self.angle += (self.plugin_goal() - self.angle) * (1 - math.exp(-dt))
        if self.active:
            self.drive(dt)
        if self.status.get_subscription_count():
            out = TwistStamped()
            out.header.stamp, out.header.frame_id = msg.header.stamp, f'{self.name}/base_link'
            out.twist.linear.x, out.twist.angular.z = v, w
            self.status.publish(out)
        if self.tire_angle.get_subscription_count():
            self.tire_angle.publish(Float64(data=self.angle))
        if self.kmph.get_subscription_count():
            self.kmph.publish(self.kmph_type(data=3.6 * v))

    def plugin_goal(self):
        """Angle the plugin turns the wheels to."""
        v, w = self.sent
        if abs(w) < 0.001:
            return 0.0
        return within(math.atan(self.wheelbase * w / v), LOCK) if v else math.copysign(LOCK, w)

    def drive(self, dt):
        v, angle = self.wish
        self.speed = approach(self.speed, v, SPEED_UP * dt, (SLOW_DOWN if self.speed > 0 else SPEED_UP) * dt)
        self.steer = approach(self.steer, angle, self.rate * dt, self.rate * dt)
        error = self.steer - self.angle
        there = self.speed == v and self.steer == angle
        if self.speed:
            there = there and abs(error) < 1e-3
            goal = angle if there else within(self.angle + error / self.response, LOCK)
            w = self.speed * math.tan(goal) / self.wheelbase
        else:                                      # outwards with the lock, back by itself
            there = there and (abs(angle) < 0.01 or self.time - self.heard > HOLD)
            w = math.copysign(TURN, self.steer) if error * self.steer > 0 and not there else 0.0
        self.active = not there
        if (self.speed, w) != self.sent:
            self.sent = self.speed, w
            out = Twist()
            out.linear.x, out.angular.z = self.sent
            self.command.publish(out)

    # --------------------------------------------------------- GNSS and IMU
    def look_for_listeners(self):
        """The true pose is only taken while somebody listens to the GNSS or the IMU: 50 messages a second cost Python much."""
        wanted = any(p.get_subscription_count() for p in (self.fix, self.pose, self.imu_raw, self.imu))
        if wanted and self.odometry is None:
            self.odometry = self.node.create_subscription(Odometry, f'/{self.name}/odom', self.on_pose, qos_profile_sensor_data)
        elif not wanted and self.odometry is not None:
            self.node.destroy_subscription(self.odometry)
            self.odometry = None

    def on_pose(self, msg):
        t, p, q = seconds(msg.header.stamp), msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        if abs(v.x) > 100:                         # the first message: jump from the origin to the starting place
            return
        dt = t - self.pose_time if self.pose_time is not None else 0.0
        self.pose_time = t
        if not 0.0 < dt < 0.5:
            self.smooth = [v.x, v.y, v.z]
        a = [(new - old) / SMOOTHING for new, old in zip((v.x, v.y, v.z), self.smooth)]
        self.smooth = [old + (1 - math.exp(-dt / SMOOTHING)) * SMOOTHING * k for old, k in zip(self.smooth, a)]
        if self.noise:
            if 0.0 < dt < 0.5:
                self.errors = [e * (1 - dt / WANDER) + s * math.sqrt(2 * dt / WANDER) * random.gauss(0, 1)
                               for e, s in zip(self.errors, POSITION + ANGLES)]
            p.x, p.y, p.z = (v + e for v, e in zip((p.x, p.y, p.z), self.errors))

        def message(kind, frame):
            out = kind()
            out.header.stamp, out.header.frame_id = msg.header.stamp, frame
            return out
        if self.pose.get_subscription_count():
            out = message(PoseStamped, 'map')
            out.pose = msg.pose.pose
            if self.noise:
                out.pose.orientation = turned(q, *self.errors[3:])
            self.pose.publish(out)
        if self.fix.get_subscription_count():
            out = message(NavSatFix, f'{self.name}/gps')
            out.latitude, out.longitude = latitude_longitude(MAP_ORIGIN[0] + p.x, MAP_ORIGIN[1] + p.y)
            out.altitude = MAP_HEIGHT + p.z
            out.status.status, out.status.service = NavSatStatus.STATUS_GBAS_FIX, NavSatStatus.SERVICE_GPS
            out.position_covariance[0] = out.position_covariance[4] = 1e-4
            out.position_covariance[8] = 4e-4
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
            self.fix.publish(out)
        for pub, gravity in ((self.imu_raw, GRAVITY), (self.imu, 0.0)):
            if pub.get_subscription_count():
                out = message(Imu, f'{self.name}/gps')
                acceleration = (a[0] + w.y * v.z - w.z * v.y + gravity * 2 * (q.x * q.z - q.w * q.y),
                                a[1] + w.z * v.x - w.x * v.z + gravity * 2 * (q.y * q.z + q.w * q.x),
                                a[2] + w.x * v.y - w.y * v.x + gravity * (1 - 2 * (q.x ** 2 + q.y ** 2)))
                for to, values, error in ((out.angular_velocity, (w.x, w.y, w.z), RATE),
                                          (out.linear_acceleration, acceleration, ACCELERATION)):
                    to.x, to.y, to.z = (random.gauss(value, error) for value in values) if self.noise else values
                if gravity:
                    out.orientation_covariance[0] = -1.0
                else:
                    out.orientation = turned(q, *self.errors[3:]) if self.noise else q
                pub.publish(out)


class VehicleInterface(Node):
    def __init__(self):
        super().__init__('vehicle_interface')
        self.noise = self.declare_parameter('noise', False).value
        self.vehicles = [Vehicle(self, name) for name in
                         self.declare_parameter('vehicles', ['nissan9', 'lexus3']).value]


def main():
    rclpy.init()
    node = VehicleInterface()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():           # publishing while the launch shuts down is no error
            raise


if __name__ == '__main__':
    main()
