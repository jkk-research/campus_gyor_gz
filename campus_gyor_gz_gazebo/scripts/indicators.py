#!/usr/bin/env python3
"""Turn signals of the vehicles: blinks the lamps of the Gazebo models.

  in   /<vehicle>/indicators       std_msgs/String: off | left | right | hazard, holds until the next one
       /<vehicle>/odom             nav_msgs/Odometry, only its stamp and only while it blinks: simulation time
  out  /<vehicle>/indicator_left   std_msgs/Bool, lamp lit or dark, sent twice when it changes
       /<vehicle>/indicator_right

Twice, because the TriggeredPublisher of Gazebo sometimes acts on a message only when the next one comes
(1 in 12 on a busy computer), and a lamp that missed its last one would stay lit.
"""
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, String

SIDES = ('left', 'right')
STATES = {'off': (), 'left': ('left',), 'right': ('right',), 'hazard': SIDES}


class Vehicle:
    def __init__(self, node, name):
        self.node, self.name, self.period = node, name, node.period
        self.state, self.start = 'off', None
        self.lit, self.again = dict.fromkeys(SIDES, False), dict.fromkeys(SIDES, False)
        self.pub = {s: node.create_publisher(Bool, f'/{name}/indicator_{s}', 10) for s in SIDES}
        node.create_subscription(String, f'/{name}/indicators', self.command, 10)
        self.odometry = None

    def command(self, msg):
        state = msg.data.strip().lower()
        if state == 'false':            # ros2 topic pub "data: off": YAML reads off as a boolean
            state = 'off'
        if state not in STATES:
            self.node.get_logger().warn(f"/{self.name}/indicators: '{msg.data}' is none of {', '.join(STATES)}")
        elif state != self.state:       # repeated commands do not disturb the rhythm
            self.state, self.start = state, None
            if self.odometry is None:
                self.odometry = self.node.create_subscription(Odometry, f'/{self.name}/odom', self.clock, qos_profile_sensor_data)

    def clock(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.start is None:
            self.start = t              # begins lit
        on = (t - self.start) % self.period < self.period / 2
        for s in SIDES:
            lit = on and s in STATES[self.state]
            changed = lit != self.lit[s]
            if changed or self.again[s]:
                self.lit[s], self.again[s] = lit, changed
                self.pub[s].publish(Bool(data=lit))
        if self.odometry is not None and self.state == 'off' and not any((*self.lit.values(), *self.again.values())):
            self.node.destroy_subscription(self.odometry)
            self.odometry = None


class Indicators(Node):
    def __init__(self):
        super().__init__('indicators')
        self.period = self.declare_parameter('period', 0.7).value      # [s], 86 flashes per minute
        self.vehicles = [Vehicle(self, name) for name in
                         self.declare_parameter('vehicles', ['nissan9', 'lexus3']).value]


def main():
    rclpy.init()
    try:
        rclpy.spin(Indicators())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():           # publishing while the launch shuts down is no error
            raise


if __name__ == '__main__':
    main()
