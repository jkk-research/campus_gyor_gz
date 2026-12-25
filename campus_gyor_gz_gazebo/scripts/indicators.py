#!/usr/bin/env python3
"""Turn signals of the vehicles: blinks the lamps of the Gazebo models.

  in   /<vehicle>/indicators       std_msgs/String: off | left | right | hazard, holds until the next one
       /<vehicle>/odom             nav_msgs/Odometry, only its stamp: blinks in simulation time
  out  /<vehicle>/indicator_left   std_msgs/Bool, lamp lit or dark, sent when it changes
       /<vehicle>/indicator_right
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
        self.state, self.start, self.lit = 'off', None, dict.fromkeys(SIDES, False)
        self.pub = {s: node.create_publisher(Bool, f'/{name}/indicator_{s}', 10) for s in SIDES}
        node.create_subscription(String, f'/{name}/indicators', self.command, 10)
        node.create_subscription(Odometry, f'/{name}/odom', self.clock, qos_profile_sensor_data)

    def command(self, msg):
        state = msg.data.strip().lower()
        if state == 'false':            # ros2 topic pub "data: off": YAML reads off as a boolean
            state = 'off'
        if state not in STATES:
            self.node.get_logger().warn(f"/{self.name}/indicators: '{msg.data}' is none of {', '.join(STATES)}")
        elif state != self.state:       # repeated commands do not disturb the rhythm
            self.state, self.start = state, None

    def clock(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.start is None:
            self.start = t              # begins lit
        on = (t - self.start) % self.period < self.period / 2
        for s in SIDES:
            lit = on and s in STATES[self.state]
            if lit != self.lit[s]:
                self.lit[s] = lit
                self.pub[s].publish(Bool(data=lit))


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


if __name__ == '__main__':
    main()
