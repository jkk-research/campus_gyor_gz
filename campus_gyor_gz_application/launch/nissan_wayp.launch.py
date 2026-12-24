"""Drive the Nissan along a waypoint file with wayp_plan_tools (https://github.com/jkk-research/wayp_plan_tools).

wayp_plan_tools is optional: without it there is only an error message. The simulation
(application.launch.py or campus_gyor.launch.py) must be running, or use application.launch.py nissan:=true.
"""
import os

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch import logging as launch_logging
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PACKAGE = 'campus_gyor_gz_application'
VEHICLE = 'nissan9'
WHEELBASE = 2.7
TARGETS = {'waypoint_topic': 'targetpoints', 'wheelbase': WHEELBASE}
CONTROLLERS = {
    'stanley_control': {'cmd_topic': 'cmd_steering', 'waypoint_topic': 'waypointarray', 'map_frame': 'map',
                        'base_frame': f'{VEHICLE}/base_link', 'wheelbase': WHEELBASE, 'cross_track_err_gain': 1.0,
                        'heading_err_gain': 1.0, 'k_soft': 1.0, 'max_steer': 0.6},
    'single_goal_pursuit': TARGETS,
    'multiple_goal_pursuit': TARGETS,
}


def nodes(context):
    try:
        get_package_prefix('wayp_plan_tools')
    except PackageNotFoundError:
        launch_logging.get_logger('nissan_wayp').error(
            'wayp_plan_tools is not built/sourced: the Nissan is not driven '
            '(git clone https://github.com/jkk-research/wayp_plan_tools)')
        return []
    controller = LaunchConfiguration('controller').perform(context)
    folder, name = os.path.split(os.path.abspath(os.path.expanduser(LaunchConfiguration('route').perform(context))))

    def wayp(executable, parameters):
        return Node(package='wayp_plan_tools', executable=executable, namespace=VEHICLE, output='screen',
                    parameters=[parameters], remappings=[('cmd_vel', 'cmd_steering')])
    return [
        wayp('waypoint_loader', {'file_dir': folder, 'file_name': name, 'waypoint_topic': 'waypointarray',
                                 'per_waypoint_display': 10}),
        wayp('waypoint_to_target', {'lookahead_min': 5.0, 'lookahead_max': 9.0, 'mps_alpha': 3.0, 'mps_beta': 7.0,
                                    'waypoint_topic': 'waypointarray', 'tf_frame_id': f'{VEHICLE}/base_link',
                                    'tf_child_frame_id': 'map'}),
        wayp(controller, CONTROLLERS[controller]),
        Node(package=PACKAGE, executable='steering_to_cmd_vel.py', namespace=VEHICLE, output='screen',
             parameters=[{'wheelbase': WHEELBASE,
                          'keep_distance': ParameterValue(LaunchConfiguration('keep_distance'), value_type=bool)}]),
    ]


def generate_launch_description():
    share = get_package_share_directory(PACKAGE)
    return LaunchDescription([
        DeclareLaunchArgument('route', default_value=os.path.join(share, 'config', 'nissan_route.csv'),
                              description='waypoint file of wayp_plan_tools (x,y,z,yaw,mps,change_flag)'),
        DeclareLaunchArgument('controller', default_value='stanley_control', choices=list(CONTROLLERS),
                              description='controller node of wayp_plan_tools'),
        DeclareLaunchArgument('keep_distance', default_value='true',
                              description='slow down for the traffic ahead (ground truth of traffic_node.py)'),
        OpaqueFunction(function=nodes),
    ])
