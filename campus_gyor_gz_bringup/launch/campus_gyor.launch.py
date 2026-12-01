"""Bring up the Gyor campus simulation: Gazebo world + ROS 2 bridge."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    gazebo = get_package_share_directory('campus_gyor_gz_gazebo')

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false', description='server only, no GUI'),
        DeclareLaunchArgument('buildings', default_value='true', description='buildings layer on/off'),
        DeclareLaunchArgument('trees', default_value='true', description='trees layer on/off'),
        DeclareLaunchArgument('lamps', default_value='true', description='bridge lamp posts on/off'),
        DeclareLaunchArgument('ground_texture_simple', default_value='true',
                              description='plain green ground (false: simulator ground colours as reference)'),
        DeclareLaunchArgument('render_engine', default_value='ogre2', description='ogre2 | ogre'),
        DeclareLaunchArgument('world', default_value=os.path.join(gazebo, 'worlds', 'campus_gyor.sdf')),
        DeclareLaunchArgument('bridge', default_value='true', description='start ros_gz_bridge'),
        DeclareLaunchArgument('bridge_config', default_value=os.path.join(gazebo, 'config', 'bridge.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gazebo, 'launch', 'gazebo.launch.py')),
            launch_arguments={
                'bridge': LaunchConfiguration('bridge'),
                'bridge_config': LaunchConfiguration('bridge_config'),
                'world': LaunchConfiguration('world'),
                'headless': LaunchConfiguration('headless'),
                'render_engine': LaunchConfiguration('render_engine'),
                'buildings': LaunchConfiguration('buildings'),
                'trees': LaunchConfiguration('trees'),
                'lamps': LaunchConfiguration('lamps'),
                'ground_texture_simple': LaunchConfiguration('ground_texture_simple'),
            }.items(),
        ),
    ])
