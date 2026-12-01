"""Application layer of the Gyor campus simulation (vehicles, scenarios, ...).

Placeholder: starts the simulation via campus_gyor_gz_bringup. Add application
nodes here later.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    bringup = get_package_share_directory('campus_gyor_gz_bringup')
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('bridge', default_value='true'),
        DeclareLaunchArgument('buildings', default_value='true'),
        DeclareLaunchArgument('trees', default_value='true'),
        DeclareLaunchArgument('lamps', default_value='true'),
        DeclareLaunchArgument('ground_texture_simple', default_value='true'),
        DeclareLaunchArgument('render_engine', default_value='ogre2'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'campus_gyor.launch.py')),
            launch_arguments={
                'bridge': LaunchConfiguration('bridge'),
                'headless': LaunchConfiguration('headless'),
                'render_engine': LaunchConfiguration('render_engine'),
                'buildings': LaunchConfiguration('buildings'),
                'trees': LaunchConfiguration('trees'),
                'lamps': LaunchConfiguration('lamps'),
                'ground_texture_simple': LaunchConfiguration('ground_texture_simple'),
            }.items(),
        ),
    ])
