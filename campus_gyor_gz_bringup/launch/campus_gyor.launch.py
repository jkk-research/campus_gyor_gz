"""Bring up the Gyor campus simulation: Gazebo world + ROS 2 bridge (+ optional RViz2)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    bringup = get_package_share_directory('campus_gyor_gz_bringup')
    gazebo = get_package_share_directory('campus_gyor_gz_gazebo')

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false', description='server only, no GUI'),
        DeclareLaunchArgument('buildings', default_value='true', description='buildings layer on/off'),
        DeclareLaunchArgument('trees', default_value='true', description='trees layer on/off'),
        DeclareLaunchArgument('lamps', default_value='true', description='bridge lamp posts on/off'),
        DeclareLaunchArgument('ground_texture_simple', default_value='true',
                              description='plain green ground (false: simulator ground colours as reference)'),
        DeclareLaunchArgument('lexus_sensors', default_value='none',
                              description='none | all | lidar | camera | names of config/sensors.yaml, with commas'),
        DeclareLaunchArgument('nissan_sensors', default_value='none', description='the same for the Nissan'),
        DeclareLaunchArgument('ideal_sensors', default_value='false', description='lidars and cameras without their weaknesses'),
        DeclareLaunchArgument('gnss_imu_noise', default_value='false', description='GNSS and IMU with noise'),
        DeclareLaunchArgument('clock_rate', default_value='100', description='ticks of /clock per simulated second'),
        DeclareLaunchArgument('render_engine', default_value='ogre2', description='ogre2 | ogre'),
        DeclareLaunchArgument('world', default_value=os.path.join(gazebo, 'worlds', 'campus_gyor.sdf')),
        DeclareLaunchArgument('bridge', default_value='true', description='start ros_gz_bridge'),
        DeclareLaunchArgument('bridge_config', default_value=os.path.join(gazebo, 'config', 'bridge.yaml')),
        DeclareLaunchArgument('rviz', default_value='false', description='start RViz2'),
        DeclareLaunchArgument('rviz_config', default_value=os.path.join(bringup, 'config', 'campus_gyor.rviz'),
                              description='RViz2 config file'),
        DeclareLaunchArgument('lanelet', default_value='false', description='publish Lanelet2 markers'),
        DeclareLaunchArgument(
            'lanelet_osm',
            default_value=os.path.join(os.path.expanduser('~'), '.cache', 'campus_gyor_gz',
                                     'lanelet2_map_2026_12_28.osm'),
            description='Lanelet2 .osm map file',
        ),
        DeclareLaunchArgument('lanelet_download', default_value='false',
                              description='download Lanelet2 .osm map via wget'),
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
                'lexus_sensors': LaunchConfiguration('lexus_sensors'),
                'nissan_sensors': LaunchConfiguration('nissan_sensors'),
                'ideal_sensors': LaunchConfiguration('ideal_sensors'),
                'gnss_imu_noise': LaunchConfiguration('gnss_imu_noise'),
                'clock_rate': LaunchConfiguration('clock_rate'),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'rviz.launch.py')),
            condition=IfCondition(LaunchConfiguration('rviz')),
            launch_arguments={
                'rviz_config': LaunchConfiguration('rviz_config'),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'lanelet.launch.py')),
            condition=IfCondition(LaunchConfiguration('lanelet')),
            launch_arguments={
                'osm_file_path': LaunchConfiguration('lanelet_osm'),
                'download': LaunchConfiguration('lanelet_download'),
                'rviz': 'false',
            }.items(),
        ),
    ])
