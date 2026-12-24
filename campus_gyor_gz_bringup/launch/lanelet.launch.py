"""Publish the Gyor campus Lanelet2 (.osm) map as RViz2 markers via lanelet2_rviz2."""
import os
import shutil
import subprocess

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch import logging as launch_logging
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

DEFAULT_OSM_URL = (
    'https://raw.githubusercontent.com/jkk-research/lanelet2_maps/'
    'refs/heads/main/GyorUni/lanelet2_map_2026_12_03.osm'
)
DEFAULT_OSM_PATH = os.path.join(
    os.path.expanduser('~'), '.cache', 'campus_gyor_gz', 'lanelet2_map_2026_12_03.osm'
)


def _download_osm(url, dest_path, log):
    wget = shutil.which('wget')
    if wget is None:
        log.error('wget is not installed; cannot download Lanelet2 OSM map.')
        return False
    parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f'{dest_path}.part'
    log.info(f'Downloading Lanelet2 OSM map from {url} -> {dest_path}')
    try:
        subprocess.run([wget, '-O', tmp_path, url], check=True)
        os.replace(tmp_path, dest_path)
    except subprocess.CalledProcessError as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        log.error(f'wget failed with exit code {exc.returncode}')
        return False
    return True


def _launch_lanelet_node(context):
    log = launch_logging.get_logger('campus_gyor_lanelet')

    try:
        exe = os.path.join(
            get_package_prefix('lanelet2_rviz2'), 'lib', 'lanelet2_rviz2', 'lanelet2_rviz2'
        )
    except PackageNotFoundError:
        exe = None
    if exe is None or not os.access(exe, os.X_OK):
        log.error(
            'lanelet2_rviz2 package is not built/sourced '
            '(https://github.com/jkk-research/lanelet2_rviz2).'
        )
        return []

    osm_path = os.path.expanduser(LaunchConfiguration('osm_file_path').perform(context))
    osm_url = LaunchConfiguration('osm_url').perform(context)
    download = LaunchConfiguration('download').perform(context).lower() in ('true', '1', 'yes', 'on')

    if download:
        if not _download_osm(osm_url, osm_path, log):
            return []
    elif not os.path.isfile(osm_path):
        dest_dir = os.path.dirname(os.path.abspath(osm_path))
        log.error(
            f"Lanelet2 OSM file not found: '{osm_path}'. "
            f'Download it with:\n  wget -P {dest_dir} {osm_url}\n'
            'or run the launch with: download:=true'
        )
        return []

    return [
        Node(
            package='lanelet2_rviz2',
            executable='lanelet2_rviz2',
            name='lanelet_visualizer',
            output='screen',
            parameters=[{
                'frame_id': LaunchConfiguration('frame_id'),
                'osm_file_path': osm_path,
                'speed_color_max': ParameterValue(
                    LaunchConfiguration('speed_color_max'), value_type=float
                ),
                'refresh_freq': ParameterValue(
                    LaunchConfiguration('refresh_freq'), value_type=int
                ),
                'use_elevation': ParameterValue(
                    LaunchConfiguration('use_elevation'), value_type=bool
                ),
            }],
        )
    ]


def generate_launch_description():
    bringup = get_package_share_directory('campus_gyor_gz_bringup')

    return LaunchDescription([
        DeclareLaunchArgument(
            'osm_file_path',
            default_value=DEFAULT_OSM_PATH,
            description='Local path to the Lanelet2 .osm map file',
        ),
        DeclareLaunchArgument(
            'osm_url',
            default_value=DEFAULT_OSM_URL,
            description='URL used when download:=true',
        ),
        DeclareLaunchArgument(
            'download',
            default_value='false',
            description='Download the .osm map via wget before starting lanelet2_rviz2',
        ),
        DeclareLaunchArgument(
            'frame_id',
            default_value='map',
            description='Frame the Lanelet2 map is drawn in',
        ),
        DeclareLaunchArgument(
            'speed_color_max',
            default_value='90.0',
            description='Speed limit mapping to the fast end of the speed tint',
        ),
        DeclareLaunchArgument(
            'refresh_freq',
            default_value='1',
            description='MarkerArray republish rate in Hz (0 = latched once)',
        ),
        DeclareLaunchArgument(
            'use_elevation',
            default_value='true',
            description='Use mapped node elevations (false: flat z = 0, which hides the vehicles below it)',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
            description='Start RViz2 together with the Lanelet2 marker publisher',
        ),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=os.path.join(bringup, 'config', 'campus_gyor.rviz'),
            description='RViz2 configuration file',
        ),
        OpaqueFunction(function=_launch_lanelet_node),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'rviz.launch.py')),
            condition=IfCondition(LaunchConfiguration('rviz')),
            launch_arguments={
                'rviz_config': LaunchConfiguration('rviz_config'),
            }.items(),
        ),
    ])
