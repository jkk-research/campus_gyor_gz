"""Start Ignition Gazebo Fortress with the Gyor campus world and the ROS 2 bridge."""
import os
import re
import tempfile

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch import logging as launch_logging
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node

# optional layers of the world: launch argument -> names of the <include>s in the world file
LAYERS = {'buildings': ('campus_gyor_buildings', 'campus_gyor_detailed_buildings', 'campus_gyor_slide_park',
                        'campus_gyor_gates_signs'),
          'trees': ('campus_gyor_trees',),
          'lamps': ('campus_gyor_bridge_lamps',)}


def world_with_layers(context):
    """Copy of the world without the <include> blocks of the layers switched off."""
    world = LaunchConfiguration('world').perform(context)
    text = open(world).read()
    off = [name for arg, names in LAYERS.items() for name in names if LaunchConfiguration(arg).perform(context).lower() in ('false', '0', 'no', 'off')]
    changed = bool(off)
    if LaunchConfiguration('ground_texture_simple').perform(context).lower() in ('false', '0', 'no', 'off'):
        # the simulator's full ground colouring instead of the plain one (same ground mesh)
        text = text.replace('<uri>model://campus_gyor_ground</uri>', '<uri>model://campus_gyor_ground_reference</uri>')
        changed = True
    for name in off:
        text = re.sub(r'\s*<include>(?:(?!</include>).)*<name>' + re.escape(name) + r'</name>.*?</include>', '',
                      text, flags=re.S)
    if changed:
        fd, world = tempfile.mkstemp(prefix='campus_gyor_', suffix='.sdf')
        with os.fdopen(fd, 'w') as f:
            f.write(text)
    gz_args = (('-s ' if LaunchConfiguration('headless').perform(context) == 'true' else '')
               + f"-r --render-engine {LaunchConfiguration('render_engine').perform(context)}"
               + f" --gui-config {LaunchConfiguration('gui_config').perform(context)} {world}")
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items(),
    )]


def gz_bridge(context):
    """ros_gz_bridge and the turn signals; only an error message when it is not installed, the simulation starts anyway."""
    log = launch_logging.get_logger('campus_gyor_gz_bridge')
    try:
        exe = os.path.join(get_package_prefix('ros_gz_bridge'), 'lib', 'ros_gz_bridge', 'parameter_bridge')
    except PackageNotFoundError:
        exe = None
    if exe is None or not os.access(exe, os.X_OK):
        log.error('ros_gz_bridge is not installed: Gazebo runs WITHOUT ROS 2 topics '
                  f"(sudo apt install ros-{os.environ.get('ROS_DISTRO', 'humble')}-ros-gz-bridge)")
        return []
    config = LaunchConfiguration('bridge_config').perform(context)
    if not os.path.isfile(config):
        log.error(f'bridge_config not found: {config} - Gazebo runs WITHOUT ROS 2 topics')
        return []
    return [Node(package='ros_gz_bridge', executable='parameter_bridge', name='campus_gyor_gz_bridge',
                 parameters=[{'config_file': config, 'use_sim_time': True}], output='screen'),
            Node(package='campus_gyor_gz_gazebo', executable='indicators.py', name='indicators', output='screen')]


def generate_launch_description():
    gz_pkg = get_package_share_directory('campus_gyor_gz_gazebo')
    models = os.path.join(get_package_share_directory('campus_gyor_gz_description'), 'models')

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(gz_pkg, 'worlds', 'campus_gyor.sdf'),
                              description='SDF world file'),
        DeclareLaunchArgument('headless', default_value='false', description='server only, no GUI'),
        DeclareLaunchArgument('buildings', default_value='true',
                              description='buildings layer (Science Park II footprints fitted to the PCD, Raba Quelle slide park)'),
        DeclareLaunchArgument('trees', default_value='true',
                              description='trees layer (simulator style, places and sizes from the PCD)'),
        DeclareLaunchArgument('lamps', default_value='true',
                              description='lamp posts of the Jedlik bridge'),
        DeclareLaunchArgument('ground_texture_simple', default_value='true',
                              description='plain green ground (true) or the simulator ground colours '
                                          'with its roads as reference (false)'),
        DeclareLaunchArgument('bridge', default_value='true', description='start ros_gz_bridge'),
        DeclareLaunchArgument('bridge_config', default_value=os.path.join(gz_pkg, 'config', 'bridge.yaml'),
                              description='ros_gz_bridge topics'),
        DeclareLaunchArgument('gui_config', default_value=os.path.join(gz_pkg, 'config', 'gui.config'),
                              description='Gazebo GUI layout (default look of ign gazebo + campus camera)'),
        DeclareLaunchArgument('render_engine', default_value='ogre2', description='ogre2 | ogre'),
        # WSL2 (Mesa d3d12) reports OpenGL 4.2: ogre2 then aborts in GL3PlusTextureGpu::copyTo,
        # the legacy ogre engine flickers. Reporting 4.5 makes ogre2 work; ignored by non-Mesa drivers.
        DeclareLaunchArgument('mesa_gl_override', default_value='4.5',
                              description="MESA_GL_VERSION_OVERRIDE ('' to leave untouched)"),
        SetEnvironmentVariable('MESA_GL_VERSION_OVERRIDE', LaunchConfiguration('mesa_gl_override'),
                               condition=IfCondition(PythonExpression(["'", LaunchConfiguration('mesa_gl_override'), "' != ''"]))),
        AppendEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),
        OpaqueFunction(function=world_with_layers),
        OpaqueFunction(function=gz_bridge, condition=IfCondition(LaunchConfiguration('bridge'))),
    ])
