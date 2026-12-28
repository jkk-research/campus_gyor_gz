"""Start Ignition Gazebo Fortress with the Gyor campus world and the ROS 2 bridge."""
import math
import os
import re
import tempfile

import yaml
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
# launch argument for the sensors of a car (config/sensors.yaml) -> car, its model in the world
CARS = {'lexus_sensors': ('lexus3', 'lexus'), 'nissan_sensors': ('nissan9', 'leaf')}

LIDAR = """
      <sensor element_id="base_link" action="add" name="{name}" type="gpu_lidar">
        <pose>{x} {y} {z} 0 {pitch} {yaw}</pose>
        <topic>{gz_topic}</topic>
        <ignition_frame_id>{frame}</ignition_frame_id>
        <update_rate>{rate}</update_rate>
        <lidar>
          <scan>
            <horizontal><samples>{columns}</samples><min_angle>-{side}</min_angle><max_angle>{side}</max_angle></horizontal>
            <vertical><samples>{lines}</samples><min_angle>{down}</min_angle><max_angle>{up}</max_angle></vertical>
          </scan>
          <range><min>{range[0]}</min><max>{range[1]}</max></range>
        </lidar>
      </sensor>"""
CAMERA = """
      <sensor element_id="base_link" action="add" name="{name}" type="camera">
        <pose>{x} {y} {z} 0 {pitch} {yaw}</pose>
        <topic>{gz_topic}</topic>
        <ignition_frame_id>{frame}</ignition_frame_id>
        <update_rate>{rate}</update_rate>
        <camera>
          <horizontal_fov>{width}</horizontal_fov>
          <image><width>{image[0]}</width><height>{image[1]}</height></image>
          <clip><near>0.1</near><far>500</far></clip>
        </camera>
      </sensor>"""


def switched(context, argument):
    return LaunchConfiguration(argument).perform(context).lower() not in ('false', '0', 'no', 'off')


def sensors_on(context):
    """[(model of the car, car, name, sensor)] of config/sensors.yaml that lexus_sensors and nissan_sensors ask for."""
    with open(LaunchConfiguration('sensors_config').perform(context)) as f:
        known = yaml.safe_load(f)
    chosen = []
    for argument, (car, model) in CARS.items():
        wishes = {w.strip() for w in LaunchConfiguration(argument).perform(context).split(',')}
        wrong = wishes - {'', 'none', 'false', 'all', 'true', 'lidar', 'camera', *known[car]}
        if wrong:
            raise RuntimeError(f"{argument}: unknown {', '.join(sorted(wrong))}; known: none, all, lidar, camera, "
                               + ', '.join(known[car]))
        chosen += [(model, car, name, s) for name, s in known[car].items() if wishes & {'all', 'true', s['type'], name}]
    return chosen


def sensor_sdf(name, s):
    """A sensor of config/sensors.yaml as SDF, to be added to the base_link of an <include>d car."""
    (x, y, z, yaw, pitch), width = [*s['pose'], 0][:5], math.radians(s['width'])
    s = dict(s, name=name, x=x, y=y, z=z, yaw=math.radians(yaw), pitch=math.radians(pitch), width=width,
             gz_topic=s['topic'].removesuffix('/points'), rate=s.get('rate', 10))
    if s['type'] == 'camera':
        return CAMERA.format(**s)
    s.update(side=width / 2 * (1 - 1 / s['columns']), down=math.radians(s['down']), up=math.radians(s['up']))
    return LIDAR.format(**s)


def world_with_layers(context):
    """Copy of the world without the <include> blocks of the layers switched off, with the sensors switched on."""
    world = LaunchConfiguration('world').perform(context)
    text = open(world).read()
    off = [name for arg, names in LAYERS.items() for name in names if not switched(context, arg)]
    changed = bool(off)
    if not switched(context, 'ground_texture_simple'):
        # the simulator's full ground colouring instead of the plain one (same ground mesh)
        text = text.replace('<uri>model://campus_gyor_ground</uri>', '<uri>model://campus_gyor_ground_reference</uri>')
        changed = True
    for name in off:
        text = re.sub(r'\s*<include>(?:(?!</include>).)*<name>' + re.escape(name) + r'</name>.*?</include>', '',
                      text, flags=re.S)
    sensors = sensors_on(context)
    for model in {model for model, *_ in sensors}:
        added = ''.join(sensor_sdf(name, s) for of, _, name, s in sensors if of == model)
        text, found = re.subn(r'(<uri>model://' + model + r'</uri>.*?)</include>',
                              rf'\1  <experimental:params>{added}\n      </experimental:params>\n    </include>', text, count=1, flags=re.S)
        if not found:
            raise RuntimeError(f'no model://{model} in the world that could get sensors')
        changed = True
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
    """ros_gz_bridge and the nodes of the vehicles; only an error message when it is not installed, the simulation starts anyway."""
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
    with open(config) as f:
        there = any(t.get('ros_topic_name') == '/clock' for t in yaml.safe_load(f) or ())
    clock = 0.0 if there else float(LaunchConfiguration('clock_rate').perform(context))
    return [Node(package='ros_gz_bridge', executable='parameter_bridge', name='campus_gyor_gz_bridge',
                 parameters=[{'config_file': config}], output='screen'),
            Node(package='campus_gyor_gz_gazebo', executable='vehicle_interface.py', name='vehicle_interface', output='screen',
                 parameters=[{'noise': LaunchConfiguration('gnss_imu_noise')}]),
            Node(package='campus_gyor_gz_gazebo', executable='indicators.py', name='indicators', output='screen'),
            sensor_node(context, clock)]


def sensor_node(context, clock):
    """The clock, the topics of the sensors and their places on the car as on the real cars (sensor_bridge.cpp)."""
    parameters = {'clock': clock, 'ideal': switched(context, 'ideal_sensors')}
    for _, car, name, s in sensors_on(context):
        whole = 'lines', 'columns', 'image'
        known = {k: v if k in whole or isinstance(v, str) else [float(x) for x in v] if isinstance(v, list) else float(v) for k, v in s.items()}
        parameters.setdefault('sensors', []).append(f'{car}.{name}')
        parameters.setdefault(car, {})[name] = dict(known, gz=s['topic'].removesuffix('/points'), odom=f'/{car}/odom')
    fd, config = tempfile.mkstemp(prefix='campus_gyor_sensors_', suffix='.yaml')
    with os.fdopen(fd, 'w') as f:
        yaml.safe_dump({'/**': {'ros__parameters': parameters}}, f)
    return Node(package='campus_gyor_gz_gazebo', executable='sensor_bridge', name='campus_gyor_sensor_bridge',
                parameters=[config], output='screen')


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
        *(DeclareLaunchArgument(argument, default_value='none', description=f'sensors of {car}: none, all, lidar, camera '
                                'or names of config/sensors.yaml, with commas') for argument, (car, _) in CARS.items()),
        DeclareLaunchArgument('sensors_config', default_value=os.path.join(gz_pkg, 'config', 'sensors.yaml'),
                              description='what the sensors are like'),
        DeclareLaunchArgument('ideal_sensors', default_value='false', description='lidars and cameras without noise, lidars that see '
                              'everything at once whatever its colour'),
        DeclareLaunchArgument('gnss_imu_noise', default_value='false', description='errors as of the GNSS and IMU of the real cars'),
        DeclareLaunchArgument('clock_rate', default_value='100', description='ticks of /clock per simulated second, up to 500'),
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
        # NVIDIA: sleep while the graphics card draws, not a loop that keeps a processor busy
        SetEnvironmentVariable('__GL_YIELD', 'USLEEP'),
        AppendEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),
        OpaqueFunction(function=world_with_layers),
        OpaqueFunction(function=gz_bridge, condition=IfCondition(LaunchConfiguration('bridge'))),
    ])
