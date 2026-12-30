"""Application layer of the Gyor campus simulation: the campus with traffic.

Puts copies of the low-poly cars (models traffic_sedan / traffic_wagon) on the lanelets of a
copy of the world, and as many pedestrians and cyclists as wanted out of sight below it; starts the
simulation (campus_gyor_gz_bringup), the ROS 2 bridges of the cars and of the people, and traffic_node.py,
which moves them all and publishes the ground truth around the egos.
nissan:=true also drives the Nissan along a route (nissan_wayp.launch.py, needs wayp_plan_tools).
"""
import os
import re
import sys
import tempfile

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = 'campus_gyor_gz_application'
# handed on to campus_gyor.launch.py: argument -> default
PASS_ON = {'headless': 'false', 'bridge': 'true', 'buildings': 'true', 'trees': 'true', 'lamps': 'true',
           'ground_texture_simple': 'true', 'lexus_sensors': 'none', 'nissan_sensors': 'none', 'ideal_sensors': 'false',
           'gnss_imu_noise': 'false', 'clock_rate': '100', 'render_engine': 'ogre2', 'rviz': 'false', 'lanelet': 'false'}
KINDS = ('sedan', 'wagon')
COLOURS = ((0.85, 0.85, 0.86), (0.10, 0.10, 0.12), (0.50, 0.52, 0.55), (0.65, 0.08, 0.08), (0.10, 0.25, 0.55),
           (0.12, 0.35, 0.20), (0.80, 0.55, 0.10), (0.35, 0.60, 0.75))
CLOTHES = ((0.62, 0.14, 0.14), (0.16, 0.30, 0.55), (0.80, 0.78, 0.72), (0.18, 0.42, 0.28), (0.78, 0.55, 0.16),
           (0.22, 0.22, 0.26), (0.45, 0.28, 0.50), (0.35, 0.55, 0.68))


def on(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ('true', '1', 'yes', 'on')


def bringup(context, world):
    share = get_package_share_directory('campus_gyor_gz_bringup')
    arguments = {name: LaunchConfiguration(name) for name in PASS_ON}
    arguments['world'] = world
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'campus_gyor.launch.py')),
        launch_arguments=arguments.items())


def copy_of(models, kind, name, pose, colour):
    """SDF of a traffic model with its own name, place and colour."""
    with open(os.path.join(models, f'traffic_{kind}', 'model.sdf')) as fh:
        sdf = re.search(r'<model .*</model>', fh.read(), re.S).group(0)
    sdf = sdf.replace(f'<model name="traffic_{kind}">', f'<model name="{name}">\n    <pose>{pose}</pose>')
    sdf = sdf.replace(f'traffic_{kind}/base_link', f'{name}/base_link')
    return re.sub(r'<(ambient|diffuse)>.*?</\1>', rf'<\1>{" ".join(map(str, colour))} 1</\1>', sdf)


def simulation(context):
    world = LaunchConfiguration('world').perform(context)
    count, walking, riding = (int(LaunchConfiguration(n).perform(context)) for n in ('traffic_vehicles', 'pedestrians', 'cyclists'))
    if not on(context, 'traffic') or not on(context, 'bridge') or count + walking + riding < 1:
        return [bringup(context, world)]

    share = get_package_share_directory(PACKAGE)
    sys.path.insert(0, os.path.join(get_package_prefix(PACKAGE), 'lib', PACKAGE))
    from traffic_graph import Graph
    models = os.path.join(get_package_share_directory('campus_gyor_gz_description'), 'models')
    lanes = os.path.join(share, 'config', 'traffic_lanes.json')
    area = LaunchConfiguration('traffic_area').perform(context)
    seed = int(LaunchConfiguration('traffic_seed').perform(context))

    text = open(world).read()
    egos = [tuple(float(v) for v in m.split()[:2])
            for m in re.findall(r'<uri>model://(?:leaf|lexus)</uri>.*?<pose>(.*?)</pose>', text, flags=re.S)]
    names, kinds, added, bridge = [], [], [], []
    for i, (x, y, z, yaw) in enumerate(Graph(lanes, area).spawn(count, egos, seed) if count else ()):
        kind, name = KINDS[i % len(KINDS)], f'car_{i + 1:02d}'
        sdf = copy_of(models, kind, name, f'{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}', COLOURS[i % len(COLOURS)])
        # dark paint sends back little of the infrared light of a lidar, red paint much (cars on the campus: 6 to 37 %)
        sdf = re.sub(r'(<visual name="body"><laser_retro>)[^<]*', rf'\g<1>{4 + 40 * COLOURS[i % len(COLOURS)][0]:.0f}', sdf)
        names.append(name)
        kinds.append(kind)
        added.append(sdf)
        bridge += [{'ros_topic_name': f'/traffic/{name}/cmd_vel', 'gz_topic_name': f'/model/{name}/cmd_vel',
                    'ros_type_name': 'geometry_msgs/msg/Twist', 'gz_type_name': 'ignition.msgs.Twist',
                    'direction': 'ROS_TO_GZ'},
                   {'ros_topic_name': f'/traffic/{name}/odom', 'gz_topic_name': f'/model/{name}/odometry',
                    'ros_type_name': 'nav_msgs/msg/Odometry', 'gz_type_name': 'ignition.msgs.Odometry',
                    'direction': 'GZ_TO_ROS'}]

    people = {'pedestrian': [f'pedestrian_{i + 1:02d}' for i in range(walking)], 'cyclist': [f'cyclist_{i + 1:02d}' for i in range(riding)]}
    for kind, group in people.items():
        added += [copy_of(models, kind, name, '0 0 -50 0 0 0', CLOTHES[(i * 5 + len(kind)) % len(CLOTHES)]) for i, name in enumerate(group)]

    folder = tempfile.mkdtemp(prefix='campus_gyor_traffic_')
    world = os.path.join(folder, 'campus_gyor.sdf')
    with open(world, 'w') as fh:
        fh.write(text.replace('</world>', '\n'.join(added) + '\n  </world>'))
    config = os.path.join(folder, 'bridge.yaml')
    with open(config, 'w') as fh:
        yaml.safe_dump(bridge, fh)

    nodes = [bringup(context, world),
             Node(package=PACKAGE, executable='traffic_node.py', name='traffic_node', output='screen',
                  parameters=[LaunchConfiguration('traffic_config').perform(context),
                              {'vehicles': names or [''], 'kinds': kinds or [''], 'lanes_file': lanes, 'area': area, 'seed': seed,
                               'pedestrians': people['pedestrian'] or [''], 'cyclists': people['cyclist'] or [''],
                               'paths_file': os.path.join(share, 'config', 'paths.json')}])]
    if names:
        nodes.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='campus_gyor_traffic_bridge',
                          parameters=[{'config_file': config}], output='screen'))
    if walking + riding:
        nodes.append(Node(package='campus_gyor_gz_gazebo', executable='pose_bridge', output='screen'))
    return nodes


def generate_launch_description():
    gazebo = get_package_share_directory('campus_gyor_gz_gazebo')
    share = get_package_share_directory(PACKAGE)
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value, description='see campus_gyor.launch.py')
         for name, value in PASS_ON.items()] + [
            DeclareLaunchArgument('world', default_value=os.path.join(gazebo, 'worlds', 'campus_gyor.sdf')),
            DeclareLaunchArgument('traffic', default_value='true', description='cars and people on/off (needs bridge:=true)'),
            DeclareLaunchArgument('traffic_vehicles', default_value='12', description='number of cars'),
            DeclareLaunchArgument('pedestrians', default_value='20', description='number of them around the two cars'),
            DeclareLaunchArgument('cyclists', default_value='6', description='the same'),
            DeclareLaunchArgument('traffic_area', default_value='campus', choices=['campus', 'all'],
                                  description='campus | all (also over the Jedlik bridge)'),
            DeclareLaunchArgument('traffic_seed', default_value='1', description='start places and routes'),
            DeclareLaunchArgument('traffic_config', default_value=os.path.join(share, 'config', 'traffic.yaml')),
            DeclareLaunchArgument('nissan', default_value='false',
                                  description='drive the Nissan with wayp_plan_tools (nissan_wayp.launch.py)'),
            OpaqueFunction(function=simulation),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'nissan_wayp.launch.py')),
                condition=IfCondition(LaunchConfiguration('nissan'))),
        ])
