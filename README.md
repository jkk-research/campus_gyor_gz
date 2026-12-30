# `campus_gyor_gz` ROS 2 Gazebo packages

<p>
  <a href="LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-c94c32?style=flat-square"></a>
  <a href="https://docs.ros.org/en/humble/"><img alt="ROS 2: Humble" src="https://img.shields.io/badge/ros2-humble-34aec5?style=flat-square"></a>
  <a href="https://ignitionrobotics.org/docs/fortress"><img alt="Ignition Gazebo: Fortress" src="https://img.shields.io/badge/ignition-gazebo%20fortress-ff6600?style=flat-square"></a>
</p>


Ignition Gazebo **Fortress** + ROS 2 **Humble** simulation of the Győr campus,
built from [`pointcloud_map_2026_07_20.pcd`](https://github.com/jkk-research/lanelet2_maps) a and the lanelet2 maps.

The Gazebo world frame **is** the `map` frame of the PCD / lanelet2 maps
(x, y, z in metres), so lanelet coordinates can be used directly in Gazebo.

![views](docs/campus_gyor_gz01.png)

## Packages

| package | content |
|---|---|
| `campus_gyor_gz_description` | Gazebo models: `campus_gyor_ground` (plain colours), `campus_gyor_ground_reference` (Science Park II colours), `campus_gyor_river`, `campus_gyor_road` (lanelet2 paint), `campus_gyor_sidewalks`, `campus_gyor_borozo`, `campus_gyor_buildings`, `campus_gyor_trees`, `leaf`, `lexus`, `traffic_sedan`, `traffic_wagon`, `traffic_pedestrian`, `traffic_cyclist`; generator scripts |
| `campus_gyor_gz_gazebo` | world `campus_gyor.sdf`, GUI `config/gui.config`, `config/bridge.yaml`, `gazebo.launch.py` (Gazebo + `ros_gz_bridge`: car `cmd_vel` / `odom` / `tf`; `sensor_bridge`: `/clock`, lidars, cameras; `pose_bridge`: pedestrians, cyclists) |
| `campus_gyor_gz_bringup` | top-level launch (`campus_gyor.launch.py`), RViz2 config & launch (`config/campus_gyor.rviz`, `rviz.launch.py`), Lanelet2 marker launch (`lanelet.launch.py`) |
| `campus_gyor_gz_application` | traffic with ground truth (`application.launch.py`), the Nissan on a waypoint route (`nissan_wayp.launch.py`) |

## Build & run

```bash
cd ~/ros2_ws
colcon build --packages-up-to campus_gyor_gz_application
source install/setup.bash
ros2 launch campus_gyor_gz_bringup campus_gyor.launch.py
```

Launch arguments: `headless:=true` (server only), `buildings:=false` /
`trees:=false`, `lamps:=false` (world without that layer),
`ground_texture_simple:=false` (the simulator's full ground colours with its own
roads as a reference, instead of the plain green ground), `render_engine:=ogre2|ogre`
(default `ogre2`), `mesa_gl_override:=4.5` (gazebo.launch.py),
`bridge:=false` (no `ros_gz_bridge`), `lexus_sensors:=lidar`, `nissan_sensors:=all` (their
[lidars and cameras](#lidars-and-cameras), off by default), `rviz:=true` (start RViz2 with
`campus_gyor_gz_bringup/config/campus_gyor.rviz`), `lanelet:=true` (publish
`/lanelet_markers` via `lanelet2_rviz2`, optionally with
`lanelet_download:=true`). If `ros_gz_bridge` is not installed, the
launch prints an error and Gazebo starts without ROS 2 topics.

### RViz2 and Lanelet2 markers

RViz2 alone (e.g. when the simulation is already running):

```bash
ros2 launch campus_gyor_gz_bringup rviz.launch.py
```

Publish the Lanelet2 map on `/lanelet_markers` (`MarkerArray`, via
`lanelet2_rviz2`; the `.osm` file is not stored in the repository and defaults to
`~/.cache/campus_gyor_gz/lanelet2_map_2026_12_28.osm`):

```bash
# Download with wget on first run (or download manually into ~/.cache/campus_gyor_gz/)
ros2 launch campus_gyor_gz_bringup lanelet.launch.py download:=true
# Manual wget equivalent:
# wget -P ~/.cache/campus_gyor_gz https://raw.githubusercontent.com/jkk-research/lanelet2_maps/refs/heads/main/GyorUni/lanelet2_map_2026_12_28.osm
```

Both together with Gazebo:

```bash
ros2 launch campus_gyor_gz_bringup campus_gyor.launch.py rviz:=true lanelet:=true
```

WSL2 note: Mesa's d3d12 driver reports OpenGL 4.2, so ogre2 aborts
(`GL3PlusTextureGpu::copyTo`) and the legacy `ogre` engine flickers in the
GUI. The launch therefore sets `MESA_GL_VERSION_OVERRIDE=4.5`, with which
ogre2 runs (ignored by non-Mesa drivers; `mesa_gl_override:=''` disables it).
The GUI (layout, toolbar style, camera, engine) is
`campus_gyor_gz_gazebo/config/gui.config` – the Fortress default
`gui.config` with the campus camera – passed as `--gui-config`
(launch argument `gui_config`). The world file has no `<gui>` block, so the
window looks like a plain `ign gazebo`.

## Ground colours and buildings (Science Park II simulator)

Source: the Science Park II traffic simulator package 
Link: [fecoaiall.github.io/spII](https://fecoaiall.github.io/spII/) [LICENSE](https://fecoaiall.github.io/spII/LICENSE.html)
(`ScienceParkII_szimulator_fejlesztoi_csomag_20261123`, `02_forras/src/data.js`,
OSM-based, internal material of SZE – check before publishing derived data).
Its coordinates are projected to the map frame exactly
(`scripts/sp2_common.py`: equirectangular sim frame → UTM 33N − `map_gyor_0`).

**Ground colours** – `generate_ground_colour.py` redraws the simulator's ground
(its 2D renderer `SP.drawStatic`, which also paints the 3D view): background,
green areas, water, plazas, parking areas, roads, footways, cycle paths, rail,
parking stalls – same colours and widths, no building footprints. Two changes against the simulator: the background is grass green
(`BG`) and every road is in the lanelet grey (`LANE` `#7f7f81`, edges `#6b6b6d`,
written without `--shade`). The layers
are made disjoint and cut into the triangles of the ground mesh, so the
visual (`campus_gyor_ground/meshes/ground_colour.obj` + `.mtl`, ~70 k
triangles, one material per colour) is the ground surface itself; the
collision stays on `ground.obj`. Not an image texture: under ogre2 / Mesa the
mipmaps of mesh textures come out empty, and a textured ground vanished (PBR
albedo) or turned black (OBJ `map_Kd`) a few tens of metres from the camera.
The lanelet2 road paint lies on top. Re-run it after `generate_ground.py`.

Two variants, chosen by the launch argument `ground_texture_simple`:

| | model | visual | |
|---|---|---|---|
| `true` (default) | `campus_gyor_ground` | `ground_colour_simple.obj` (`--simple`) | grass; plazas, parking areas, the simulator's roads and paths one shade darker green; water; river-bank sand – the roads are only the lanelet asphalt |
| `false` | `campus_gyor_ground_reference` | `ground_colour.obj` | all simulator layers, its roads in the lanelet grey – a reference where they lie against the lanelets |

Both use the same ground mesh and collision; the launch file swaps the
`<include>` of the world. Plain `ign gazebo campus_gyor.sdf` shows the simple one.

**Buildings** – `generate_buildings.py`, layer `campus_gyor_buildings`
(`buildings:=false` drops it). The simulator's footprints were drawn for the
look only; here each one is fitted to the full PCD:

* lidar evidence on a 0.25 m grid: walls (points 1.5–40 m above the ground)
  and open ground (ground returns – no building can stand there);
* per building a similarity transform (shift ≤ 6 m, ≤ 3 m under 80 m²,
  rotation ≤ 3°, scale 0.94–1.06) minimising the outline's distance to the
  walls plus the footprint share on open ground; grid search + Nelder-Mead;
* accepted fits (72 of 232; outline on the walls median 0.27 → 0.6) also
  define a smooth displacement field that moves the not / barely scanned
  buildings (and the ground colours) with their neighbours;
* height: roof top from the PCD where the roof is scanned (70 buildings),
  otherwise the simulator height (kept if the walls-only measurement is lower);
  pitched roofs keep the simulator's roof shape, colours are the simulator's
  facade palette and satellite roof colours;
* facades: the simulator's facade pattern per style (`sp2_facades.py`, from
  `mkTextures` in r2_3d.js: window bays and storey heights, glass and window
  bands at the same cell positions, in the wall colour) built as thin quads
  4 cm in front of the walls. Not as image textures: Fortress/ogre2 lights
  textured mesh materials without the ambient term, so every wall facing away
  from the sun rendered black;
* passages (`find_passages`): strips across a footprint where the lidar saw
  the ground, nothing 0.5–2.8 m above it and a flat underside higher up are
  raised to the measured underside (lower quartile) and closed below, so cars
  drive through; found: the footbridge over the campus road (index 2449, 14 m
  long, underside +5.6 m) and a link bridge north of the main building (3028,
  +7.8 m). Column `passage` of the report;
* `OVERRIDES` in `generate_buildings.py`: per-building corrections the fit
  cannot find – the footbridge is shifted 1.8 m onto its lidar position and
  coloured blue; the Szentháromság-templom keeps its simulator position (the
  fit pulled it 6 m off), gets yellow walls, a red roof, a 16 m roof and a west
  tower (`tower_mesh`: square shaft, cornice, onion dome, lantern, cross, 38 m)
  on the gable facing the river; the round outline 1518 and 2452 (a bus shelter) are skipped (the
  simulator replaces it by the slide park, below);
* one OBJ + MTL (~34 k triangles incl. windows) as visual, the same without
  the windows as collision.

`models/campus_gyor_buildings/fit_report.csv` lists every building (fit or
field, shift, rotation, scale, height source).

![building fit](docs/buildings_fit.png)

```bash
SP=/path/to/ScienceParkII_szimulator_fejlesztoi_csomag_20261123/02_forras/src/data.js
python3 campus_gyor_gz_description/scripts/generate_buildings.py $SP /path/to/pointcloud_map_2026_07_20.pcd \
  --cache /tmp/lidar_raster.npz
python3 campus_gyor_gz_description/scripts/generate_ground_colour.py $SP
python3 campus_gyor_gz_description/scripts/generate_ground_colour.py $SP --simple
```

Without `data.js` (e.g. after the ground grew, see `--lanelet` below), the
colour areas can be read back from the present colour meshes and cut into the
new ground mesh; ground outside them is grass:

```bash
M=campus_gyor_gz_description/models/campus_gyor_ground/meshes
cp $M/ground_colour.obj /tmp/ && cp $M/ground_colour_simple.obj /tmp/
python3 campus_gyor_gz_description/scripts/generate_ground_colour.py --from-obj /tmp/ground_colour.obj
python3 campus_gyor_gz_description/scripts/generate_ground_colour.py --from-obj /tmp/ground_colour_simple.obj --simple
```

Order: `generate_ground.py` → `generate_buildings.py --cache …` →
`generate_ground_colour.py` → `cut_ground.py` → `generate_road.py` →
`simplify_road.py` → `generate_street_details.py` → `generate_sidewalks.py` → `generate_slide_park.py` →
`generate_trees.py` (the trees keep off the road model and the slide park) →
`trees_off_paths.py` → `generate_hooks.py` → `correct_heights.py` → `surfaces.py` → `generate_paths.py`.

`correct_heights.py` takes wrong steps out of the roads: the PCD has two ground layers 0.4–0.7 m apart (a line
through the campus and the roundabout in front of the Spar), and where it shows nothing the heights are
interpolated. There the roads follow the elevations of the lanelet2 map, and what stands beside them moves along.
`surfaces.py` joins shades of the houses that hardly differ (433 → 251 materials in the world, each of them is drawn on
its own) and gives the surfaces their reflectivity for the lidars.

`refine_buildings.py` writes the final, lighter building meshes (22 k triangles, 1.6 MB) from
`data/buildings.json`: looks of the buildings along the roads set by eye from Street View and
photos, shapes corrected after the PCD. Run it with `--import` first after a new
`generate_buildings.py`. `cut_ground.py` needs fresh ground meshes.

**Detailed campus buildings** – model `campus_gyor_detailed_buildings`: low-poly
Igazgatási épület with its stair tower, Mobilis, Laborépület and
Tudásmenedzsment Központ, fitted to the PCD walls; material colours, no
textures; ~6 k triangles. Heights the lidar cannot see (above ~15 m) are not
measured. `data/detailed_buildings.json` lists the footprints they replace;
`buildings:=false` drops them too.

**Rába Quelle slide park** – `generate_slide_park.py`, model
`campus_gyor_slide_park` (part of the buildings layer, `buildings:=false` drops
it too). The simulator builds it with its own geometry code (`r3_fac.js`:
`slidePark()` – lattice "vase" tower, stair tower, open family slide, tube
slides, spheres, funnel, spiral slide, splash pools, retaining wall – and
`pools()` – pools, kids' water castle, cabins). The script runs that
JavaScript unchanged in QuickJS (`pip install quickjs`) with a triangle
collector in place of three.js, projects it to the map frame (displacement
field), stands it on the ground (ground-level parts follow the ground, the
rest on the median ground height) and keeps what lies on the ground mesh (most
pools are south of the scanned area; flat parts are cut at its edge). ~13 k
triangles (written double-sided), 20 colours, visual only.

```bash
python3 campus_gyor_gz_description/scripts/generate_slide_park.py $SP   # reads r3_fac.js next to data.js
```

**Parasols** – `generate_parasols.py`, model `campus_gyor_parasols`: five parasols
with table sets on the terrace in front of Üveges; the sets at their lidar
positions, the parasols (not in the scan) over them, looks from a photo. Collision:
poles and tables.

**Mounds, bus shelters, stair, wall, roundabout islands, bridge** – `generate_street_details.py`, model
`campus_gyor_street_details`: the four planted mounds of the library forecourt
(position, size and height from the PCD; their trees are `EXTRA_TREES` of
`generate_trees.py` at the lidar trunks) and the two bus shelters of the stop
Széchenyi István Egyetem (position and roof from the PCD, looks from a photo).
Also the concrete stair and the retaining wall east of Üveges (lines, width and
wall top from the PCD, railings from a photo; the stair is ~1.2 m longer than the
real one because the ground grid smooths the slope), and the roundabout island
west of the Szentháromság-templom: four ball trees (crowns from the PCD), the
yellow lighting mast (19 m, from a photo) with its sign column, and the three
chevron signs found at the kerb; and the roundabout in front of the Spar: the
island as a low dome (profile from the PCD, 0.85 m high) with a kerb, the same
mast and the eight chevron signs found at the kerb; and the Sziget roundabout:
raised island, grey mast, the white district sign and five bushes at the scanned
positions; and on the Jedlik bridge the sidewalks with kerbs and red cycle
lanes, the steel railings and a deck slab (railing lines, sidewalk widths
4.27 / 4.13 m, kerb 0.33 m and levels fitted to the PCD). Also the entrance of
Igazgatási épület, the square of the Management Campus, the yard at Üveges and the car park
of the coloured dormitory. Visual + collision.

**Barriers and signs** – `generate_gates_signs.py`, model `campus_gyor_gates_signs`: nine open barriers and the
signs that follow from the lanelet map, placed after the PCD (3 k triangles; off with `buildings:=false`).

**Hooks** – `generate_hooks.py`, model `campus_gyor_hooks`: named poses for
the entity tree (nested models with one empty link – no visual, no collision,
sensors do not see them; select one and use "Move to"):

| hook | place |
|---|---|
| `Mobilis` | bld 1520 Mobilis Interaktív kiállítási központ, centre of the placed building |
| `Kocka` | zone KOCKA, Kocka – Design Campus (the simulator's point) |
| `Igazgatasi_epulet` | on lanelet 603 in front of bld 4013 Igazgatási épület (centreline, yaw along the lane, westbound) |
| `Uveges` | bld 4025 Üveges, centre of the placed building |

```bash
python3 campus_gyor_gz_description/scripts/generate_hooks.py $SP /path/to/lanelet2_map_2026_12_28.osm
```

## Sidewalks

`generate_sidewalks.py`, model `campus_gyor_sidewalks`: 10 km of sidewalks and cycle paths
(8.5 k triangles, 0.5 MB, visual only). Lines from OpenStreetMap (`data/footways.json`,
© OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright)), position and
width from the ground PCD where it shows the paving, parallel to the lanelet edge beside a
road. Places the PCD does not show follow OSM and are unchecked; corrected lines are in
`dorm_parking.py`.

```bash
python3 campus_gyor_gz_description/scripts/generate_sidewalks.py --pcd /path/to/pointcloud_map_2026_07_20_only_ground.pcd
```

`generate_borozo.py` adds the Híd borozó at the end of Szarvas utca as scenery (estimated, not measured).

## Trees

`generate_trees.py`, layer `campus_gyor_trees` (`trees:=false` drops it).
Look as in the simulator's 3D view: 5-sided brown trunk, icosahedron crown
(80 faces, a bit taller than wide) in four greens of the simulator's range.
Places and sizes from the lidar map (the simulator's OSM trees are few: 95
in the area): canopy height model outside the fitted buildings, opening
against walls / poles, tree tops = local maxima ≥ 4.5 m, crown radius from
the watershed segment; segments without ground returns below are roofs of
unmodelled structures and dropped. Simulator trees fill places the lidar did
not see. No trunk on a road: trees within 0.8 m of the lanelet2 road / parking
surface (`campus_gyor_road`) or of the simulator's roads are dropped (a crown
over the road puts its top above the carriageway), nor under the slide park
(`--exclude`, the lidar takes its supports for trunks), nor in front of
Igazgatási épület (`NO_TREES`).
335 trees, ~30 k triangles; collision on the trunks only.
`trees_off_paths.py` moves the trees off the sidewalks.
`models/campus_gyor_trees/trees.csv` lists them.

```bash
python3 campus_gyor_gz_description/scripts/generate_trees.py $SP /tmp/lidar_raster.npz
```
(the raster cache is written by `generate_buildings.py --cache /tmp/lidar_raster.npz`).

## Driving the cars

Two Ackermann-steered cars stand on lanelets: `leaf` (Nissan Leaf, mesh from
`nissan_bringup`) and `lexus` (Lexus RX450h, coloured mesh from
[jkk-research/lexus3_vehicle_launch](https://github.com/jkk-research/lexus3_vehicle_launch), Apache-2.0).
Model origin = rear axle centre, frames `nissan9/base_link` and
`lexus3/base_link` as in the JKK TF tree; topics in the same namespaces (`/nissan9`, `/lexus3`),
the Gazebo models are still called `leaf` and `lexus`.

Both meshes are simplified by `scripts/convert_lexus3_mesh.py` and `convert_leaf_mesh.py` (sources and usage
in the scripts); the turn signal lenses come from `make_indicators.py`.

| topic (ROS 2 and Gazebo) | type | |
|---|---|---|
| `/nissan9/cmd_vel`, `/lexus3/cmd_vel` | `geometry_msgs/msg/Twist` | `linear.x` [m/s], `angular.z` [rad/s] |
| `/nissan9/odom`, `/lexus3/odom` | `nav_msgs/msg/Odometry` | ground truth in `map` |
| `/<car>/wheel_odom` | `nav_msgs/msg/Odometry` | from the wheels and the steering angle only |
| `/<car>/vehicle_status` | `geometry_msgs/msg/TwistStamped` | as on the real car: wheel speed [m/s], `angular.z` = yaw rate [rad/s] (ROS 2 only) |
| `/<car>/vehicle_steering_tire_angle`, `/<car>/vehicle_speed_kmph` | `std_msgs/msg/Float64` (speed of the Lexus: `Float32`) | angle of the front wheels [rad], speed (ROS 2 only) |
| `/<car>/gps/nova/fix`, `current_pose`, `imu/data`, `imu/data_raw` | `NavSatFix`, `PoseStamped`, `Imu` | as the NovAtel receiver of the real cars, without noise (ROS 2 only) |
| `/tf` | `tf2_msgs/msg/TFMessage` | `map` → `nissan9/base_link`, `lexus3/base_link` |
| `/nissan9/indicators`, `/lexus3/indicators` | `std_msgs/msg/String` | turn signals: `off`, `left`, `right`, `hazard` (ROS 2 only) |

From the keyboard via ROS 2:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/nissan9/cmd_vel
```

or in the Gazebo GUI: the **Teleop** panel (right dock) publishes to
`/nissan9/cmd_vel`; change the topic to `/lexus3/cmd_vel` to drive the other car
(keyboard: enable it in the panel, then W A S D / X).

Limits: −5 … 15 m/s, steering ±0.6 rad. Physics uses sphere wheels and a body box.
`vehicle_interface.py` publishes the topics of the real cars and makes up for the slow steering of the
Gazebo plugin (commands over ROS 2 only).

[campus_gyor_gz_autoware](https://github.com/jkk-research/campus_gyor_gz_autoware), a repository of its own, lets
Autoware drive them (with a tutorial from the installation to the first drive).

### Lidars and cameras

```bash
ros2 launch campus_gyor_gz_bringup campus_gyor.launch.py lexus_sensors:=lidar nissan_sensors:=ouster,camera0 rviz:=true
```

Off by default. `lexus_sensors` and `nissan_sensors` take `all`, `lidar`, `camera` or names, with commas:

| | name | topic | |
|---|---|---|---|
| Lexus | `os_center` | `/lexus3/os_center/points` | Ouster OS2 on top, 64 lines, ±10.8° |
| | `os_left` | `/lexus3/os_left/points` | Ouster OS0, −34 … 17° of its ±45° are free (19 lines) |
| | `os_right` | `/lexus3/os_right/points` | Ouster OS0, 32 lines, −1 … −45° |
| | `luminar` | `/luminar_pcl` | Luminar Iris, 120° ahead |
| | `zed` | `/lexus3/zed2i/zed_node/left/image_rect_color` | ZED 2i, left picture, 101° |
| | `camera0`, `camera1` | `/lexus3/camera/camera0/image_rect_color`, … `camera1` … | Tier IV C2, left and right, 57° each |
| Nissan | `ouster` | `/nissan9/os_driver/points` | Ouster OS1, 64 lines, ±22.5° |
| | `camera0` | `/nissan9/camera/camera0/image_rect_color` | Tier IV C2 |

`config/sensors.yaml` of `campus_gyor_gz_gazebo` describes them: places after the drawings of the cars (those in
`lexus_bringup` differ), topics and frames as on the cars, 10 Hz. Their places are on `/tf_static`. What they see is measured
on recordings of the real Lexus on the campus (2024–2026); there is none with the lidar of the Nissan and with the Luminar.

`sensor_bridge` counts photons as the real lidars do: dark, slanted and distant surfaces are lost, and the windows of cars.
Half of the rays come back from the road at 42 m (`os_center`; the real one: 36–39 m), 30 m (`os_left`; 29 m) and 16 m
(`os_right`; 15 m). Road paint and signs are bright (`intensity`, `reflectivity`), trees are clouds of points, the distances
scatter by 1 to 10 cm, and the car moves on while they turn (`t`: time of each point after the stamp). Points without a
return are 0 0 0. `ideal_sensors:=true` leaves this out. `gnss_imu_noise:=true` lets GNSS and IMU err as those of the real
cars do.

They need a graphics card. With an RTX A4000 the simulation keeps real time with all nine; a sensor nobody listens to rests
at 1 Hz. `/clock` ticks at 100 Hz (`clock_rate`), because every node with `use_sim_time` pays for each tick.

## Traffic and ground truth

```bash
ros2 launch campus_gyor_gz_application application.launch.py
```

starts the campus with 12 low-poly cars, and 20 pedestrians and 6 cyclists around the Nissan and the Lexus
(`traffic_vehicles:=20`, `pedestrians:=0`, `cyclists:=0`, `traffic:=false` for none of them, `traffic_seed:=2`,
`traffic_area:=all` also over the Jedlik bridge; the arguments of `campus_gyor.launch.py` work too). Only standard
messages, nothing to install.

![traffic](docs/traffic.jpg)

| topic | type | |
|---|---|---|
| `/<ego>/ground_truth/objects` | `vision_msgs/Detection3DArray` | cars, pedestrians and cyclists (`class_id` `car`, `pedestrian`, `bicycle`) within 80 m of `nissan9` / `lexus3` (the other ego too), nearest first, `map` frame, true Gazebo poses, 10 Hz, stamped like the ego's odometry message |
| `/<ego>/ground_truth/markers` | `visualization_msgs/MarkerArray` | the same for RViz2; namespaces `ego` (the vehicle itself), `box`, `label` (name and speed, size: `label_size` in `traffic.yaml`), `predicted_path` can be switched separately |
| `/traffic/<name>/odom` | `nav_msgs/Odometry` | true pose and speed of each car (`car_01` …), 20 Hz |
| `/traffic/poses` | `tf2_msgs/TFMessage` | where all pedestrians (`pedestrian_01` …) and cyclists (`cyclist_01` …) are, 20 Hz |
| `/traffic/<name>/predicted_path` | `nav_msgs/Path` | planned way of a car, pedestrian or cyclist for the next 5 s; the stamps of the poses lie in the future |

The cars keep to the lanelets, reserve the junctions and give way to the egos
(`scripts/traffic_sim.py`, `config/traffic.yaml`); they are moved by velocity commands, without
wheel physics. `generate_traffic_lanes.py` makes the lane graph from the lanelet2 map.

The pedestrians and cyclists (`scripts/people_sim.py`) live on the sidewalks and cycle paths within 100 m of the two cars
(`people_range`). At a crosswalk they go as soon as everybody who comes can still stop, and the cars of the traffic do
stop; elsewhere they wait for a gap. They are static models without collision, `pose_bridge` puts all of them in place
with one message: 50 of them take a tenth of what 50 bodies with physics do. If an ego touches somebody, the terminal says so.

**Paths** – `generate_paths.py` joins the lines of the sidewalks (`data/sidewalk_lines.json`) and the crosswalks of the
lanelet2 map to a network of 9.7 km, `config/paths.json` (© OpenStreetMap contributors, ODbL). It can also write the
paths into a lanelet2 map, without changing anything else in it, as in `lanelet2_map_2026_12_28_pedestrian.osm` of
[lanelet2_maps](https://github.com/jkk-research/lanelet2_maps/tree/main/GyorUni):

```bash
python3 campus_gyor_gz_description/scripts/generate_paths.py --lanelet lanelet2_map_2026_12_28.osm \
  --lanelet-out lanelet2_map_2026_12_28_pedestrian.osm
```

There all of them are `walkway` lanelets, with `participant:pedestrian` and `participant:bicycle` for who may use them, and
none touches a lane. The 37 crossings without a crosswalk in the map are left out, because Autoware would give way at each
of them. If the map holds paths from an earlier run, the new ones take their place.

## The Nissan on a route

Optional, needs [`wayp_plan_tools`](https://github.com/jkk-research/wayp_plan_tools) in the workspace:

```bash
ros2 launch campus_gyor_gz_application application.launch.py nissan:=true
```

It drives `config/nissan_route.csv`, a closed route of 2.8 km (`route:=/path/to/route.csv` for another,
`controller:=stanley_control | single_goal_pursuit | multiple_goal_pursuit`).
`steering_to_cmd_vel.py` converts the steering angle to the yaw rate of `cmd_vel` and slows down
behind other cars. `scripts/generate_route.py` makes routes from lanelet ids.

## Road paint (lanelet2)

`campus_gyor_road` is the lanelet2 map drawn by **lanelet2_rviz2** (the RViz
renderer): asphalt, solid and dashed lane lines, zebra crossings, turn arrows,
stop lines, parking. The flat triangles are subdivided (≤ 2.5 m edges) and
draped on the ground mesh 3–8 cm above it (visual only, the ground carries
the collision). The asphalt is widened by 1.5 m on both sides (`--widen`), so
it covers the simulator's roads on the reference ground, which lie a little
off the lanelets (side roads that are not in the lanelet map stay visible
there). Every layer is cut 3 m inside the ground outline (`--edge-margin`), so
lanelets that run on beyond the modelled area end inside it.
`simplify_road.py` then merges the triangles where the ground is flat (119 k → 25 k).

It needs the branch `lanelet2_pretty_display` of lanelet2_rviz2 (commit 7587fb3 or newer), which draws the
outline of all lanelets together, without loose ends at the roundabouts.

`generate_road.py` takes the rendered triangles either from the running node
(`--osm map.osm`, over ROS 2) or from an offline dump of the same renderer
(`--markers`, `tools/lanelet_dump`, no DDS needed):

```bash
source /opt/ros/humble/setup.bash
cmake -S campus_gyor_gz_description/tools/lanelet_dump -B /tmp/lanelet_dump \
  -DLANELET2_RVIZ2_SRC=$HOME/ros2_ws/src/lanelet2_rviz2 && cmake --build /tmp/lanelet_dump
/tmp/lanelet_dump/lanelet_dump /path/to/lanelet2_map_2026_12_28.osm /tmp/markers.txt
python3 campus_gyor_gz_description/scripts/generate_road.py --markers /tmp/markers.txt
```

Run it after `generate_ground.py` (the paint follows the ground mesh).

After a new lanelet2 map ground, trees and sidewalks can stay, unless a new lane runs over them. Run again, all of them with
the new map: `generate_road.py`, `simplify_road.py`, `generate_traffic_lanes.py`, `generate_gates_signs.py`, `surfaces.py`,
once more `generate_traffic_lanes.py` (the signs are obstacles), `generate_route.py` and `generate_paths.py`.

## Ground and river (first step)

Inputs:
* `pointcloud_map_2026_07_20_only_ground.pcd` – CSF ground filter of the full map
  (buildings, trees removed),
* `campus_gyor_gz_description/data/area_map.png` – the marked area
  (non-black = modelled, blue = river), georeferenced by
  `data/area_map_georef.yaml` (similarity transform fitted on three roundabout
  centres, 1.197 m/px, 2.2°, residual < 0.4 m).

`campus_gyor_gz_description/scripts/generate_ground.py`:

1. masks on a 1 m grid: river (wide blue regions, boats filled, isolated ponds
   dropped), the Jedlik bridge deck (marked cells spanning the river), land;
   the river banks are smoothed into continuous curves (closing + opening
   with round joins, Chaikin corner cutting, `--bank-smooth 4` m) – a few
   metres off the map in places, the pixel steps and boat notches are gone;
2. heights: median z per cell; cells deviating > 0.3 m from the local median
   (cars, bushes) rejected; building footprints and unscanned parts of the
   marked area filled by **averaging** (Laplace / harmonic interpolation);
   unmeasured banks slope down to 0.6 m above the water;
3. ground mesh: constrained Delaunay triangulation of the simplified outline,
   refined only where the error > 12 cm → **~16 k triangles for 42 ha**,
   smooth vertex normals, vertical skirts on the open edges (to below the
   water at the banks, a 1.5 m slab along the bridge deck);
4. `--lanelet map.osm`: the land grows to cover every lanelet + 15 m
   (`--lanelet-margin`) that runs on beyond the area map (1.4 ha with
   `lanelet2_map_2026_12_03.osm`, not on the water). The area map's land keeps
   exactly the heights it has without `--lanelet` (buildings, trees stand on
   it); the grown land is filled from its rim, the cloud and the lanelet node
   elevations (− 0.14 m, `--lanelet-dz`);
5. river: one flat mesh at z = −4.0 m (water level estimated from lidar
   returns on the river), **running below the bridge deck** (deck ≈ +5.9 m);
   visual only (no collision).

The Jedlik bridge deck is a smooth band (`smooth_deck`: cubic centreline
through the deck cells, constant width, each side cut 6 m behind the bank),
the banks are smoothed with the bridge counted as water, so the deck sides
are straight / evenly curved instead of pixel steps.

**Bridge lamp posts** – `generate_bridge_lamps.py`, layer
`campus_gyor_bridge_lamps` (`lamps:=false` drops it): pole clusters in the full
PCD around the deck (points 2.2–14 m above it, ≤ 1.5 m wide, ≥ 4 m tall), the
9 nearest to the middle of the deck (two staggered rows incl. the abutments) as
plain cylinders (r 0.1 m, 9 m – the lidar sees them only up to ~7 m), visual +
collision:

```bash
python3 campus_gyor_gz_description/scripts/generate_bridge_lamps.py /path/to/pointcloud_map_2026_07_20.pcd
```

The ground's colours come from `generate_ground_colour.py` (see above);
the other colours are SDF materials (`models/*/model.sdf`).
`ground_grid.npz` keeps the filled height grid and the masks.

Checks: node elevations of `lanelet2_map_2026_12_28.osm` vs. ground: median −0.15 m,
5–95 % −0.42 … +0.03 m (every node on the ground). A box dropped on the
bridge rests on the deck at z ≈ 5.9 m.

![ground preview](docs/ground_preview.png)

**Height map** of the ground level (`ground_grid.npz`, 1 m cells, map-frame
z): land from −4.0 m (river banks) to +6.2 m (the bridge deck and its ramps),
the campus mostly −2 … +1 m; 1 m contour lines, the river in grey, the bridge
deck outlined, the entity-tree hooks marked. Heights outside the scanned area
are filled (see below), so the smooth patches there are interpolated, not
measured.

![ground height map](docs/ground_height.png)

```bash
python3 campus_gyor_gz_description/scripts/plot_ground_height.py   # -> docs/ground_height.png
```

Regenerate (needs numpy, scipy, pillow, matplotlib, pyyaml, shapely >= 2.1,
scikit-image, triangle; quickjs for generate_slide_park.py, open3d for convert_lexus3_mesh.py and convert_leaf_mesh.py):

```bash
python3 campus_gyor_gz_description/scripts/generate_ground.py \
  /path/to/pointcloud_map_2026_07_20_only_ground.pcd \
  --lanelet /path/to/lanelet2_map_2026_12_28.osm --preview /tmp/ground_preview.png
```

Heights outside the scanned area (≈ 68 % of the marked land) are
interpolated; they need new measurements. Not yet modelled: bridge piers /
structure.
