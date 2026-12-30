#!/usr/bin/env python3
"""Paint the lanelet2 map onto the Gyor campus ground: asphalt, lane lines, zebras, arrows.

The road layers are drawn by the lanelet2_rviz2 package (the same renderer as in
RViz): this script starts its node on the given .osm, takes the latched
/lanelet_markers MarkerArray once and turns the selected layers into Gazebo meshes.

  * layers kept: road, lane_lines, turn_arrows, crosswalk, stop_lines, parking
    (left out: speed tint, junction guide lines, chevrons, sign icons – RViz aids,
    not paint on the road)
  * the flat (z = 0) triangles are subdivided (longest edge <= --max-edge) and
    draped on the ground mesh, a few centimetres above it, so they follow the terrain
  * every layer is clipped to the ground outline shrunk by --edge-margin m, so the
    lanelets that run on beyond the modelled area end inside it, not on its rim
  * the asphalt is widened by --widen m on both sides (union of the road
    triangles, buffered, re-triangulated), so it covers the simulator's road
    painted on the ground below it, which is a little off the lanelets
  * it is left out where the ramp in front of Igazgatasi epulet begins
  * the outlines of the parking areas end at the lanelets that lead into them
  * one mesh per colour, colours are set in the SDF

Input: --osm (needs a sourced ROS 2 environment with lanelet2_rviz2 and working
DDS) or --markers, a dump of tools/lanelet_dump (same renderer, no ROS graph).
Needs the generated ground mesh (generate_ground.py). Writes models/campus_gyor_road/.
"""

import argparse
import os
import subprocess
import time

import numpy as np

from generate_street_details import ENTRANCE_CUT
from generate_traffic_lanes import read_ground as height_of

RAMP = ENTRANCE_CUT[0]      # its corner beside the parking bay

# layer -> (height above ground [m], colour mapping)
LAYERS = {
    "parking": 0.025,
    "road": 0.03,
    "lane_lines": 0.07,
    "stop_lines": 0.08,
    "crosswalk": 0.08,
    "turn_arrows": 0.08,
}

# Gazebo materials: name -> (ambient, diffuse)
MATERIALS = {
    "asphalt": ((0.20, 0.20, 0.21), (0.27, 0.27, 0.28)),
    "parking": ((0.24, 0.24, 0.25), (0.33, 0.33, 0.34)),
    "white": ((0.80, 0.80, 0.80), (0.92, 0.92, 0.92)),
    "yellow": ((0.75, 0.58, 0.20), (0.95, 0.75, 0.28)),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def material_of(layer, rgb):
    r, g, b = rgb
    if layer == "road":
        return "asphalt"
    if layer == "parking":
        return "white" if max(r, g, b) > 0.35 else "parking"  # outlines vs fill
    if r > 0.8 and g > 0.6 and b < 0.45:
        return "yellow"
    return "white"


def capture_markers(osm, timeout):
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from visualization_msgs.msg import MarkerArray

    from ament_index_python.packages import get_package_prefix
    exe = os.path.join(get_package_prefix("lanelet2_rviz2"), "lib", "lanelet2_rviz2", "lanelet2_rviz2")
    proc = subprocess.Popen([exe, "--ros-args",
                             "-p", f"osm_file_path:={osm}", "-p", "refresh_freq:=0",
                             "-p", "use_elevation:=false", "-p", "frame_id:=map"])
    rclpy.init()
    node = rclpy.create_node("campus_gyor_road_capture")
    got = {}
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(MarkerArray, "/lanelet_markers", lambda m: got.setdefault("msg", m), qos)
    t0 = time.time()
    try:
        while "msg" not in got and time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        proc.terminate()
        proc.wait(timeout=10)
    if "msg" not in got:
        raise SystemExit("no /lanelet_markers received (is lanelet2_rviz2 built and sourced?)")
    layers = {}
    for m in got["msg"].markers:
        if m.ns not in LAYERS or not m.points:
            continue
        P = np.array([(p.x, p.y) for p in m.points]).reshape(-1, 3, 2)
        if m.colors:
            C = np.array([(c.r, c.g, c.b) for c in m.colors]).reshape(-1, 3, 3)[:, 0]
        else:
            C = np.tile([m.color.r, m.color.g, m.color.b], (len(P), 1))
        layers[m.ns] = (P, C)
        log(f"  {m.ns}: {len(P)} triangles")
    return layers


def read_dump(path):
    """Text dump of tools/lanelet_dump: '# <layer> <n>' then n lines 'x y z r g b'."""
    layers, ns, rows = {}, None, []

    def flush():
        if ns in LAYERS and rows:
            A = np.array(rows, float)
            layers[ns] = (A[:, :2].reshape(-1, 3, 2), A[::3, 3:6])
            log(f"  {ns}: {len(A) // 3} triangles")

    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                flush()
                ns, rows = line.split()[1], []
            else:
                rows.append([float(t) for t in line.split()])
    flush()
    return layers


def read_ground(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    V, F = np.array(V), np.array(F)
    e1, e2 = V[F[:, 1], :2] - V[F[:, 0], :2], V[F[:, 2], :2] - V[F[:, 0], :2]
    F = F[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-8]  # top surface, no skirts
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    import shapely
    outline = shapely.unary_union(shapely.polygons(V[F][:, :, :2])).buffer(0.01).buffer(-0.01)
    # slivers between the triangles leave pinholes in the union: drop holes < 1 m2
    outline = shapely.union_all([shapely.Polygon(q.exterior, [r for r in q.interiors if shapely.Polygon(r).area >= 1.0])
                                 for q in shapely.get_parts(outline)])
    return height_of(path), outline     # not matplotlib's: it refuses the mesh of cut_ground.py


def triangulate(g):
    """(Multi)Polygon -> triangle soup (n,3,2)."""
    import shapely
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(g))
    if not len(tris):
        return np.zeros((0, 3, 2))
    return shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(len(tris), 4, 2)[:, :3]


def clip(T, C, area):
    """Triangle soup (n,3,2) cut to area; triangles inside kept as they are, the others re-triangulated."""
    import shapely
    P = shapely.polygons(T)
    shapely.prepare(area)
    inside = shapely.contains(area, P)
    out_T, out_C = [T[inside]], [C[inside]]
    for i in np.flatnonzero(~inside & shapely.intersects(area, P)):
        W = triangulate(shapely.intersection(P[i], area))
        out_T.append(W)
        out_C.append(np.repeat(C[i:i + 1], len(W), axis=0))
    return np.concatenate(out_T), np.concatenate(out_C)


def widen(T, C, width):
    """Union of a triangle soup (n,3,2), grown by width on every side, as a triangle soup."""
    import shapely
    P = shapely.polygons(T)
    g = shapely.unary_union(P[shapely.area(P) > 1e-6]).buffer(width, quad_segs=4).simplify(0.05)
    W = triangulate(g)
    return W, np.repeat(C[:1], len(W), axis=0)


def subdivide(T, C, max_edge):
    """Longest-edge bisection of a triangle soup (n,3,2) until every edge <= max_edge."""
    done_T, done_C = [], []
    while len(T):
        L = np.stack([np.linalg.norm(T[:, (k + 1) % 3] - T[:, k], axis=1) for k in range(3)], 1)
        k = L.argmax(1)
        big = L[np.arange(len(T)), k] > max_edge
        done_T.append(T[~big]); done_C.append(C[~big])
        T, C, k = T[big], C[big], k[big]
        i = np.arange(len(T))
        a, b, c = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]
        m = (a + b) / 2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        C = np.concatenate([C, C])
    return np.concatenate(done_T), np.concatenate(done_C)


def write_obj(path, tris3, name):
    """Weld vertices, smooth normals, write OBJ."""
    pts = tris3.reshape(-1, 3)
    key = np.round(pts * 1000).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    V = np.zeros((len(uniq), 3))
    V[inv] = pts
    F = inv.reshape(-1, 3)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = fn[:, 2] < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    fn[flip] *= -1
    N = np.zeros_like(V)
    for j in range(3):
        np.add.at(N, F[:, j], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    with open(path, "w") as f:
        f.write(f"# {name}, generated by generate_road.py (map frame, metres)\no {name}\n")
        f.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in V))
        f.write("".join(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in N))
        f.write("s 1\n")
        f.write("".join(f"f {a}//{a} {b}//{b} {c}//{c}\n" for a, b, c in F + 1))
    return len(V), len(F)


def write_sdf(model_dir, meshes):
    visuals = []
    for mat in meshes:
        amb, dif = MATERIALS[mat]
        visuals.append(f"""    <visual name="{mat}">
      <cast_shadows>false</cast_shadows>
      <geometry><mesh><uri>model://campus_gyor_road/meshes/{mat}.obj</uri></mesh></geometry>
      <material>
        <ambient>{amb[0]} {amb[1]} {amb[2]} 1</ambient>
        <diffuse>{dif[0]} {dif[1]} {dif[2]} 1</diffuse>
        <specular>0.05 0.05 0.05 1</specular>
      </material>
    </visual>""")
    with open(os.path.join(model_dir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_road.py – do not edit by hand. -->
<sdf version="1.9">
  <model name="campus_gyor_road">
    <static>true</static>
    <!-- lanelet2 map painted on the ground (visual only, the ground mesh carries the collision) -->
    <link name="link">
{chr(10).join(visuals)}
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(model_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_road</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Lanelet2 road surface and markings of the Gyor campus, draped on the ground.</description>
</model>
""")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--osm", help="lanelet2 .osm map (local_x / local_y in the PCD map frame); "
                                   "rendered by the lanelet2_rviz2 node, received over ROS 2")
    src.add_argument("--markers", help="offline dump of tools/lanelet_dump instead of the ROS node")
    p.add_argument("--ground", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground.obj"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_road"))
    p.add_argument("--max-edge", type=float, default=2.5, help="longest triangle edge after draping [m]")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--widen", type=float, default=1.5, help="asphalt grown on both sides [m]")
    p.add_argument("--edge-margin", type=float, default=3.0,
                   help="paint kept this far inside the ground outline [m]")
    args = p.parse_args()

    if args.markers:
        log(f"reading {args.markers}")
        layers = read_dump(args.markers)
    else:
        log(f"rendering {args.osm} with lanelet2_rviz2")
        layers = capture_markers(os.path.abspath(args.osm), args.timeout)

    log("draping on the ground")
    ground, outline = read_ground(args.ground)
    area = outline.buffer(-args.edge_margin)
    import shapely      # the ground is sunk below the ramp of Igazgatasi epulet: the road ends beside it
    area = area.difference(shapely.unary_union(shapely.polygons([RAMP])))
    lanes = shapely.polygons(layers["road"][0])
    beside = area.difference(shapely.unary_union(lanes[shapely.area(lanes) > 1e-6]))
    groups = {}
    for ns, (T, C) in layers.items():
        if ns == "road" and args.widen > 0:
            n0 = len(T)
            T, C = widen(T, C, args.widen)
            log(f"  road: widened by {args.widen} m, {n0} -> {len(T)} triangles")
        n0 = len(T)
        if ns == "parking":
            line = np.array([material_of(ns, c) == "white" for c in C])
            T, C = (np.concatenate(q) for q in zip(clip(T[~line], C[~line], area), clip(T[line], C[line], beside)))
        else:
            T, C = clip(T, C, area)
        log(f"  {ns}: clipped {args.edge_margin} m inside the ground outline, {n0} -> {len(T)} triangles")
        T, C = subdivide(T, C, args.max_edge)
        z = np.ma.filled(ground(T[..., 0].ravel(), T[..., 1].ravel()), np.nan).reshape(-1, 3)
        ok = np.isfinite(z).all(1)
        T3 = np.concatenate([T[ok], z[ok, :, None] + LAYERS[ns]], axis=2)
        mats = np.array([material_of(ns, c) for c in C[ok]])
        log(f"  {ns}: {ok.sum()} of {len(ok)} triangles on the ground")
        for mat in np.unique(mats):
            groups.setdefault(mat, []).append(T3[mats == mat])

    os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    total = 0
    for mat, parts in groups.items():
        nv, nf = write_obj(os.path.join(args.out_dir, "meshes", f"{mat}.obj"), np.concatenate(parts), mat)
        total += nf
        log(f"  {mat}.obj: {nv} verts, {nf} triangles")
    write_sdf(args.out_dir, list(groups))
    log(f"wrote {args.out_dir} ({total} triangles)")


if __name__ == "__main__":
    main()
