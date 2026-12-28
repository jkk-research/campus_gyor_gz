#!/usr/bin/env python3
"""Simple trees of the Gyor campus world, in the Science Park II simulator's style.

Look: as the simulator's 3D view (r2_3d.js): a 5-sided trunk (r 0.25 -> 0.35 m,
brown 0x7a5a3a) and an icosahedron crown (detail 1, slightly taller than wide,
green HSL(0.28-0.34, 0.38, 0.36-0.46)).

Places and sizes come from the lidar map where it saw the trees (the
simulator's own OSM trees are sparse):
  * canopy height model: highest point per 0.25 m cell 1.5 ... 40 m above the
    ground mesh (cache of generate_buildings.py), outside the fitted building
    footprints (+1 m) and inside the modelled land;
  * opening (r 0.75 m) drops walls, fences and poles; tree tops are local maxima
    (r --top-radius) at least --min-height high (buses and vans are lower);
  * crown radius from the watershed segment of each top, the crown reaches the
    measured top height; segments without ground returns below (>= 15 %) are
    roofs of unmodelled structures, not trees.
Where the lidar saw nothing, the simulator's trees are used (moved by the
displacement field of generate_buildings.py, size as in the simulator).

Output: models/campus_gyor_trees (one OBJ + MTL; collision only on the trunks).
"""

import argparse
import colorsys
import os
import time

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from sp2_common import Displacement, load_sim_data, obj_xy_area, sim_road_area, sim_to_map_affine, to_map

# areas kept free of trees by hand (x0, y0, x1, y1 in the map frame):
#   between Igazgatasi epulet and the road in front of it
#   forecourt of the library (its trees are in EXTRA_TREES)
#   concrete wall behind the carport at Uveges (a pipe, not a tree)
#   upper storeys over the pavement at the Spar and the house beside it
#   terraces and walls of the dormitories and of Igazgatasi epulet, sports hall (no trunks in the cloud)
NO_TREES = [(-242.5, -32.0, -234.0, -18.0), (-219.0, -69.5, -213.0, -57.5), (-198.0, -104.5, -189.0, -90.5),
            (-171.0, -139.5, -167.5, -136.0), (-148.0, 111.0, -145.0, 114.5),
            (-186.0, 106.0, -152.0, 128.0), (-143.0, 4.0, -140.0, 8.0), (121.0, -11.5, 139.0, 25.0),
            (-157.0, -157.0, -113.0, -132.0), (13.0, -70.0, 31.0, -46.0)]
# trees added by hand (x, y, height, crown radius): on the mounds of the library forecourt at the
# lidar trunks; three small ones in front of Igazgatasi epulet, near scanned trees; a bush beside the
# terrace of a dormitory (1.4 m west of its place, else it would stick in the terrace)
# and a slim tree close to the wall (the height of the wall was taken for its top)
EXTRA_TREES = [(-220.0, -68.6, 7.0, 2.1), (-191.6, -92.0, 10.5, 1.4), (-145.5, -145.0, 5.0, 1.5),
               (-129.3, -147.5, 5.0, 1.5), (-119.0, -143.5, 5.0, 1.5),
               (17.7, -52.8, 8.0, 2.4), (20.7, -56.1, 9.0, 2.8), (16.9, -62.4, 8.0, 2.4), (20.2, -65.6, 7.6, 2.8),
               (24.3, -61.3, 8.0, 2.4), (25.6, -56.1, 8.0, 2.6), (23.2, -49.2, 8.5, 2.4), (28.2, -48.6, 8.0, 2.2)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def icosphere():
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = list(V / np.linalg.norm(V, axis=1, keepdims=True))
    mid, F2 = {}, []

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            p = V[a] + V[b]
            V.append(p / np.linalg.norm(p))
            mid[k] = len(V) - 1
        return mid[k]

    for a, b, c in F:  # detail 1: 80 faces
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(V), np.array(F2)


def trunk_prism(r0, r1, h, sides=5):
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    bot = np.c_[r1 * np.cos(a), r1 * np.sin(a), np.zeros(sides)]
    top = np.c_[r0 * np.cos(a), r0 * np.sin(a), np.full(sides, h)]
    V = np.vstack([bot, top])
    N = np.vstack([np.c_[np.cos(a), np.sin(a), np.zeros(sides)]] * 2)
    F = []
    for i in range(sides):
        j = (i + 1) % sides
        F += [(i, j, sides + j), (i, sides + j, sides + i)]
    return V, N, np.array(F)


class ObjWriter:
    def __init__(self):
        self.parts = {}  # material -> list of (V, N, F)

    def add(self, mat, V, N, F):
        self.parts.setdefault(mat, []).append((V, N, F))

    def write(self, path, materials=None, only=None, name="trees"):
        mtl = os.path.splitext(os.path.basename(path))[0] + ".mtl"
        if materials:
            with open(os.path.join(os.path.dirname(path), mtl), "w") as f:
                for m, rgb in materials.items():
                    f.write(f"newmtl {m}\nKa {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\nKd {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\n"
                            f"Ks 0.02 0.02 0.02\nNs 5\nd 1.0\nillum 2\n\n")
        n0, nt = 0, 0
        with open(path, "w") as f:
            f.write(f"# campus_gyor_{name}, generated by generate_trees.py (map frame, metres)\n")
            if materials:
                f.write(f"mtllib {mtl}\n")
            now = None
            for mat, parts in sorted(self.parts.items(), key=lambda part: part[0] != "trunk"):
                if only and mat not in only:
                    continue
                part = "trunks" if mat == "trunk" else "crowns"
                if part != now:  # a visual each: a lidar sees into the crowns
                    f.write(f"o {part}\n")
                    now = part
                V = np.vstack([p[0] for p in parts])
                N = np.vstack([p[1] for p in parts])
                off = np.cumsum([0] + [len(p[0]) for p in parts])[:-1]
                F = np.vstack([p[2] + o for p, o in zip(parts, off)]) + n0 + 1
                f.write("".join(f"v {x:.2f} {y:.2f} {z:.2f}\n" for x, y, z in V))
                f.write("".join(f"vn {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in N))
                if materials:
                    f.write(f"usemtl {mat}\n")
                f.write("".join(f"f {a}//{a} {b}//{b} {c}//{c}\n" for a, b, c in F))
                n0 += len(V)
                nt += len(F)
        return nt


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sim_data", help="Science Park II simulator data.js (02_forras/src/data.js)")
    p.add_argument("lidar_cache", help="lidar raster cache written by generate_buildings.py --cache")
    p.add_argument("--ground-grid", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--buildings", default=os.path.join(models, "campus_gyor_buildings", "fit_report.csv"))
    p.add_argument("--displacement", default=os.path.join(models, "campus_gyor_buildings", "sim_displacement.npz"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_trees"))
    p.add_argument("--min-height", type=float, default=4.5, help="lowest tree top above ground [m]")
    p.add_argument("--top-radius", type=float, default=2.5, help="min distance of two tree tops [m]")
    p.add_argument("--min-ground-under", type=float, default=0.15,
                   help="share of the crown area with ground returns below (else a roof)")
    p.add_argument("--roads", default=os.path.join(models, "campus_gyor_road", "meshes"),
                   help="road model meshes (asphalt.obj, parking.obj of generate_road.py)")
    p.add_argument("--road-clearance", type=float, default=0.8, help="trunk distance from a road edge [m]")
    p.add_argument("--exclude", nargs="*",
                   default=[os.path.join(models, "campus_gyor_slide_park", "meshes", "slide_park.obj")],
                   help="no trees under these meshes (the lidar takes the slide supports for trunks)")
    p.add_argument("--exclude-clearance", type=float, default=1.5, help="[m]")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    d = load_sim_data(args.sim_data)
    M = sim_to_map_affine(d["meta"])
    disp = Displacement.load(args.displacement) if os.path.exists(args.displacement) else None
    g = np.load(args.ground_grid)
    gz, gx0, gy0, gres, land = g["z"], float(g["x0"]), float(g["y0"]), float(g["res"]), g["land"]
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]

    def ground_z(x, y):
        return ndimage.map_coordinates(zf, [(y - gy0) / gres - 0.5, (x - gx0) / gres - 0.5], order=1, mode="nearest")

    def on_land(x, y):
        r = np.clip(((y - gy0) / gres).astype(int), 0, land.shape[0] - 1)
        c = np.clip(((x - gx0) / gres).astype(int), 0, land.shape[1] - 1)
        return land[r, c]

    z = np.load(args.lidar_cache)
    hmax, cnt, res = z["hmax"], z["cnt"], float(z["res"])
    x0, y0 = float(z["x0"]), float(z["y0"])
    ny, nx = hmax.shape
    X = x0 + (np.arange(nx) + 0.5) * res
    Y = y0 + (np.arange(ny) + 0.5) * res

    # fitted building footprints = union of the (non-vertical) triangles of the buildings mesh
    log("building mask")
    # (and of the detailed buildings)
    objs = [os.path.join(os.path.dirname(args.buildings), "meshes", "buildings.obj"),
            os.path.join(models, "campus_gyor_detailed_buildings", "meshes", "buildings.obj")]
    Vb = []
    for obj in objs:
        if os.path.exists(obj):
            with open(obj) as f:
                Vb += [[float(t) for t in line.split()[1:3]] for line in f if line.startswith("v ")]
    Vb = np.array(Vb)
    tris = [Polygon(Vb[i:i + 3]) for i in range(0, len(Vb) - 2, 3)]
    foot = shapely.unary_union([t for t in tris if t.area > 1e-3]).buffer(1.0)
    XX, YY = np.meshgrid(X, Y)
    bmask = shapely.contains_xy(foot, XX, YY)

    log("canopy height model")
    landc = on_land(XX.ravel(), YY.ravel()).reshape(ny, nx)
    chm = np.where(np.isfinite(hmax), hmax, 0.0)
    veg = (chm > 2.0) & ~bmask & landc
    veg = ndimage.binary_opening(veg, structure=np.ones((7, 7), bool))  # walls, fences, poles out
    chm_s = ndimage.gaussian_filter(np.where(veg, chm, 0.0), 2.0)
    tops = peak_local_max(chm_s, min_distance=int(args.top_radius / res), threshold_abs=args.min_height,
                          labels=veg.astype(int), exclude_border=False)
    markers = np.zeros((ny, nx), np.int32)
    markers[tops[:, 0], tops[:, 1]] = np.arange(1, len(tops) + 1)
    seg = watershed(-chm_s, markers, mask=veg)
    area = ndimage.sum(np.ones_like(seg), seg, index=np.arange(1, len(tops) + 1)) * res * res
    htop = ndimage.maximum(chm, seg, index=np.arange(1, len(tops) + 1))
    # roofs of unmodelled structures look like crowns from above; under a real crown
    # the lidar (driving past) also sees the ground
    ground_seen = ndimage.binary_closing(z["gcnt"] > 0, structure=np.ones((5, 5), bool))
    under = ndimage.mean(ground_seen, seg, index=np.arange(1, len(tops) + 1))
    trees, n_roof = [], 0
    for k, (r, c) in enumerate(tops):
        if under[k] < args.min_ground_under:
            n_roof += 1
            continue
        R = float(np.clip(np.sqrt(area[k] / np.pi), 1.2, 7.0))
        H = float(np.clip(htop[k], args.min_height, 35.0))
        trees.append((X[c], Y[r], H, R, "pcd"))
    log(f"  {len(trees)} trees from the lidar map ({n_roof} candidates without ground below dropped)")

    # simulator trees where the lidar did not look
    seen = ndimage.distance_transform_edt(cnt == 0) * res < 6
    T = to_map(d["trees"], M)
    if disp is not None:
        T = T + disp(T)
    P = np.array([(t[0], t[1]) for t in trees]) if trees else np.zeros((0, 2))
    nsim = 0
    for x, y in T:
        if not on_land(np.array([x]), np.array([y]))[0]:
            continue
        r, c = int((y - y0) / res), int((x - x0) / res)
        if 0 <= r < ny and 0 <= c < nx and seen[r, c]:
            continue
        if len(P) and np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)) < 4.0:
            continue
        s = 0.8 + 0.6 * rng.random()  # as in the simulator
        trees.append((x, y, 3.2 + 2.0 * s + 2.6 * s * 1.15, 2.6 * s, "sim"))
        nsim += 1
    log(f"  {nsim} simulator trees in unscanned places")

    # no trunks on the carriageway
    road = shapely.unary_union([obj_xy_area([os.path.join(args.roads, m) for m in ("asphalt.obj", "parking.obj")]),
                                sim_road_area(d, M, disp)]).buffer(args.road_clearance)
    on_road = shapely.contains_xy(road, np.array([t[0] for t in trees]), np.array([t[1] for t in trees]))
    trees = [t for t, r in zip(trees, on_road) if not r]
    log(f"  {int(on_road.sum())} trees on roads dropped")
    if args.exclude:
        under = obj_xy_area(args.exclude).buffer(args.exclude_clearance)
        hit = shapely.contains_xy(under, np.array([t[0] for t in trees]), np.array([t[1] for t in trees]))
        trees = [t for t, h in zip(trees, hit) if not h]
        log(f"  {int(hit.sum())} trees under excluded meshes (slide park) dropped")

    for x0, y0, x1, y1 in NO_TREES:
        n0 = len(trees)
        trees = [t for t in trees if not (x0 < t[0] < x1 and y0 < t[1] < y1)]
        log(f"  {n0 - len(trees)} trees in the no-tree area {x0, y0, x1, y1} dropped")
    trees += [(*q, "pcd") for q in EXTRA_TREES]

    log("meshes")
    IV, IF = icosphere()
    W = ObjWriter()
    greens = {}
    for k in range(4):
        h, l = 0.28 + 0.06 * (k + 0.5) / 4, 0.36 + 0.1 * ((k * 3 % 4) + 0.5) / 4
        greens[f"crown_{k}"] = colorsys.hls_to_rgb(h, l, 0.38)
    for x, y, H, R, src in trees:
        zg = float(ground_z(np.array([x]), np.array([y]))[0])
        R = min(R, (H - 1.2) / 2.3)  # crown bottom at least 1.2 m above the ground
        cz = H - 1.15 * R
        k = 0.85 + 0.3 * rng.random()
        tw = max(1.0, (R / 2.6) ** 0.5)
        tv, tn, tf = trunk_prism(0.25 * tw, 0.35 * tw, cz)
        W.add("trunk", tv + [x, y, zg - 0.2], tn, tf)
        cv = IV * [R, R, 1.15 * R]
        cn = IV / [1, 1, 1.15]
        cn /= np.linalg.norm(cn, axis=1, keepdims=True)
        W.add(f"crown_{rng.integers(4)}", cv + [x, y, zg + cz], cn, IF)
    os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    mats = {"trunk": (0x7a / 255, 0x5a / 255, 0x3a / 255), **greens}
    nt = W.write(os.path.join(args.out_dir, "meshes", "trees.obj"), mats)
    W.write(os.path.join(args.out_dir, "meshes", "trunks.obj"), None, only={"trunk"}, name="trunks")
    with open(os.path.join(args.out_dir, "model.sdf"), "w") as f:
        f.write("""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_trees.py - do not edit by hand.
     Trees in the Science Park II simulator style; places and sizes from the lidar map. -->
<sdf version="1.9">
  <model name="campus_gyor_trees">
    <static>true</static>
    <link name="link">
      <visual name="trunks">
        <geometry><mesh><uri>model://campus_gyor_trees/meshes/trees.obj</uri><submesh><name>trunks</name></submesh></mesh></geometry>
      </visual>
      <visual name="crowns">
        <geometry><mesh><uri>model://campus_gyor_trees/meshes/trees.obj</uri><submesh><name>crowns</name></submesh></mesh></geometry>
      </visual>
      <collision name="trunks">
        <geometry><mesh><uri>model://campus_gyor_trees/meshes/trunks.obj</uri></mesh></geometry>
      </collision>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(args.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_trees</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Trees of the Gyor campus (Science Park II simulator style, lidar places and sizes).</description>
</model>
""")
    with open(os.path.join(args.out_dir, "trees.csv"), "w") as f:
        f.write("x,y,height,crown_radius,source\n")
        f.writelines(f"{x:.2f},{y:.2f},{H:.1f},{R:.1f},{s}\n" for x, y, H, R, s in trees)
    log(f"  {len(trees)} trees, {nt} triangles -> {args.out_dir}")


if __name__ == "__main__":
    main()
