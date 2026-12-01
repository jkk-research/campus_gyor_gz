#!/usr/bin/env python3
"""Rába Quelle water slide park and pools from the Science Park II simulator, as a Gazebo model.

The simulator builds the slide park with its own geometry code (r3_fac.js,
"egyedi 3D elemek": slidePark() - lattice tower ("vase"), stair tower, wide
open family slide, closed tube slides, spheres, funnel, spiral slide, splash
pools, retaining wall - and pools() - pools, kids' water castle, cabins).
Its footprint building (data.js bld 1518) is skipped there and in
generate_buildings.py.

This script runs that JavaScript unchanged in QuickJS (pip install quickjs):
the drawing helpers (quad, tube, beam, cyl, disc, sphere, boxO, prism, ...)
fill a vertex-coloured triangle collector, the polygon caps (HP.cap) are
triangulated here (shapely). The simulator frame (x east, y north, z up from
the ground; the three.js arrays hold x, z, -y) is projected to the map frame
(sp2_common) and corrected by the displacement field; the heights stand on
the ground mesh: parts at ground level (z < --ground-follow) follow the
ground, the rest stands on the median ground height of the park. Triangles
outside the ground mesh are dropped (most pools lie south of the scanned area).

Writes models/campus_gyor_slide_park/ (one OBJ + MTL, one material per
colour, visual only).
"""

import argparse
import os

import numpy as np
import shapely
from scipy import ndimage

from sp2_common import Displacement, load_sim_data, sim_to_map_affine

STUBS = r"""
var SP = {fac: {}};
var document = undefined;
function __hex(h) { var v = parseInt(h.slice(1), 16); return {r: (v >> 16 & 255) / 255, g: (v >> 8 & 255) / 255, b: (v & 255) / 255}; }
var __T = {Color: function (h) { var c = __hex(h); this.r = c.r; this.g = c.g; this.b = c.b; }};
function __Geo() { this.pos = []; this.col = []; this.idx = []; this.caps = []; }
var __H = {Geo: __Geo, cap: function (T, g, ring, n, hole, z, cl) { g.caps.push([ring.slice(0, 2 * n), z, [cl.r, cl.g, cl.b]]); }};
"""
EXPORT = r"""
  globalThis.__run = function () {
    T = __T; HP = __H; X = new __H.Geo();
    slidePark(X); pools(X);
    return JSON.stringify({pos: X.pos, col: X.col, idx: X.idx, caps: X.caps});
  };
"""


def run_sim_code(r3_fac):
    import quickjs
    src = open(r3_fac, encoding="utf-8").read()
    s = src.find("/* ===== egyedi 3D elemek")
    e = src.find("})();", s)
    if s < 0 or e < 0:
        raise SystemExit("custom 3D section not found in " + r3_fac)
    ctx = quickjs.Context()
    ctx.eval(STUBS + src[s:e] + EXPORT + "})();")
    import json
    return json.loads(ctx.eval("__run()"))


def mat_name(h):
    return "c_" + "_".join(str(int(h[i:i + 2], 16)) for i in (1, 3, 5))


def hexcol(rgb):
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in rgb)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sim_data", help="Science Park II simulator data.js (02_forras/src/data.js); r3_fac.js is read next to it")
    p.add_argument("--ground-grid", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--ground", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground.obj"))
    p.add_argument("--displacement", default=os.path.join(models, "campus_gyor_buildings", "sim_displacement.npz"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_slide_park"))
    p.add_argument("--ground-follow", type=float, default=0.7, help="vertices below this follow the ground [m]")
    p.add_argument("--shade", type=float, default=0.92, help="colour factor (as the ground colours)")
    args = p.parse_args()

    G = run_sim_code(os.path.join(os.path.dirname(args.sim_data), "r3_fac.js"))
    pos = np.asarray(G["pos"], float).reshape(-1, 3)
    P = np.c_[pos[:, 0], -pos[:, 2], pos[:, 1]]  # x, y, z in the simulator frame
    C = np.asarray(G["col"], float).reshape(-1, 3)
    F = np.asarray(G["idx"], int).reshape(-1, 3)
    tris, cols = [P[F]], [C[F[:, 0]]]
    for ring, z, cl in G["caps"]:
        poly = shapely.Polygon(np.asarray(ring, float).reshape(-1, 2)).buffer(0)
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
            xy = np.asarray(t.exterior.coords)[:3]
            tris.append(np.c_[xy, np.full(3, z)][None])
            cols.append(np.asarray(cl, float)[None])
    T, Cl = np.concatenate(tris), np.concatenate(cols)
    print(f"simulator geometry: {len(F)} triangles + {len(T) - len(F)} cap triangles")

    # simulator frame -> map frame
    d = load_sim_data(args.sim_data)
    M = sim_to_map_affine(d["meta"])
    xy = np.c_[T[..., :2].reshape(-1, 2), np.ones(T.shape[0] * 3)] @ M
    if os.path.exists(args.displacement):
        xy = xy + Displacement.load(args.displacement)(xy)
    T = np.concatenate([xy.reshape(-1, 3, 2), T[..., 2:]], axis=2)

    # keep what lies on the ground mesh
    from generate_ground_colour import read_obj
    V, Fg = read_obj(args.ground)
    gtri = shapely.polygons(V[Fg][:, :, :2])
    gtri = gtri[shapely.area(gtri) > 1e-6]
    ground = shapely.unary_union(gtri)
    cen = shapely.points(T[..., :2].mean(1))
    keep = shapely.contains(ground, cen)
    # horizontal pieces (pools, decks, discs) are cut at the edge of the ground mesh
    hor = keep & (np.ptp(T[..., 2], axis=1) < 1e-6)
    tp = shapely.polygons(T[hor][..., :2])
    edge = ~shapely.within(tp, ground)
    cut_T, cut_C = [], []
    for t3, c, poly in zip(T[hor][edge], Cl[hor][edge], tp[edge]):
        part = shapely.intersection(poly, ground)
        for q in shapely.get_parts(shapely.constrained_delaunay_triangles(part)):
            xy = np.asarray(q.exterior.coords)[:3]
            cut_T.append(np.c_[xy, np.full(3, t3[0, 2])])
            cut_C.append(c)
    drop = np.zeros(len(T), bool)
    drop[np.flatnonzero(hor)[edge]] = True
    keep &= ~drop
    T, Cl = np.concatenate([T[keep], np.reshape(cut_T, (-1, 3, 3))]), np.concatenate([Cl[keep], np.reshape(cut_C, (-1, 3))])
    print(f"{keep.sum()} of {len(keep)} triangles over the ground mesh, {len(cut_T)} cut at its edge")

    # heights: on the ground
    g = np.load(args.ground_grid)
    gz, x0, y0, res = g["z"], float(g["x0"]), float(g["y0"]), float(g["res"])
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]

    def zg(q):
        return ndimage.map_coordinates(zf, [(q[:, 1] - y0) / res - 0.5, (q[:, 0] - x0) / res - 0.5], order=1)

    flat = T.reshape(-1, 3)
    zground = zg(flat)
    base = float(np.median(zground[flat[:, 2] < args.ground_follow]))
    print(f"ground under the park: {zground.min():.2f} ... {zground.max():.2f}, base {base:.2f}")
    flat[:, 2] += np.where(flat[:, 2] < args.ground_follow, zground, base)
    T = flat.reshape(-1, 3, 3)

    # one OBJ, one material per colour; both faces (open troughs, discs, thin walls)
    os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    obj = os.path.join(args.out_dir, "meshes", "slide_park.obj")
    names = np.array([hexcol(c) for c in Cl])
    with open(os.path.splitext(obj)[0] + ".mtl", "w") as f:
        f.write("# Raba Quelle slide park, colours of the Science Park II simulator (generate_slide_park.py)\n")
        for h in sorted(set(names)):
            r, g_, b = (args.shade * int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
            f.write(f"newmtl {mat_name(h)}\nKa {r:.3f} {g_:.3f} {b:.3f}\nKd {r:.3f} {g_:.3f} {b:.3f}\n"
                    "Ks 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n\n")
    nv = 0
    with open(obj, "w") as f:
        f.write("# Raba Quelle slide park (map frame, metres), generated by generate_slide_park.py\n")
        f.write("mtllib slide_park.mtl\no slide_park\n")
        for h in sorted(set(names)):
            Tk = T[names == h]
            n = np.cross(Tk[:, 1] - Tk[:, 0], Tk[:, 2] - Tk[:, 0])
            ok = np.linalg.norm(n, axis=1) > 1e-9
            Tk, n = Tk[ok], n[ok] / np.linalg.norm(n[ok], axis=1, keepdims=True)
            f.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in Tk.reshape(-1, 3)))
            f.write("".join(f"vn {x:.3f} {y:.3f} {z:.3f}\nvn {-x:.3f} {-y:.3f} {-z:.3f}\n" for x, y, z in n))
            f.write(f"usemtl {mat_name(h)}\n")
            out = []
            for k in range(len(Tk)):
                a, b, c = nv + 3 * k + 1, nv + 3 * k + 2, nv + 3 * k + 3
                n1, n2 = 2 * k + 1 + nv // 3 * 2, 2 * k + 2 + nv // 3 * 2
                out.append(f"f {a}//{n1} {b}//{n1} {c}//{n1}\nf {a}//{n2} {c}//{n2} {b}//{n2}\n")
            f.write("".join(out))
            nv += 3 * len(Tk)
    print(f"wrote {obj}: {nv // 3} triangles (x2 faces), {len(set(names))} colours")

    with open(os.path.join(args.out_dir, "model.sdf"), "w") as f:
        f.write("""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_slide_park.py - do not edit by hand.
     Raba Quelle water slide park and pools as the Science Park II simulator builds them
     (r3_fac.js slidePark / pools), map frame, visual only. -->
<sdf version="1.9">
  <model name="campus_gyor_slide_park">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <geometry><mesh><uri>model://campus_gyor_slide_park/meshes/slide_park.obj</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
""")
    with open(os.path.join(args.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_slide_park</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Raba Quelle water slide park and pools (Science Park II simulator geometry).</description>
</model>
""")


if __name__ == "__main__":
    main()
