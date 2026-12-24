#!/usr/bin/env python3
"""Colour the ground like the Science Park II simulator's 3D view - as geometry.

The simulator paints its 3D ground with its 2D map renderer (SP.drawStatic in
r1_map2d.js, the "flat" view of the present state). This script takes the same
layers, colours and widths from the simulator's data.js:

  background, green areas (by kind), water and streams, plazas, parking areas,
  roads (casing + surface by class), footways / tracks / cycle paths, rail,
  surveyed parking stalls.

Building footprints are left out (the buildings are a separate 3D layer).
All geometry is projected to the map frame (sp2_common) and corrected by the
displacement field of generate_buildings.py when present.

No image texture: in this Fortress / ogre2 setup (Mesa) the mipmaps of a mesh
texture come out empty, so a textured ground vanishes (PBR albedo) or turns
black (OBJ map_Kd) a few tens of metres from the camera. Instead the painted
layers are made disjoint (upper layers cut the lower ones) and cut into the
triangles of the ground mesh: every coloured piece lies exactly in the plane
of its ground triangle, so the coloured visual is the ground surface itself
(no z-fighting), one material per colour (OBJ + MTL). The vertical skirts of
the ground mesh (river banks, bridge deck sides) get a bank colour. The
collision stays on ground.obj.

--simple: the plain variant (launch default, ground_texture_simple:=true): grass
everywhere, the built-up layers (plazas, parking areas, roads, paths, rail,
stalls) one shade of green darker, water and the river-bank sand in their own
colours. The roads are the lanelet asphalt of the road model on top.

--from-obj: no data.js – the colour areas are read back from an earlier output of
this script (its triangles by material) and cut into the present ground mesh,
the ground outside them is grass (e.g. after the ground grew, generate_ground.py
--lanelet).

Writes models/campus_gyor_ground/meshes/ground_colour.{obj,mtl}, with --simple
ground_colour_simple.{obj,mtl}.
"""

import argparse
import os
import time

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from sp2_common import ROAD_W, Displacement, load_sim_data, sim_to_map_affine

BG = "#a9c98a"  # grass (the simulator: "#f1eee7")
GREEN = {"g": "#dcebc8", "p": "#cbe5bb", "s": "#c3dcae", "c": "#d3e2cd", "b": "#efe5c4"}
WATER = "#a8cdea"
PLAZA = "#e9e3d6"
PARKING = "#e2e2e2"
# road class -> (surface, casing); all roads in the lanelet grey (the simulator colours
# them by class: P "#f7d06b", S "#f9e39a", T/R "#ffffff", V "#fbfbfb", D "#efe9dd")
LANE, LANE_EDGE = "#7f7f81", "#6b6b6d"
ROADS = {k: (LANE, LANE_EDGE) for k in "PSTRVD"}
EXACT = {LANE, LANE_EDGE}  # written as given, without --shade
PATHS = [("F", "#fdfaf3", 2.2), ("K", "#efe7d6", 1.6), ("X", "#e4d9c6", 2.0), ("C", "#bcd9f2", 2.2)]
RAIL = ("#7d8590", 1.4)
STALL = "#d2d0c8"
BANK = "#b8b09c"  # vertical skirts of the ground mesh

# --simple: everything green except water and sand
GRASS, GRASS_BUILT, SAND = BG, "#9bbd7c", "#e3d2a2"


def simple_colour(col):
    if col in (WATER, BANK):
        return col
    if col == GREEN["b"]:
        return SAND
    if col == BG or col in GREEN.values():
        return GRASS
    return GRASS_BUILT


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rgb(h, shade=1.0):
    return tuple(shade * int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


def read_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V), np.array(F)


def colours_from_obj(path):
    """Earlier output of this script -> {colour: xy area}, the skirts (BANK) left out."""
    V, groups, col = [], {}, None
    for line in open(path):
        if line.startswith("v "):
            V.append([float(t) for t in line.split()[1:3]])
        elif line.startswith("usemtl "):
            col = "#" + line.split()[1][2:]
            groups.setdefault(col, [])
        elif line.startswith("f "):
            groups[col].append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    V = np.array(V)
    out = {}
    for col, F in groups.items():
        if col == BANK or len(col) != 7:        # paving painted by cut_ground.py: that script adds it again
            continue
        P = shapely.polygons(V[np.array(F)])
        P = P[shapely.area(P) > 1e-6]
        out[col] = shapely.union_all(P, grid_size=1e-3)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sim_data", nargs="?", help="Science Park II simulator data.js (02_forras/src/data.js)")
    p.add_argument("--from-obj", default=None, help="colour areas from an earlier output instead of data.js")
    p.add_argument("--ground", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground.obj"))
    p.add_argument("--displacement", default=os.path.join(models, "campus_gyor_buildings", "sim_displacement.npz"))
    p.add_argument("--out", default=None, help="default: models/campus_gyor_ground/meshes/ground_colour[_simple].obj")
    p.add_argument("--simple", action="store_true", help="plain green variant (see above)")
    p.add_argument("--simplify", type=float, default=0.08, help="outline simplification [m]")
    p.add_argument("--min-area", type=float, default=0.05, help="smaller coloured pieces are dropped [m^2]")
    p.add_argument("--shade", type=float, default=0.92, help="colour factor (the simulator's light colours glare)")
    p.add_argument("--preview", default=None, help="top view PNG")
    args = p.parse_args()
    if not args.sim_data and not args.from_obj:
        p.error("give data.js or --from-obj")
    if args.out is None:
        args.out = os.path.join(models, "campus_gyor_ground", "meshes",
                                "ground_colour_simple.obj" if args.simple else "ground_colour.obj")

    V, F = read_obj(args.ground)
    e1, e2 = V[F[:, 1], :2] - V[F[:, 0], :2], V[F[:, 2], :2] - V[F[:, 0], :2]
    cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    top, skirt = F[np.abs(cr) > 1e-8], F[np.abs(cr) <= 1e-8]
    tri_poly = shapely.polygons(V[top][:, :, :2])
    lo, hi = V[:, :2].min(0) - 30, V[:, :2].max(0) + 30
    log(f"ground: {len(top)} surface triangles, {len(skirt)} skirt triangles")

    ground_area = shapely.unary_union(tri_poly)
    if args.from_obj:
        log(f"colour areas from {args.from_obj}")
        bg = simple_colour(BG) if args.simple else BG
        vis = {col: shapely.intersection(g, ground_area) for col, g in colours_from_obj(args.from_obj).items()}
        covered = shapely.union_all([g for col, g in vis.items() if col != bg])
        vis[bg] = ground_area.difference(covered)  # the old grass and the new ground
    else:
        d = load_sim_data(args.sim_data)
        M = sim_to_map_affine(d["meta"])
        disp = Displacement.load(args.displacement) if os.path.exists(args.displacement) else None
        log(f"displacement field: {'yes' if disp else 'no (projection only)'}")

        def conv(flat):
            P = np.asarray(flat, float).reshape(-1, 2) / 10.0
            P = np.c_[P, np.ones(len(P))] @ M
            return P

        def near(P):
            return not ((P.max(0) < lo).any() or (P.min(0) > hi).any())

        def corr(P):
            return P + disp(P) if disp is not None else P

        def polys(rings_list):
            out = []
            for rings in rings_list:
                R = [conv(r) for r in rings]
                if len(R[0]) >= 3 and near(R[0]):
                    g = Polygon(corr(R[0]), [corr(r) for r in R[1:] if len(r) >= 3]).buffer(0)
                    out.append(g)
            return shapely.unary_union(out) if out else Polygon()

        def lines(Ps, width):
            g = [LineString(P).buffer(width / 2, quad_segs=4) for P in Ps if len(P) >= 2]
            return shapely.unary_union(g) if g else Polygon()

        # paint order of SP.drawStatic, bottom to top: (colour, geometry)
        log("simulator layers")
        layers = []
        for key, col in GREEN.items():
            if key in d["green"]:
                layers.append((col, polys(d["green"][key])))
        water = shapely.union(polys(d["water"]),
                              lines([corr(P) for P in map(conv, d["streams"]) if near(P)], 3.0))
        layers.append((WATER, water))
        layers.append((PLAZA, polys([[q] for q in d["plaza"]])))
        layers.append((PARKING, polys([[q["p"]] for q in d["parking"]])))
        roads = [(r["k"], bool(r.get("b")), corr(P)) for r in d["roads"] for P in [conv(r["p"])] if near(P)]

        def stroke(kind, casing):
            ls = [P for k, b, P in roads if k == kind and not b]
            return (ROADS[kind][1 if casing else 0], lines(ls, ROAD_W[kind] + (0.9 if casing else 0.0)))

        layers += [stroke("D", True), stroke("D", False)]
        for kind, col, w in PATHS:
            layers.append((col, lines([P for k, b, P in roads if k == kind], w)))
        order = ["V", "R", "T", "S", "P"]
        layers += [stroke(k, True) for k in order] + [stroke(k, False) for k in order]
        layers.append((RAIL[0], lines([corr(P) for P in map(conv, d["rail"]) if near(P)], RAIL[1])))
        pads = []
        for pk in d["parks"]:
            st = pk.get("st")
            if not st or not (int(pk.get("m") or 1) & 1) or pk.get("k") in ("sp_pub", "sp_priv"):
                continue
            S = np.asarray(st, float).reshape(-1, 3)
            xy, an = corr(conv(S[:, :2].ravel())), S[:, 2] / 1000.0
            for (sx, sy), a in zip(xy, an):
                u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                c = np.array([sx, sy])
                pads.append(Polygon([c - 2.65 * u + 1.3 * v, c + 2.65 * u + 1.3 * v,
                                     c + 2.65 * u - 1.3 * v, c - 2.65 * u - 1.3 * v]))
        layers.append((STALL, shapely.unary_union(pads) if pads else Polygon()))
        log(f"  {len(layers)} layers, {len(pads)} parking stalls")

        bg = BG
        if args.simple:
            layers = [(simple_colour(c), g) for c, g in layers]
            bg = simple_colour(BG)

        # disjoint pieces: an upper layer cuts all lower ones; same colours merged
        covered, vis = Polygon(), {}
        for col, g in reversed(layers):
            g = shapely.intersection(g, ground_area).simplify(args.simplify)
            if g.is_empty:
                continue
            piece = g.difference(covered)
            covered = shapely.union(covered, g)
            vis[col] = shapely.union(vis[col], piece) if col in vis else piece
        vis[bg] = shapely.union(vis[bg], ground_area.difference(covered)) if bg in vis else ground_area.difference(covered)

    # cut into the ground triangles, triangulate, lift onto the triangle planes
    log("cutting into the ground triangles")
    Vt = V[top]
    A = np.c_[Vt[:, :, :2], np.ones((len(top), 3, 1))]
    plane = np.linalg.solve(A, Vt[:, :, 2:3])[..., 0]  # z = a x + b y + c per ground triangle
    tree = shapely.STRtree(tri_poly)
    out = {}
    for col, g in vis.items():
        parts = shapely.get_parts(g)
        parts = parts[shapely.area(parts) >= args.min_area]
        if not len(parts):
            continue
        ip, it = tree.query(parts, predicate="intersects")
        pieces = shapely.intersection(parts[ip], tri_poly[it], grid_size=1e-3)
        keep = shapely.area(pieces) >= 1e-4
        pieces, it = pieces[keep], it[keep]
        tris = shapely.constrained_delaunay_triangles(pieces)
        T, owner = [], []
        for k, gc in enumerate(tris):
            sub = shapely.get_parts(gc)
            if len(sub):
                c = shapely.get_coordinates(shapely.get_exterior_ring(sub)).reshape(len(sub), 4, 2)[:, :3]
                T.append(c)
                owner.append(np.full(len(sub), it[k]))
        if not T:
            continue
        T, owner = np.concatenate(T), np.concatenate(owner)
        z = (plane[owner, None, 0] * T[..., 0] + plane[owner, None, 1] * T[..., 1] + plane[owner, None, 2])
        out[col] = np.concatenate([T, z[..., None]], axis=2)
    out[BANK] = V[skirt]
    log("  " + ", ".join(f"{c}: {len(t)}" for c, t in out.items()))

    # one OBJ, one material per colour, flat normals of the ground triangles
    mtl = os.path.splitext(args.out)[0] + ".mtl"
    names = {col: f"c_{col[1:]}" for col in out}
    with open(mtl, "w") as f:
        f.write("# generated by generate_ground_colour.py (Science Park II simulator ground colours)\n")
        for col, name in names.items():
            r, g_, b = rgb(col, 1.0 if col in EXACT else args.shade)
            f.write(f"newmtl {name}\nKa {r:.3f} {g_:.3f} {b:.3f}\nKd {r:.3f} {g_:.3f} {b:.3f}\n"
                    "Ks 0.02 0.02 0.02\nNs 4\nd 1\nillum 2\n\n")
    pts = np.concatenate([t.reshape(-1, 3) for t in out.values()])
    key = np.round(pts * 1000).astype(np.int64)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Vo = pts[first]
    total = 0
    with open(args.out, "w") as f:
        f.write("# campus_gyor_ground coloured surface, generated by generate_ground_colour.py (map frame, metres)\n")
        f.write(f"mtllib {os.path.basename(mtl)}\no ground_colour\n")
        f.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in Vo))
        Fs, Ns = [], []
        off = 0
        for col, t in out.items():
            Fi = inv[off:off + 3 * len(t)].reshape(-1, 3)
            off += 3 * len(t)
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            if col != BANK:  # surface: upward, counter-clockwise
                flip = n[:, 2] < 0
                Fi[flip] = Fi[flip][:, [0, 2, 1]]
                n[flip] *= -1
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            Fs.append((col, Fi))
            Ns.append(n)
        N = np.concatenate(Ns)
        f.write("".join(f"vn {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in N))
        ni = 1
        for col, Fi in Fs:
            f.write(f"usemtl {names[col]}\n")
            f.write("".join(f"f {a}//{ni + k} {b}//{ni + k} {c}//{ni + k}\n"
                            for k, (a, b, c) in enumerate(Fi + 1)))
            ni += len(Fi)
            total += len(Fi)
    log(f"wrote {args.out} ({len(Vo)} vertices, {total} triangles, {len(names)} colours, "
        f"{os.path.getsize(args.out) / 1e6:.1f} MB)")

    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        fig, ax = plt.subplots(figsize=(14, 14))
        for col, t in out.items():
            if col != BANK:
                ax.add_collection(PolyCollection(t[..., :2], facecolors=rgb(col, 1.0 if col in EXACT else args.shade), edgecolors="none"))
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        fig.savefig(args.preview, dpi=110, bbox_inches="tight")
        log(f"preview {args.preview}")


if __name__ == "__main__":
    main()
