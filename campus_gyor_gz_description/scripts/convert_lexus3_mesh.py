#!/usr/bin/env python3
"""Lexus visual of the Gazebo model from jkk-research/lexus3_vehicle_launch (Apache-2.0).

Source: lexus3_vehicle_description/mesh/lexus.dae (one textured mesh of 144 k
triangles, Y up) with lexus.jpg, placed by urdf/vehicle.xacro at
xyz (wheel_base / 2, 0, 0), rpy (pi/2, 0, pi) relative to lexus3/base_link
(on the ground below the rear axle). Gazebo Fortress (ogre2) cannot load the
DAE itself (it aborts on the mesh import), and image textures lose their
mipmaps under ogre2 / Mesa here (a textured mesh turns black a few metres
from the camera), so the car is converted:

  1. texture colours -> a small palette: k-means on the (median filtered)
     texture, seeded with the car's colours (body, glass, tyre, rim, tail
     light, headlight, logo); every triangle takes the palette colour at its
     UV centroid;
  2. the welded mesh is simplified as a whole (fast_simplification, quadric
     decimation, --triangles), each new triangle takes the colour of the
     nearest original triangle;
  3. one OBJ + MTL, one material per colour (matte, the glass slightly glossy).

Writes models/lexus/meshes/lexus3.{obj,mtl}.
"""

import argparse
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

# seeds of the palette (texture colours of lexus.jpg); the k-means centres classify
# the texture, the materials get these clean colours (body: --body)
SEEDS = {"body": (0.90, 0.90, 0.90), "glass": (0.17, 0.16, 0.17), "tyre": (0.20, 0.20, 0.20),
         "rim": (0.65, 0.65, 0.66), "trim": (0.42, 0.42, 0.43), "tail": (0.85, 0.08, 0.08),
         "head": (0.70, 0.90, 1.00), "logo": (0.10, 0.14, 0.30)}
# specular: matte like the rest of the world (buildings 0.05, ground 0.02); a stronger
# Ks makes the car glare under the ogre2 sun, only the glass keeps a little
KS = {"glass": 0.25}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", help="checkout of jkk-research/lexus3_vehicle_launch")
    p.add_argument("--out", default=os.path.join(models, "lexus", "meshes", "lexus3.obj"))
    p.add_argument("--triangles", type=int, default=50000, help="triangles after simplification")
    p.add_argument("--body", default="#d8d9da", help="body colour (the texture's near-white glares)")
    p.add_argument("--wheel-base", type=float, default=2.79)
    p.add_argument("--preview", default=None, help="side view PNG")
    args = p.parse_args()

    desc = os.path.join(args.repo, "lexus3_vehicle_description")
    root = ET.parse(os.path.join(desc, "mesh", "lexus.dae")).getroot()
    ns = {"c": re.match(r"\{.*\}", root.tag).group(0)[1:-1]}
    arrays = {a.get("id"): np.array(a.text.split(), float) for a in root.iter(f"{{{ns['c']}}}float_array")}
    pos = next(v for k, v in arrays.items() if "position" in k).reshape(-1, 3)
    uv = next(v for k, v in arrays.items() if "map" in k).reshape(-1, 2)
    tri = root.find(".//c:triangles", ns)
    offs = {i.get("semantic"): int(i.get("offset")) for i in tri.findall("c:input", ns)}
    idx = np.array(tri.find("c:p", ns).text.split(), int).reshape(-1, 3, max(offs.values()) + 1)
    vi, ti = idx[..., offs["VERTEX"]], idx[..., offs["TEXCOORD"]]
    img_name = root.find(".//c:image/c:init_from", ns).text
    im = Image.open(os.path.join(desc, "mesh", img_name)).convert("RGB").filter(ImageFilter.MedianFilter(5))
    img = np.asarray(im, float) / 255.0
    H, W = img.shape[:2]
    print(f"{len(vi)} triangles, texture {img_name} {W}x{H}")

    # xacro placement: R = Rz(pi) @ Rx(pi/2), then + (wheel_base / 2, 0, 0)
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    Rz = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], float)
    V = pos @ (Rz @ Rx).T + [args.wheel_base / 2, 0, 0]
    print("bounds", V.min(0).round(3), V.max(0).round(3))

    # 1. palette and colour label per original triangle (COLLADA v points up)
    names = list(SEEDS)
    pal, _ = kmeans2(img.reshape(-1, 3)[::7], np.array([SEEDS[n] for n in names]), minit="matrix", seed=1)
    c = uv[ti].mean(1) % 1.0
    col = img[np.clip(((1 - c[:, 1]) * H).astype(int), 0, H - 1), np.clip((c[:, 0] * W).astype(int), 0, W - 1)]
    lab = ((col[:, None, :] - pal[None]) ** 2).sum(-1).argmin(1)

    # 2. weld, simplify, transfer the labels
    import fast_simplification
    key = np.round(V * 1e4).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vw, Fw = V[first], inv.ravel()[vi]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    Fw, labw = Fw[ok], lab[ok]
    Ps, Fs = fast_simplification.simplify(Vw.astype(np.float32), Fw.astype(np.int32),
                                          target_reduction=max(0.0, 1 - args.triangles / len(Fw)))
    Ps = Ps.astype(float)
    _, near = cKDTree(Vw[Fw].mean(1)).query(Ps[Fs].mean(1))
    labs = labw[near]

    # 3. OBJ + MTL: per colour its own vertices, smooth normals within the colour
    body = np.array([int(args.body[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    mtl = os.path.splitext(args.out)[0] + ".mtl"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    nv = nt = 0
    used = [k for k in range(len(names)) if (labs == k).any()]
    with open(mtl, "w") as f:
        f.write("# lexus3 (jkk-research/lexus3_vehicle_launch, Apache-2.0), colours baked by convert_lexus3_mesh.py\n")
        for k in used:
            r, g, b = body if names[k] == "body" else SEEDS[names[k]]
            ks = KS.get(names[k], 0.06)
            f.write(f"newmtl {names[k]}\nKa {r:.3f} {g:.3f} {b:.3f}\nKd {r:.3f} {g:.3f} {b:.3f}\n"
                    f"Ks {ks:.2f} {ks:.2f} {ks:.2f}\nNs 10\nd 1\nillum 2\n\n")
    with open(args.out, "w") as f:
        f.write("# lexus3 body, lexus3 base_link frame (ground below the rear axle, x forward, z up)\n")
        f.write(f"mtllib {os.path.basename(mtl)}\no lexus3\n")
        for k in used:
            F = Fs[labs == k]
            uv_, Fl = np.unique(F, return_inverse=True)
            P, Fl = Ps[uv_], Fl.reshape(-1, 3)
            fn = np.cross(P[Fl[:, 1]] - P[Fl[:, 0]], P[Fl[:, 2]] - P[Fl[:, 0]])
            N = np.zeros_like(P)
            for j in range(3):
                np.add.at(N, Fl[:, j], fn)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            f.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in P))
            f.write("".join(f"vn {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in N))
            f.write(f"usemtl {names[k]}\n")
            f.write("".join(f"f {a}//{a} {b}//{b} {c_}//{c_}\n" for a, b, c_ in Fl + 1 + nv))
            nv += len(P)
            nt += len(F)
            print(f"  {names[k]:6s} {pal[k].round(2)} {len(F)} triangles")
    print(f"wrote {args.out}: {nv} vertices, {nt} triangles ({os.path.getsize(args.out) / 1e6:.1f} MB)")

    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        cols = np.array([body if n == "body" else SEEDS[n] for n in names])
        T = Ps[Fs]
        fig, axs = plt.subplots(2, 1, figsize=(12, 9))
        for ax, side in zip(axs, (-1, 1)):
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            vis = side * n[:, 1] > 0
            o = np.argsort(-side * T[vis][:, :, 1].mean(1))
            shade = 0.6 + 0.4 * np.abs(n[vis][o][:, 2] / np.maximum(np.linalg.norm(n[vis][o], axis=1), 1e-12))
            ax.add_collection(PolyCollection(T[vis][o][:, :, [0, 2]], facecolors=cols[labs[vis][o]] * shade[:, None],
                                             edgecolors="none"))
            ax.set_xlim(-1.2, 4.1); ax.set_ylim(-0.1, 1.8); ax.set_aspect("equal")
        fig.savefig(args.preview, dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()
