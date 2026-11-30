#!/usr/bin/env python3
"""Named hooks (empty poses) for the Gazebo entity tree, places of the Science Park II simulator.

A hook is a static model with one link and no visual or collision, so it
shows up in the entity tree (model campus_gyor_hooks, one nested model per
place: select it / "Move to") and gives a pose in the map frame, but sensors
do not see it. The places, by the simulator's names (data.js):

  Mobilis            - bld 1520 "Mobilis Interaktív kiállítási központ": centre of the placed building
  Kocka              - zone KOCKA "Kocka – Design Campus" (the simulator's point)
  Igazgatasi_epulet  - bld 4013 "Igazgatási épület": on the lanelet in front of it, i.e. the
                       centreline point of the lanelet nearest to the middle of its road side,
                       yaw along the lanelet
  Uveges             - bld 4025 "Üveges": centre of the placed building

Building centres come from fit_report.csv of generate_buildings.py (the placed
position), the simulator's points are projected to the map frame and corrected
by the displacement field; z is the ground height.

Writes models/campus_gyor_hooks/.
"""

import argparse
import csv
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage

from sp2_common import Displacement, load_sim_data, sim_to_map_affine

# name -> (kind, key[, probe]) ; probe: map point next to the building, on its road side
HOOKS = [
    ("Mobilis", "building", 1520),
    ("Kocka", "zone", "KOCKA"),
    ("Igazgatasi_epulet", "lanelet", 4013, (-133.0, -134.0)),
    ("Uveges", "building", 4025),
]


def lanelet_centrelines(osm):
    root = ET.parse(osm).getroot()
    nodes = {}
    for n in root.findall("node"):
        t = {k.get("k"): k.get("v") for k in n.findall("tag")}
        if "local_x" in t:
            nodes[n.get("id")] = (float(t["local_x"]), float(t["local_y"]))
    ways = {w.get("id"): [nodes[x.get("ref")] for x in w.findall("nd") if x.get("ref") in nodes]
            for w in root.findall("way")}

    def resample(P, n):
        P = np.asarray(P)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        u = np.linspace(0, s[-1], n)
        return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]

    out = []
    for rel in root.findall("relation"):
        t = {k.get("k"): k.get("v") for k in rel.findall("tag")}
        if t.get("type") != "lanelet" or t.get("subtype", "road") != "road":
            continue
        m = {x.get("role"): x.get("ref") for x in rel.findall("member")}
        L, R = ways.get(m.get("left")), ways.get(m.get("right"))
        if L and R and len(L) > 1 and len(R) > 1:
            n = max(len(L), len(R), 20)
            out.append((rel.get("id"), (resample(L, n) + resample(R, n)) / 2))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sim_data", help="Science Park II simulator data.js")
    p.add_argument("osm", help="lanelet2 map (.osm, local_x / local_y in the map frame)")
    p.add_argument("--fit-report", default=os.path.join(models, "campus_gyor_buildings", "fit_report.csv"))
    p.add_argument("--displacement", default=os.path.join(models, "campus_gyor_buildings", "sim_displacement.npz"))
    p.add_argument("--ground-grid", default=os.path.join(models, "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--out-dir", default=os.path.join(models, "campus_gyor_hooks"))
    args = p.parse_args()

    d = load_sim_data(args.sim_data)
    M = sim_to_map_affine(d["meta"])
    disp = Displacement.load(args.displacement)
    placed = {int(r["index"]): (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(args.fit_report))}
    zones = {z["id"]: z for z in d["zones"]}
    g = np.load(args.ground_grid)
    gz, x0, y0, res = g["z"], float(g["x0"]), float(g["y0"]), float(g["res"])
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(gz), return_indices=True)
    zf = gz[iy, ix]
    lanes = None

    hooks = []
    for name, kind, key, *rest in HOOKS:
        yaw = 0.0
        if kind == "building":
            x, y = placed[key]
            src = f"bld {key} {d['bld'][key].get('n')}"
        elif kind == "zone":
            q = np.c_[[[zones[key]["x"], zones[key]["y"]]], [1.0]] @ M
            x, y = (q + disp(q))[0]
            src = f"zone {key} {zones[key]['n']}"
        else:
            lanes = lanes or lanelet_centrelines(args.osm)
            probe = np.asarray(rest[0])
            best = min(((np.linalg.norm(C - probe, axis=1).min(), lid, C) for lid, C in lanes), key=lambda b: b[0])
            _, lid, C = best
            i = int(np.linalg.norm(C - probe, axis=1).argmin())
            a, b = C[max(i - 1, 0)], C[min(i + 1, len(C) - 1)]
            x, y = C[i]
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            src = f"lanelet {lid} in front of bld {key} {d['bld'][key].get('n')}"
        z = float(ndimage.map_coordinates(zf, [[(y - y0) / res - 0.5], [(x - x0) / res - 0.5]], order=1)[0])
        hooks.append((name, x, y, z, yaw))
        print(f"  {name:18s} {x:8.2f} {y:8.2f} {z:6.2f} yaw {math.degrees(yaw):7.1f}  ({src})")

    nested = "\n".join(f"""    <model name="{n}">
      <pose>{x:.2f} {y:.2f} {z:.2f} 0 0 {yaw:.4f}</pose>
      <link name="link"/>
    </model>""" for n, x, y, z, yaw in hooks)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- Generated by campus_gyor_gz_description/scripts/generate_hooks.py - do not edit by hand.
     Named hooks of the entity tree (Science Park II simulator places), map frame:
     static, no visual / collision, only a pose. -->
<sdf version="1.9">
  <model name="campus_gyor_hooks">
    <static>true</static>
{nested}
  </model>
</sdf>
""")
    with open(os.path.join(args.out_dir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>campus_gyor_hooks</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Named hook poses (Mobilis, Kocka, Igazgatasi_epulet, Uveges) for the entity tree.</description>
</model>
""")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
