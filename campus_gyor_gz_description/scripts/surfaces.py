#!/usr/bin/env python3
"""The last step after the generators: fewer materials, and what a lidar sees of the surfaces.

Gazebo draws every material on its own, and for each of the four pictures of a lidar it exchanges all of them twice; the
houses alone had 252 shades. Colours that hardly differ are joined (JOIN: largest difference in CIELAB): all take the
colour and the name of the one with the largest area. The shapes stay as they are.

How much light a surface sends back (<laser_retro>) belongs to a whole visual. The sheeting of the road signs, which
sends it all back, gets a mesh of its own for this (APART).

Run it again after a generator or after correct_heights.py; what is done already stays as it is.
"""
import argparse
import os
import re

import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
# only where many are won: campus_gyor_web tells the surfaces apart by the names of their materials. The second entry:
# colours of the windows, which are joined among themselves only
JOIN = {"campus_gyor_buildings/meshes/buildings.obj":
        (9, ["c_44505d", "c_33383f", "c_4a5560", "c_4b5f74", "c_474e5c", "c_565a60", "c_59636d", "c_5f93a8", "c_2f3338", "c_2c343c"]),
        "campus_gyor_slide_park/meshes/slide_park.obj": (9, [])}
APART = {"campus_gyor_gates_signs/meshes/gates_signs.obj": ("sheeting", ["white", "red", "blue"])}
# [%] of the light of a lidar (865 nm) that comes back, at most 2000 (reflectors). 500 + x: houses, some rays are lost
# in their windows and gaps, the others come back from there as well (frames, blinds, rooms). 1000 + x: leaves
# (sensor_bridge.cpp). Measured with the lidars of the Lexus on the campus. What is missing here has 25; every entry
# costs time in every scan. The bodies of the traffic get theirs from their colour (application.launch.py)
SHEETING, CAR, GLASS = 2000, 25, 0.03          # glass: the least Gazebo knows but for 0
RETRO = {"campus_gyor_ground": {"visual": 22}, "campus_gyor_ground_reference": {"visual": 22}, "campus_gyor_river": {"visual": 1},
         "campus_gyor_road": {"asphalt": 15, "parking": 18, "white": 60}, "campus_gyor_sidewalks": {"visual": 18},
         "campus_gyor_buildings": {"buildings": 532}, "campus_gyor_detailed_buildings": {"visual": 532},
         "campus_gyor_gates_signs": {"sheeting": SHEETING}, "campus_gyor_trees": {"crowns": 1008},
         "traffic_sedan": {"body": CAR, "glass": GLASS}, "traffic_wagon": {"body": CAR, "glass": GLASS},
         "leaf": {"body": CAR}, "lexus": {"body": CAR}}
DONE = "materials by surfaces.py"


def lab(rgb):
    c = np.asarray(rgb, float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / [0.95047, 1, 1.08883]
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def joined(names, colours, areas, limit):
    """{name: name of the colour it gets}: from the largest area down, each takes what lies within limit and is still free."""
    own, new = lab(colours), {}
    for i in np.argsort(-areas):
        if names[i] not in new:
            for j in np.flatnonzero(np.linalg.norm(own - own[i], axis=1) <= limit):
                new.setdefault(names[j], names[i])
    return new


def read(path):
    """Comments, corners, normals, {material: faces} of an OBJ file, all of them lines."""
    head, v, vn, faces, now = [], [], [], {}, None
    for line in open(path):
        kind = line.split(maxsplit=1)[0] if line.strip() else ""
        if kind == "usemtl":
            now = line.split()[1]
        elif kind == "f":
            faces.setdefault(now, []).append(line.split()[1:])
        elif kind in ("v", "vn"):
            (v if kind == "v" else vn).append(line)
        elif kind == "#":
            head.append(line)
    return head, v, vn, faces


def materials(path):
    out = {}
    for block in open(path).read().split("newmtl ")[1:]:
        name, *lines = block.strip().split("\n")
        out[name.strip()] = lines
    return out


def write(path, head, v, vn, faces, mtl):
    """OBJ and MTL with the materials of faces and the corners they need."""
    used, normals, body = {}, {}, []
    for name, lines in faces.items():
        body.append(f"usemtl {name}\n")
        for corners in lines:
            pairs = [c.split("//") for c in corners]
            body.append("f " + " ".join(f"{used.setdefault(a, len(used) + 1)}//{normals.setdefault(b, len(normals) + 1)}" for a, b in pairs) + "\n")
    base = os.path.splitext(path)[0]
    name = os.path.basename(base)
    with open(path, "w") as f:
        f.write("".join(head) + f"mtllib {name}.mtl\no {name}\n")
        f.write("".join(v[int(i) - 1] for i in used) + "".join(vn[int(i) - 1] for i in normals) + "".join(body))
    with open(base + ".mtl", "w") as f:
        f.write("\n".join(f"newmtl {name}\n" + "\n".join(mtl[name]) + "\n" for name in faces))


def fewer(faces, v, mtl, limit):
    """The faces with similar colours joined."""
    points, area, out = np.array([x.split()[1:4] for x in v], float), [], {}
    for lines in faces.values():
        a, b, c = np.moveaxis(points[[[int(q.split("/")[0]) - 1 for q in corners[:3]] for corners in lines]], 1, 0)
        area.append(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    colours = [[float(x) for x in next(x for x in mtl[k] if x.startswith("Kd")).split()[1:4]] for k in faces]
    for old, new in joined(list(faces), np.array(colours), np.array(area), limit).items():
        out.setdefault(new, []).extend(faces[old])
    return out


def mesh(folder, name):
    path = os.path.join(folder, name)
    head, v, vn, faces = read(path)
    if any(DONE in x for x in head):
        return
    mtl, before = materials(os.path.splitext(path)[0] + ".mtl"), len(faces)
    head = [head[0].rstrip() + f"; {DONE}\n", *head[1:]]
    if name in JOIN:
        limit, windows = JOIN[name]
        faces = {k: q for own in (True, False) for some in [{k: q for k, q in faces.items() if (k in windows) == own}] if some
                 for k, q in fewer(some, v, mtl, limit).items()}
    if name in APART:
        part, names = APART[name]
        write(os.path.join(os.path.dirname(path), part + ".obj"), head, v, vn, {k: faces.pop(k) for k in names if k in faces}, mtl)
    write(path, head, v, vn, faces, mtl)
    print(f"  {name}: {before} materials -> {len(faces)}")


def reflect(folder, model):
    path = os.path.join(folder, model, "model.sdf")
    text = re.sub(r"<laser_retro>.*?</laser_retro>", "", open(path).read())
    for name, value in RETRO[model].items():
        if f'<visual name="{name}">' not in text:            # a mesh taken apart: after the first visual
            new = f'<visual name="{name}"><geometry><mesh><uri>model://{model}/meshes/{name}.obj</uri></mesh></geometry></visual>'
            text = re.sub(r"([ \t]*)(<visual .*?</visual>)", rf"\1\2\n\1{new}", text, count=1, flags=re.S)
        text = text.replace(f'<visual name="{name}">', f'<visual name="{name}"><laser_retro>{value:g}</laser_retro>')
    with open(path, "w") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=MODELS)
    folder = p.parse_args().models
    for name in sorted({*JOIN, *APART}):
        mesh(folder, name)
    for model in RETRO:
        reflect(folder, model)


if __name__ == "__main__":
    main()
