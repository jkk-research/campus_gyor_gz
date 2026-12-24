"""Fewer triangles for the Nissan Leaf mesh (needs Blender; the .mtl stays as it is).

Nearly all triangles are in the sensor mounts, the roof rack, the trim and the GPS
antennas; bodywork, windows, lamps and wheels keep their mesh.

  blender -b --python simplify_leaf.py -- in.obj out.obj
"""
import sys

import bpy
import numpy as np

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
RATIO = {"09___alu": 0.06, "03___muanyag": 0.2, "15___gps_antenna": 0.08}
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=src, forward_axis="Y", up_axis="Z")
groups, n0 = {}, 0
for o in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
for o in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode="OBJECT")
    n0 += sum(len(p.vertices) - 2 for p in o.data.polygons)
    used = o.data.materials[o.data.polygons[0].material_index].name
    if used in RATIO:
        m = o.modifiers.new("d", "DECIMATE")
        m.ratio, m.use_collapse_triangulate = RATIO[used], True
    o.data = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear()
    d = o.data
    d.calc_loop_triangles()
    P = np.array([o.matrix_world @ v.co for v in d.vertices])
    cn = [tuple(round(c, 2) + 0.0 for c in n.vector) for n in d.corner_normals]
    for t in d.loop_triangles:
        groups.setdefault(d.materials[t.material_index].name, []).append(
            [(tuple(np.round(P[d.loops[i].vertex_index], 4) + 0.0), cn[i]) for i in t.loops])
v, vn, body = {}, {}, []
for name in groups:
    body.append(f"usemtl {name}\n")
    for t in groups[name]:
        body.append("f " + " ".join(f"{v.setdefault(p, len(v) + 1)}//{vn.setdefault(n, len(vn) + 1)}" for p, n in t) + "\n")
mtl = [x for x in open(src, errors="replace") if x.startswith("mtllib")][0]
with open(dst, "w") as f:
    f.write("# Nissan Leaf, simplified by simplify_leaf.py\n" + mtl + "o leaf\n")
    f.write("".join("v %g %g %g\n" % p for p in v) + "".join("vn %g %g %g\n" % n for n in vn) + "".join(body))
print("LEAF", n0, "->", sum(map(len, groups.values())), "triangles")
