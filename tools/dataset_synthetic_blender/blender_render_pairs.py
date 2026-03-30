# SPDX-License-Identifier: MIT
# Run with: blender --background --python blender_render_pairs.py
# Writes RGB PNG + OpenEXR depth (single channel) into ./synthetic_blender_out/
# Convert EXR to 16-bit depth PNG + meta with:
#   python tools/dataset_synthetic_blender/exr_depth_to_png.py synthetic_blender_out/frame_0000
#
# Requires Blender 3.6+. Compositor: Blender 4.2+ / 5.x uses scene.compositing_node_group +
# scene.render.use_compositing; create bpy.data.node_groups.new(..., "CompositorNodeTree") if None.
# File Output: Blender 5.1+ uses directory, file_name, file_output_items (no base_path); per-item EXR for Z.

import math
import os
from pathlib import Path

import bpy
from mathutils import Euler

OUT = Path(os.environ.get("BLENDER_SYNTH_OUT", "synthetic_blender_out"))
OUT.mkdir(parents=True, exist_ok=True)

# Reset scene
bpy.ops.wm.read_factory_settings(use_empty=True)

scene = bpy.context.scene
# Cycles works across Blender 3.x/4.x; reduce samples for quick synthetic exports.
scene.render.engine = "CYCLES"
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.render.resolution_x = 1024
scene.render.resolution_y = 1024
scene.render.film_transparent = False

# World
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wn.clear()
bg = wn.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1.0)
bg.inputs["Strength"].default_value = 0.6
outw = wn.new("ShaderNodeOutputWorld")
world.node_tree.links.new(bg.outputs["Background"], outw.inputs["Surface"])

# Objects
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
bpy.ops.mesh.primitive_cube_add(size=1.2, location=(1.5, 2.0, 0.6))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(-2.0, 1.0, 0.7))
bpy.ops.mesh.primitive_cone_add(radius1=0.5, depth=1.4, location=(0.5, -2.5, 0.7))

# Camera
bpy.ops.object.camera_add(location=(5.5, -7.0, 3.2))
cam_ob = bpy.context.object
cam_ob.rotation_euler = Euler((math.radians(68), 0, math.radians(38)), "XYZ")
scene.camera = cam_ob
cam = cam_ob.data
cam.lens = 35
cam.clip_start = 0.1
cam.clip_end = 120.0

# Light
bpy.ops.object.light_add(type="SUN", location=(4, -3, 10))
sun = bpy.context.object
sun.data.energy = 3.0
sun.rotation_euler = Euler((math.radians(55), math.radians(-20), 0), "XYZ")

# Passes + compositor for depth EXR
vl = bpy.context.view_layer
vl.use_pass_z = True

tree = None
if hasattr(scene, "compositing_node_group"):
    scene.render.use_compositing = True
    tree = scene.compositing_node_group
    # Blender 5.x: compositing_node_group can be None until a CompositorNodeTree is created and assigned.
    if tree is None:
        ng_name = "ImageToLidar_Compositing"
        existing = bpy.data.node_groups.get(ng_name)
        if existing and existing.bl_idname == "CompositorNodeTree":
            tree = existing
        else:
            tree = bpy.data.node_groups.new(ng_name, "CompositorNodeTree")
        scene.compositing_node_group = tree
elif hasattr(scene, "node_tree"):
    scene.use_nodes = True
    tree = scene.node_tree
else:
    raise RuntimeError("Compositor node tree not available (unsupported Blender build).")

if tree is None:
    raise RuntimeError("Compositor node tree is None after setup.")

tree.nodes.clear()
links = tree.links
rl = tree.nodes.new("CompositorNodeRLayers")
fo = tree.nodes.new("CompositorNodeOutputFile")

stem = "frame_0000"
out_dir = OUT.resolve()
# Blender 5.x: directory + file_name + file_output_items (no base_path / file_slots).
if hasattr(fo, "base_path"):
    fo.base_path = str(out_dir)
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.file_slots.clear()
    fo.file_slots.new("depth")
    depth_in = fo.inputs[-1]
else:
    fo.directory = str(out_dir) + (os.sep if not str(out_dir).endswith(("/", "\\")) else "")
    fo.file_name = stem
    # Blender 5.1: node-level format is restricted (e.g. OPEN_EXR_MULTILAYER); set per-item EXR for Z.
    fo.file_output_items.clear()
    _item = fo.file_output_items.new("FLOAT", "depth")
    _item.override_node_format = True
    _item.format.file_format = "OPEN_EXR"
    _item.format.color_depth = "32"
    try:
        depth_in = fo.inputs["depth"]
    except (KeyError, TypeError, ValueError):
        depth_in = fo.inputs[len(fo.inputs) - 1]
links.new(rl.outputs["Depth"], depth_in)
scene.render.filepath = str((OUT / f"{stem}_rgb").resolve())
bpy.ops.render.render(write_still=True)

print(f"Wrote {OUT / (stem + '_rgb.png')} and depth EXR slot {stem}XXXX")
