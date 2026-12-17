"""The Reactivity page's round-bottom flask, modelled and rendered in Blender (5.x):

    blender -b -P flask.py -- out.png [samples] [width]

The picture is the page's own 1000 x 1100 box seen straight on: the bulb's centre at (500, 700), radius 330,
the neck 144 wide, so the sphere the page draws inside the bulb needs no other numbers. Glass on a clear
background (the page is dark; the glass carries its own light). Also saves flask.blend and flask.glb beside it.
"""
import math
import sys

import bmesh
import bpy

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = args[0] if args else "flask.png"
samples = int(args[1]) if len(args) > 1 else 256
width = int(args[2]) if len(args) > 2 else 2000

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ---- the outline, turned about the axis. Units: 100 px of the page's box; z up from the box's bottom edge.
R, CZ, NECK, TOP = 3.30, 4.00, 0.72, 10.58      # bulb radius and centre height, neck radius, the lip's height
pts = []
join = math.degrees(math.asin(1.25 / R))       # where the bulb gives way to the shoulder
for k in range(0, 49):                          # the bulb, from its lowest point up
    a = math.radians(-90 + (180 - join) * k / 48)
    pts.append((R * math.cos(a), CZ + R * math.sin(a)))
x0, z0 = pts[-1]
z1 = CZ + math.sqrt(R * R - NECK * NECK) + 0.55      # the shoulder: a smooth turn from bulb to neck
for k in range(1, 13):
    t = k / 12
    pts.append(((1 - t) ** 2 * x0 + 2 * t * (1 - t) * NECK + t * t * NECK, (1 - t) ** 2 * z0 + 2 * t * (1 - t) * (z0 + 0.42) + t * t * z1))
pts.append((NECK, TOP - 0.22))
for k in range(1, 9):                           # the lip, rolled outward
    a = math.radians(180 - 180 * k / 8)
    pts.append((NECK + 0.11 + 0.11 * math.cos(a), TOP - 0.22 + 0.16 * math.sin(a) + 0.0))

mesh = bpy.data.meshes.new("flask")
bm = bmesh.new()
verts = [bm.verts.new((x, 0, z)) for x, z in pts]
edges = [bm.edges.new((verts[k], verts[k + 1])) for k in range(len(verts) - 1)]
bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=128, use_duplicate=False)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(mesh)
bm.free()
flask = bpy.data.objects.new("flask", mesh)
scene.collection.objects.link(flask)
for p in mesh.polygons:
    p.use_smooth = True
wall = flask.modifiers.new("wall", "SOLIDIFY")
wall.thickness, wall.offset = 0.07, -1
smooth = flask.modifiers.new("smooth", "SUBSURF")
smooth.levels = smooth.render_levels = 2

glass = bpy.data.materials.new("glass")
glass.use_nodes = True
nt = glass.node_tree
nt.nodes.clear()
g = nt.nodes.new("ShaderNodeBsdfGlass")
g.inputs["Color"].default_value = (0.86, 0.94, 1.0, 1)
g.inputs["Roughness"].default_value = 0.02
g.inputs["IOR"].default_value = 1.47
o = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(g.outputs[0], o.inputs["Surface"])
mesh.materials.append(glass)

# ---- light: glass shows only what it reflects, so the room is a few soft panels (none seen by the camera itself)
def panel(name, loc, rot, size, power, color=(1, 1, 1)):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", size[0], size[1], power, color
    ob = bpy.data.objects.new(name, d)
    ob.location, ob.rotation_euler = loc, [math.radians(a) for a in rot]
    ob.visible_camera = False
    scene.collection.objects.link(ob)

panel("key", (-6, -12, 8), (70, 0, -27), (0.9, 9), 5200, (0.92, 0.97, 1))      # one long highlight down the left
panel("rim-left", (-14, 6, 5), (90, 0, -113), (3, 16), 9000, (0.6, 0.8, 1))     # the outline, lit from behind
panel("rim-right", (14, 6, 5), (90, 0, 113), (3, 16), 9000, (0.6, 0.8, 1))

world = bpy.data.worlds.new("room")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.12, 0.22, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
scene.world = world

cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 11.0
co = bpy.data.objects.new("cam", cam)
co.location, co.rotation_euler = (0, -30, 5.5), (math.radians(90), 0, 0)
scene.collection.objects.link(co)
scene.camera = co

scene.render.engine = "CYCLES"
scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.cycles.max_bounces = scene.cycles.transmission_bounces = scene.cycles.glossy_bounces = 16
scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
scene.render.film_transparent = True
scene.cycles.film_transparent_glass = True
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = width, round(width * 1.1), 100
scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
scene.view_settings.view_transform = "Standard"
scene.render.threads_mode, scene.render.threads = "FIXED", 6
try:      # a graphics card when there is one
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                break
        except Exception:
            continue
except Exception:
    pass
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
# the middle of the bulb is where the page shows the molecules: the glass thins out there, and keeps its edge
import numpy as np

img = bpy.data.images.load(out)
w, h = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
yy, xx = np.mgrid[0:h, 0:w]
r = np.hypot(xx - 0.5 * w, yy - CZ / 11.0 * h) / (R / 10.0 * w)      # 0 at the bulb's centre, 1 at its wall
t = np.clip((r - 0.62) / (0.93 - 0.62), 0, 1)
px[..., 3] *= 0.12 + 0.88 * t * t * (3 - 2 * t)
img.pixels[:] = px.ravel()
img.filepath_raw, img.file_format = out, "PNG"
img.save()
stem = out.rsplit(".", 1)[0]
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(stem + ".blend"))
try:
    bpy.ops.export_scene.gltf(filepath=stem + ".glb", export_apply=True, use_selection=False)
except Exception as e:
    print("no glb:", e)
