"""Standalone Blender EEVEE renderer for headshots (front, 3/4, side) and full-body turnarounds.
Reads head_0.obj, body_trimmed.obj, hair_0.obj, brows_0.obj, skin_look.png, bumps.png, and recipe.json.
"""
import bpy, json, math, os, sys
from mathutils import Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
CHAR_OUT, RECIPE_PATH, STYLES_DIR = ARGS[:3]
RECIPE = json.load(open(RECIPE_PATH))
UNREAL = os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8")
MAPS = UNREAL + "/Engine/Plugins/MetaHuman/MetaHumanCharacter/Content/Optional/DCC/Defaults/Maps/"
BODY_SKIN_RGB = tuple(float(x) for x in os.environ.get("BODY_SKIN_RGB", "0.70,0.45,0.34").split(","))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def bring_obj(path, mat_fn):
    """Import an Unreal cm left-handed .obj into Blender metres right-handed (-Y forward, +Z up)."""
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    if not bpy.context.selected_objects:
        return None
    obj = bpy.context.selected_objects[0]
    for v in obj.data.vertices:
        v.co = Vector((v.co.x / 100.0, -v.co.y / 100.0, v.co.z / 100.0))
    obj.data.update()
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    if mat_fn is not None:
        for i, slot in enumerate(obj.material_slots):
            name = slot.material.name if slot.material else f"part_{i}"
            base = name.split(".")[0]
            obj.data.materials[i] = mat_fn(base)
    return obj


def new_mat(name, rough, colour=(.5, .5, .5), sss=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour[:3], 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Subsurface Weight"].default_value = sss
    b.inputs["Subsurface Radius"].default_value = (1, .35, .18)
    b.inputs["Subsurface Scale"].default_value = .005
    return m, m.node_tree, b


def pic(t, path, plain=False):
    n = t.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(path)
    n.image.colorspace_settings.name = "Non-Color" if plain else "sRGB"
    return n


def head_skin():
    m, t, b = new_mat("head_skin", .46, sss=.14)
    proj_path = os.path.join(CHAR_OUT, "skin_projected.png")
    use_stock = os.environ.get("USE_STOCK_SKIN", "0") == "1"
    skin_path = proj_path if (os.path.exists(proj_path) and not use_stock) else os.path.join(CHAR_OUT, "skin_look.png")
    t.links.new(pic(t, skin_path).outputs[0], b.inputs["Base Color"])
    g = pic(t, os.path.join(CHAR_OUT, "bumps.png"), True)
    s = t.nodes.new("ShaderNodeSeparateColor")
    f = t.nodes.new("ShaderNodeMath")
    f.operation = "SUBTRACT"
    f.inputs[0].default_value = 1
    c = t.nodes.new("ShaderNodeCombineColor")
    nm = t.nodes.new("ShaderNodeNormalMap")
    nm.inputs[0].default_value = .9
    t.links.new(g.outputs[0], s.inputs[0])
    t.links.new(s.outputs[0], c.inputs[0])
    t.links.new(s.outputs[1], f.inputs[1])
    t.links.new(f.outputs[0], c.inputs[1])
    t.links.new(s.outputs[2], c.inputs[2])
    t.links.new(c.outputs[0], nm.inputs[1])
    t.links.new(nm.outputs[0], b.inputs["Normal"])
    return m


def recipe_eye():
    ey = RECIPE["eyes"]
    lin = lambda rgb, scale=1.0: tuple((max(0.0, c) ** 2.2) * scale for c in rgb)
    threads = lin(ey["threads"], 0.45)
    ground = lin(ey["ground"], 0.55)
    collar = lin(ey["collar"], 0.45)
    white = lin(ey["white"], 0.85)
    limbus = tuple(c * 0.40 for c in ground)

    m, t, b = new_mat("eye", .04)
    uv = t.nodes.new("ShaderNodeTexCoord")
    d = t.nodes.new("ShaderNodeVectorMath")
    d.operation = "DISTANCE"
    d.inputs[1].default_value = (.5, .5, 0)
    t.links.new(uv.outputs["UV"], d.inputs[0])

    r = t.nodes.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.0, (.004, .004, .004, 1)
    e[1].position, e[1].color = 0.34, (*white, 1)
    for at, col in [
        (0.036, (.004, .004, .004, 1)),
        (0.044, (*collar, 1)),
        (0.072, (*threads, 1)),
        (0.112, (*ground, 1)),
        (0.136, (*limbus, 1)),
        (0.155, (*tuple(c * 0.86 for c in white), 1)),
    ]:
        q = e.new(at)
        q.color = col

    n = t.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 65
    mx = t.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.blend_type = "MULTIPLY"
    mx.inputs[0].default_value = .32
    t.links.new(d.outputs["Value"], r.inputs[0])
    t.links.new(uv.outputs["UV"], n.inputs["Vector"])
    t.links.new(r.outputs[0], mx.inputs[6])
    t.links.new(n.outputs[0], mx.inputs[7])
    t.links.new(mx.outputs[2], b.inputs["Base Color"])
    return m


def strands(name, path, colour, channel=0):
    m, t, b = new_mat(name, .42, colour)
    s = t.nodes.new("ShaderNodeSeparateColor")
    t.links.new(pic(t, path, True).outputs[0], s.inputs[0])
    t.links.new(s.outputs[channel], b.inputs["Alpha"])
    m.surface_render_method = "DITHERED"
    return m


def make_athletic_body_shader(top_z):
    """Fitted matte-charcoal athletic sleeveless tank + high-waisted black leggings matching editorial turnaround."""
    m = bpy.data.materials.new("body_outfit")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out = t.nodes.new("ShaderNodeOutputMaterial")
    bsdf = t.nodes.new("ShaderNodeBsdfPrincipled")
    t.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geo = t.nodes.new("ShaderNodeNewGeometry")
    sep = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    abs_x = t.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    t.links.new(sep.outputs["X"], abs_x.inputs[0])

    def step(sock, lo, hi):
        mr = t.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = lo
        mr.inputs["From Max"].default_value = hi
        t.links.new(sock, mr.inputs["Value"])
        return mr.outputs["Result"]

    def inv(sock):
        n = t.nodes.new("ShaderNodeMath"); n.operation = "SUBTRACT"; n.inputs[0].default_value = 1.0
        t.links.new(sock, n.inputs[1]); return n.outputs["Value"]

    def mul(a, b):
        n = t.nodes.new("ShaderNodeMath"); n.operation = "MULTIPLY"
        t.links.new(a, n.inputs[0]); t.links.new(b, n.inputs[1]); return n.outputs["Value"]

    def add_c(a, b):
        n = t.nodes.new("ShaderNodeMath"); n.operation = "ADD"; n.use_clamp = True
        t.links.new(a, n.inputs[0]); t.links.new(b, n.inputs[1]); return n.outputs["Value"]

    waist_z = top_z * 0.615
    is_male = RECIPE.get("body", {}).get("masculine/feminine", 0.0) < 0.0
    chest_z = top_z * (0.835 if is_male else 0.775)
    ankle_z = top_z * 0.048
    leg_x = 0.24 if is_male else 0.21
    top_x = 0.28 if is_male else 0.145

    leg_mask = mul(mul(step(sep.outputs["Z"], ankle_z - 0.004, ankle_z + 0.004), inv(step(sep.outputs["Z"], waist_z - 0.004, waist_z + 0.004))), inv(step(abs_x.outputs["Value"], leg_x, leg_x + 0.02)))
    if is_male:
        # Crewneck short-sleeve fitted athletic tee
        torso_part = mul(mul(step(sep.outputs["Z"], waist_z - 0.008, waist_z), inv(step(sep.outputs["Z"], chest_z - 0.004, chest_z + 0.004))), inv(step(abs_x.outputs["Value"], 0.22, 0.24)))
        sleeve_part = mul(mul(step(sep.outputs["Z"], top_z * 0.69, top_z * 0.70), inv(step(sep.outputs["Z"], chest_z, chest_z + 0.01))), inv(step(abs_x.outputs["Value"], top_x, top_x + 0.015)))
        tank_mask = add_c(torso_part, sleeve_part)
    else:
        tank_mask = mul(mul(step(sep.outputs["Z"], waist_z - 0.008, waist_z), inv(step(sep.outputs["Z"], chest_z - 0.004, chest_z + 0.004))), inv(step(abs_x.outputs["Value"], top_x, top_x + 0.015)))

    m1 = t.nodes.new("ShaderNodeMix"); m1.data_type = "RGBA"
    m1.inputs[6].default_value = (*BODY_SKIN_RGB, 1)
    m1.inputs[7].default_value = (0.075, 0.078, 0.085, 1)
    t.links.new(tank_mask, m1.inputs[0])

    m2 = t.nodes.new("ShaderNodeMix"); m2.data_type = "RGBA"
    m2.inputs[7].default_value = (0.022, 0.023, 0.026, 1)
    t.links.new(leg_mask, m2.inputs[0])
    t.links.new(m1.outputs[2], m2.inputs[6])
    t.links.new(m2.outputs[2], bsdf.inputs["Base Color"])

    cloth = add_c(tank_mask, leg_mask)
    rm = t.nodes.new("ShaderNodeMix"); rm.data_type = "FLOAT"
    rm.inputs[2].default_value = 0.46; rm.inputs[3].default_value = 0.86
    t.links.new(cloth, rm.inputs[0]); t.links.new(rm.outputs[0], bsdf.inputs["Roughness"])

    sm = t.nodes.new("ShaderNodeMix"); sm.data_type = "FLOAT"
    sm.inputs[2].default_value = 0.14; sm.inputs[3].default_value = 0.0
    t.links.new(cloth, sm.inputs[0]); t.links.new(sm.outputs[0], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Radius"].default_value = (1, .35, .18)
    bsdf.inputs["Subsurface Scale"].default_value = .005
    return m


E_ = recipe_eye()
TEETH = new_mat("teeth", .3, (.62, .56, .45))[0]
FLESH = new_mat("flesh", .35, (.55, .26, .22), .1)[0]
CLEAR = new_mat("clear", .1, alpha=0)[0]
LASH = strands("lash", MAPS + "eyelashes_color.png", (.04, .025, .018))
PARTS = {"part_0": head_skin(), "part_1": TEETH, "part_3": E_, "part_4": E_, "part_6": LASH, "part_8": FLESH}

head_obj = bring_obj(os.path.join(CHAR_OUT, "head_0.obj"), lambda n: PARTS.get(n, CLEAR))
top = max(v.co.z for v in head_obj.data.vertices)

auto_brow_path = os.path.join(CHAR_OUT, "auto_brow_rgb.json")
use_stock_skin = os.environ.get("USE_STOCK_SKIN", "0") == "1"
auto_brow_col = None
if not use_stock_skin and os.path.exists(auto_brow_path):
    try:
        auto_brow_col = json.load(open(auto_brow_path)).get("linear_rgb")
    except Exception:
        auto_brow_col = None

for kind in ("hair", "brows"):
    path = os.path.join(CHAR_OUT, f"{kind}_0.obj")
    if not os.path.exists(path):
        continue
    k = bring_obj(path, None)
    if k is None:
        continue
    k.data.materials.clear()
    col = auto_brow_col if (kind == "brows" and auto_brow_col) else RECIPE[kind]["colour"]
    k.data.materials.append(strands(kind, os.path.join(STYLES_DIR, RECIPE[kind]["style"], "attribute.png"), col))

body_path = os.path.join(CHAR_OUT, "body_trimmed.obj")
body_obj = None
if os.path.exists(body_path):
    outfit = make_athletic_body_shader(top)
    body_obj = bring_obj(body_path, lambda n: outfit)
    body_obj.data.materials.clear()
    body_obj.data.materials.append(outfit)

w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.11, .11, .12, 1)
sc.render.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = 32
sc.view_settings.view_transform = "AgX"


def clear_lights():
    for o in list(sc.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)


def add_lamp(mid, at, e, c, size):
    l = bpy.data.lights.new("l", "AREA")
    l.energy, l.color, l.size = e, c, size
    o = bpy.data.objects.new("l", l)
    o.location = mid + Vector(at)
    sc.collection.objects.link(o)
    o.rotation_euler = (-Vector(at)).to_track_quat("-Z", "Y").to_euler()


c = bpy.data.cameras.new("c")
cam = bpy.data.objects.new("c", c)
sc.collection.objects.link(cam)
sc.camera = cam

# 1. Headshots (bare shoulders & collarbones visible)
if body_obj:
    body_obj.hide_render = True
mid_h = Vector((0, -.03, top - .125))
clear_lights()
add_lamp(mid_h, (-.9, -1.2, .7), 20, (1, .95, .88), .6)
add_lamp(mid_h, (1.1, -.8, .2), 6, (.8, .88, 1), .9)
add_lamp(mid_h, (.4, 1.0, .8), 14, (1, .9, .8), .4)
sc.render.resolution_x, sc.render.resolution_y = 640, 800
c.lens = 85
for deg in (0, 38, 90):
    a = math.radians(deg)
    v = Vector((math.sin(a), -math.cos(a), .03))
    cam.location = mid_h + v
    cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(CHAR_OUT, f"hs_{deg}.png")
    bpy.ops.render.render(write_still=True)

# 2. Full body (if body mesh exists)
if body_obj:
    body_obj.hide_render = False
    bot = min(v.co.z for v in body_obj.data.vertices)
    mid_b = Vector((0, 0.0, (top + bot) * 0.5 + 0.03))
    clear_lights()
    add_lamp(mid_b, (-1.8, -2.8, 1.4), 130, (1, .96, .90), 1.6)
    add_lamp(mid_b, (2.2, -1.8, 0.4), 45, (.82, .89, 1), 2.0)
    add_lamp(mid_b, (0.6, 2.5, 1.6), 95, (1, .92, .84), 1.2)
    sc.render.resolution_x, sc.render.resolution_y = 720, 1280
    c.lens = 70
    for deg in (0, 35, 90):
        a = math.radians(deg)
        dist = 4.55
        v = Vector((math.sin(a) * dist, -math.cos(a) * dist, 0.05))
        cam.location = mid_b + v
        cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(CHAR_OUT, f"fb_{deg}.png")
        bpy.ops.render.render(write_still=True)

print("RENDER_DONE")
