"""Blender(-b) 안에서 도는 쪽: 지형을 진짜 3D(햇빛·그림자·물 반사)로 그린다. mapsim/blender.py 가 표준 입력으로 한 줄에 한 장씩 시킨다.
카메라는 직교(orthographic)로 눕혀서 paint.project 와 똑같은 자리에 그려지게 한다 → 이름표·자막 코드는 그대로."""
import json, math, sys

import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]; D = a[0]; H, W, OW, OH = map(int, a[1:5]); TILT, EXAG = float(a[5]), float(a[6]); P = json.loads(a[7]); G = P.get
PHI = math.acos(TILT); ZK = EXAG / math.sin(PHI); h, w = H // 2, W // 2
say = lambda s: (sys.stdout.write("@@" + s + "\n"), sys.stdout.flush())
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene

xs, ys = np.meshgrid(np.arange(w, dtype=np.float32) * 2, -np.arange(h, dtype=np.float32) * 2); co = np.stack([xs, ys, np.zeros_like(xs)], -1).reshape(-1, 3).astype(np.float32).ravel()
i = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None]).ravel(); q = np.stack([i, i + w, i + w + 1, i + 1], 1).astype(np.int32)
me = bpy.data.meshes.new("land"); me.vertices.add(h * w); me.vertices.foreach_set("co", co); me.loops.add(q.size); me.loops.foreach_set("vertex_index", q.ravel()); me.polygons.add(len(q))
me.polygons.foreach_set("loop_start", np.arange(len(q), dtype=np.int32) * 4); me.polygons.foreach_set("loop_total", np.full(len(q), 4, np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(q), bool)); me.update()
sc.collection.objects.link(bpy.data.objects.new("land", me)); del q, i, xs, ys

img = bpy.data.images.new("col", W, H, alpha=True); img.alpha_mode = "CHANNEL_PACKED"
m = bpy.data.materials.new("land"); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; bs = next(n for n in N if n.type == "BSDF_PRINCIPLED")
def node(t, **k):
    n = N.new(t)
    for a_, v in k.items(): setattr(n, a_, v)
    return n
tex = node("ShaderNodeTexImage", image=img, extension="EXTEND"); geo = node("ShaderNodeNewGeometry"); sep = node("ShaderNodeSeparateXYZ"); mp = node("ShaderNodeMapping", vector_type="POINT")
mp.inputs["Scale"].default_value = (1 / W, 1 / H, 1); mp.inputs["Location"].default_value = (.5 / W, 1 - .5 / H, 0); L.new(geo.outputs["Position"], sep.inputs[0]); L.new(geo.outputs["Position"], mp.inputs[0]); L.new(mp.outputs[0], tex.inputs[0])
hs = node("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = G("sat", 1.15); hs.inputs["Value"].default_value = G("val", .9); L.new(tex.outputs["Color"], hs.inputs["Color"]); L.new(hs.outputs[0], bs.inputs["Base Color"])
em = node("ShaderNodeMath", operation="MULTIPLY"); em.inputs[1].default_value = G("glow", 3.); L.new(tex.outputs["Alpha"], em.inputs[0]); L.new(tex.outputs["Color"], bs.inputs["Emission Color"]); L.new(em.outputs[0], bs.inputs["Emission Strength"])
lvl = node("ShaderNodeValue"); wat = node("ShaderNodeMath", operation="LESS_THAN"); L.new(sep.outputs["Z"], wat.inputs[0]); L.new(lvl.outputs[0], wat.inputs[1])       # 물 = 수면 높이에 있는 면
ro = node("ShaderNodeMapRange"); ro.inputs[3].default_value = .92; ro.inputs[4].default_value = G("wet", .22); L.new(wat.outputs[0], ro.inputs[0]); L.new(ro.outputs[0], bs.inputs["Roughness"])
tm = node("ShaderNodeValue"); nz = node("ShaderNodeTexNoise", noise_dimensions="4D"); nz.inputs["Scale"].default_value = G("ripple", .22); nz.inputs["Detail"].default_value = 4.; L.new(geo.outputs["Position"], nz.inputs["Vector"]); L.new(tm.outputs[0], nz.inputs["W"])
st = node("ShaderNodeMath", operation="MULTIPLY"); st.inputs[1].default_value = G("wave", .35); L.new(wat.outputs[0], st.inputs[0]); bp = node("ShaderNodeBump"); bp.inputs["Distance"].default_value = 1.; L.new(st.outputs[0], bp.inputs["Strength"]); L.new(nz.outputs[0], bp.inputs["Height"]); L.new(bp.outputs[0], bs.inputs["Normal"])
for k_ in ("Specular IOR Level",):
    if k_ in bs.inputs: bs.inputs[k_].default_value = G("spec", .35)
me.materials.append(m)

om = bpy.data.meshes.new("sea"); om.from_pydata([(-40000, 40000, 0), (40000, 40000, 0), (40000, -40000, 0), (-40000, -40000, 0)], [], [(0, 3, 2, 1)]); sea = bpy.data.objects.new("sea", om); sc.collection.objects.link(sea)   # 격자 바깥의 바다
m2 = m.copy(); n2 = m2.node_tree.nodes; b2 = next(n for n in n2 if n.type == "BSDF_PRINCIPLED"); rgb = n2.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (*[(v / 255) ** 2.2 for v in P["sea"]], 1)
h2 = next(n for n in n2 if n.type == "HUE_SAT"); t2 = next(n for n in n2 if n.type == "TEX_IMAGE"); m2.node_tree.links.new(rgb.outputs[0], h2.inputs["Color"]); n2.remove(t2); [m2.node_tree.links.remove(l) for l in list(b2.inputs["Emission Strength"].links)]; b2.inputs["Emission Strength"].default_value = 0; om.materials.append(m2)
V = [nt.nodes[n.name] for nt, n in ((m.node_tree, lvl), (m.node_tree, tm), (m2.node_tree, lvl), (m2.node_tree, tm))]

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = G("sun", 5.); sun.data.angle = math.radians(G("soft", 2.)); sun.rotation_euler = (math.radians(G("elev", 57.)), 0, math.radians(45)); sc.collection.objects.link(sun)   # 북서쪽 해
wd = bpy.data.worlds.new("w"); wd.use_nodes = True; bg = next(n for n in wd.node_tree.nodes if n.type == "BACKGROUND"); bg.inputs[0].default_value = (.55, .68, 1, 1); bg.inputs[1].default_value = G("amb", .34); sc.world = wd
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.type = "ORTHO"; cam.data.clip_start = 10; cam.data.clip_end = 40000; cam.rotation_euler = (PHI, 0, 0); sc.collection.objects.link(cam); sc.camera = cam
r = sc.render
for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try: r.engine = e; break
    except TypeError: pass
r.resolution_x, r.resolution_y, r.resolution_percentage = OW, OH, 100; sc.view_settings.view_transform = "Standard"; fm = [i.identifier for i in r.image_settings.bl_rna.properties["file_format"].enum_items]
r.image_settings.file_format = "BMP" if "BMP" in fm else "TARGA_RAW"; r.image_settings.color_mode = "RGB"; r.filepath = D + "/out"; r.use_file_extension = False
for k_, v in (("taa_render_samples", G("samples", 12)), ("use_shadows", True), ("use_raytracing", False), ("use_fast_gi", True), ("fast_gi_distance", 40.)):
    if hasattr(sc.eevee, k_): setattr(sc.eevee, k_, v)
say("READY " + r.image_settings.file_format)
while True:
    c = sys.stdin.readline().split()
    if not c or c[0] == "Q": break
    cx, cy, z, base, t = map(float, c[1:6])
    if c[6] == "1": img.pixels.foreach_set(np.fromfile(D + "/col.raw", np.uint8).astype(np.float32) * np.float32(1 / 255)); img.update()
    if c[7] == "1": co[2::3] = np.fromfile(D + "/hgt.raw", np.float32) * ZK; me.vertices.foreach_set("co", co); me.update()
    for v in V[0::2]: v.outputs[0].default_value = base * ZK + .03
    for v in V[1::2]: v.outputs[0].default_value = t * .35
    sea.location.z = base * ZK - .02; cam.data.ortho_scale = max(W * OH / OW, H * 0 + W * OH / OW) / z; cam.location = (cx, -cy - 8000 * math.sin(PHI), 8000 * math.cos(PHI)); bpy.ops.render.render(write_still=True); say("OK " + c[0])
