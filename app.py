"""Ung dung phac thao y tuong thiet ke noi that / trang tri nha bang ngon ngu tu nhien (TRELLIS text-to-3D).

Chay:  python app.py [--model microsoft/TRELLIS-text-xlarge] [--share] [--port 7860] [--server-name 0.0.0.0]

Phan "pure python" (compose_prompt, compose_room, ...) khong can GPU/torch/gradio -> test local bang tests/test_app_local.py.
torch / gradio / trellis chi duoc import khi chay that (main / build_demo).
"""
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")  # flash-attn has no wheels for the Kaggle image
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import argparse
import math
import re
import shutil
import tempfile
import time

import sys

import numpy as np

# kaolin/rembg stand-ins, appended last so real installs of those packages still win
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))

MAX_SEED = int(np.iinfo(np.int32).max)
TMP_DIR = tempfile.mkdtemp(prefix="trellis_app_")
pipeline = None

# ----------------------------------------------------------------------------------------------------------------------
# 1. Prompt composition (pure python)
# ----------------------------------------------------------------------------------------------------------------------
NONE = "(không)"

# Vietnamese label -> (English noun, real-world size spec). spec = (kind, metres):
#   "h"    : target HEIGHT (y extent) in metres        (chairs, wardrobe, lamps, vase, ...)
#   "max"  : target LARGEST extent in metres           (sofa, tables, bed, ...)
#   "flat" : target largest extent in xz, squashed to 2 cm thick (rug)
OBJECTS = {
    "Ghế sofa": ("sofa", ("max", 2.1)),
    "Ghế bành": ("armchair", ("h", 0.85)),
    "Ghế ăn": ("dining chair", ("h", 0.9)),
    "Bàn ăn": ("dining table", ("max", 1.6)),
    "Bàn cà phê": ("coffee table", ("max", 1.0)),
    "Bàn làm việc": ("desk", ("max", 1.4)),
    "Giường": ("bed", ("max", 2.0)),
    "Tủ quần áo": ("wardrobe", ("h", 2.0)),
    "Kệ sách": ("bookshelf", ("h", 1.8)),
    "Tủ TV": ("TV cabinet", ("max", 1.6)),
    "Tủ đầu giường": ("bedside table", ("h", 0.55)),
    "Đèn bàn": ("table lamp", ("h", 0.5)),
    "Đèn cây": ("floor lamp", ("h", 1.6)),
    "Đèn thả trần": ("pendant lamp", ("h", 0.5)),
    "Bình hoa": ("vase", ("h", 0.4)),
    "Chậu cây": ("potted plant", ("h", 0.8)),
    "Gương": ("wall mirror", ("h", 1.2)),
    "Thảm": ("rug", ("flat", 2.0)),
    "Đồng hồ treo tường": ("wall clock", ("max", 0.4)),
    "Tượng trang trí": ("decorative sculpture", ("h", 0.4)),
}
DEFAULT_SPEC = ("max", 0.8)

# layout groups (Vietnamese labels)
SEATING = ("Ghế sofa", "Ghế bành")
WALL_ITEMS = SEATING + ("Tủ quần áo", "Kệ sách", "Tủ TV", "Giường", "Bàn làm việc")  # stand against a wall
COFFEE = ("Bàn cà phê",)
LAMPS = ("Đèn cây", "Đèn bàn")
DECOR = ("Bình hoa", "Chậu cây", "Đồng hồ treo tường", "Tượng trang trí")

STYLES = {
    NONE: "",
    "Scandinavian": "Scandinavian",
    "Japandi": "Japandi",
    "Industrial": "industrial",
    "Indochine (Đông Dương)": "Indochine",
    "Classic / Tân cổ điển": "classic neoclassical",
    "Modern minimalist": "modern minimalist",
    "Mid-century modern": "mid-century modern",
    "Bohemian": "bohemian",
}

MATERIALS = {
    NONE: "", "Gỗ sồi (oak wood)": "oak wood", "Gỗ óc chó (walnut wood)": "walnut wood", "Mây (rattan)": "rattan",
    "Tre (bamboo)": "bamboo", "Đá cẩm thạch (marble)": "marble", "Vải nhung (velvet fabric)": "velvet fabric",
    "Da (leather)": "leather", "Kim loại xước (brushed metal)": "brushed metal", "Kính (glass)": "glass",
    "Gốm sứ (ceramic)": "ceramic",
}

COLORS = {
    NONE: "", "Trắng": "white", "Đen": "black", "Xám": "gray", "Be / kem": "beige", "Nâu": "brown",
    "Xanh dương": "blue", "Xanh navy": "navy blue", "Xanh lá": "green", "Xanh rêu": "olive green",
    "Vàng nghệ": "mustard yellow", "Cam đất": "terracotta orange", "Đỏ": "red", "Hồng": "pink",
    "Tím": "purple", "Vàng đồng": "gold",
}


def _article(word: str) -> str:
    return "An" if word[:1].lower() in "aeiou" else "A"


def compose_prompt(object_label, style=NONE, color=NONE, material=NONE, details="", custom=None) -> str:
    """Compose the English prompt: 'A {style} {color} {object} made of {material}, {details}.'
    Labels are the Vietnamese UI labels (looked up in OBJECTS/STYLES/COLORS/MATERIALS); unknown strings are used as is.
    If `custom` is a non-empty string it is returned (whitespace-cleaned) instead."""
    if custom is not None and custom.strip():
        return re.sub(r"\s+", " ", custom.strip())
    obj = OBJECTS[object_label][0] if object_label in OBJECTS else (object_label or "object").strip()
    sty = STYLES.get(style, style if style != NONE else "")
    col = COLORS.get(color, color if color != NONE else "")
    mat = MATERIALS.get(material, material if material != NONE else "")
    head = " ".join(w for w in (sty, col, obj) if w)
    text = f"{_article(head)} {head}"
    if mat:
        text += f" made of {mat}"
    det = re.sub(r"\s+", " ", (details or "").strip()).strip(" .,;")
    if det:
        text += f", {det}"
    return text + "."


# ----------------------------------------------------------------------------------------------------------------------
# 2. Room composition (pure python, trimesh)
# ----------------------------------------------------------------------------------------------------------------------
ROOM_COLUMNS = ["Tên", "Loại", "Kích thước thực (m)", "Xoay (độ)", "x (m)", "z (m)"]


def category_size(label: str):
    """(kind, metres) real-world size spec for a category label."""
    return OBJECTS[label][1] if label in OBJECTS else DEFAULT_SPEC


def _num(v, default=None):
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def load_item_meshes(path):
    """Load a GLB as a list of trimesh.Trimesh with scene transforms applied (Y-up, as exported by to_glb)."""
    import trimesh
    sc = trimesh.load(path, force="scene")
    meshes = [g.copy() for g in sc.dump()]
    meshes = [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.vertices)]
    if not meshes:
        raise ValueError(f"GLB không có mesh: {path}")
    return meshes


def _fit_item(meshes, kind, target, rot_deg):
    """Normalise to standing on the floor: centre in xz, min-y = 0, scale to real size, rotate about Y.
    GLB from postprocessing_utils.to_glb is already Y-up (it rotates TRELLIS z-up -> y-up), so up = +Y."""
    import trimesh
    allv = np.concatenate([m.vertices for m in meshes])
    lo, hi = allv.min(0), allv.max(0)
    ext = np.maximum(hi - lo, 1e-9)
    if kind == "h":
        sx = sy = sz = target / ext[1]
    elif kind == "flat":
        sx = sz = target / max(ext[0], ext[2])
        sy = 0.02 / ext[1]
    else:
        sx = sy = sz = target / ext.max()
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    T = np.eye(4)
    T[:3, :3] = np.diag([sx, sy, sz])
    T[:3, 3] = [-cx * sx, -lo[1] * sy, -cz * sz]
    R = trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 1, 0])
    M = R @ T
    out = []
    for m in meshes:
        m2 = m.copy()
        m2.apply_transform(M)
        out.append(m2)
    allv2 = np.concatenate([m.vertices for m in out])
    return out, allv2.min(0), allv2.max(0)  # footprint: x = index 0, z = index 2; footprint is centred at (0,0) when rot=0


def _shell(box, offset, rgb):
    """Room shell part (floor/wall): flat per-face normals + an explicit matte, double-sided PBR material.
    Without a material and normals, WebGL viewers (Gradio's Babylon.js) tint / mis-shade the bare vertex-colour boxes."""
    import trimesh
    box = box.copy()
    box.apply_translation(offset)
    box.unmerge_vertices()  # one vertex per face corner -> hard edges, correct flat normals
    mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, 255], metallicFactor=0.0, roughnessFactor=0.9,
                                              doubleSided=True)
    box.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(box.vertices), 2)), material=mat)
    return box


def compose_room(items, floor_w=5.0, floor_d=4.0, walls=2, out_path=None, margin=0.15, step=0.1):
    """Compose a room scene.

    items: list of dicts {name, category (Vietnamese label), path (GLB), rot_deg?, size?, x?, z?}
           size: optional override of the target dimension (metres); x/z: optional override of the item's CENTRE.
    Room: floor [-W/2, W/2] x [-D/2, D/2] at y=0; walls (0/1/2): back wall at z=-D/2, left wall at x=-W/2.
    Items without (x, z) are auto-placed (deterministic, footprints = AABB after rotation + margin never overlap):
      1. seating (sofa, armchair) + storage (wardrobe, bookshelf, TV cabinet; also bed, desk) against the walls:
         back wall left to right, then left / right wall (turned to face the room);
      2. coffee table 0.45 m in front of the first sofa/armchair;  3. lamps beside the sofa end;
      4. vase / plant / clock / statue in the free corners;  5. the rest: first free spot from the back-left corner;
      6. rugs centred under the sofa+coffee-table group (else room centre); rugs are ignored by collisions.
    Returns (scene, rows, warnings); rows hold the final values in ROOM_COLUMNS order.
    """
    import trimesh
    W, D = float(floor_w), float(floor_d)
    scene = trimesh.Scene()
    floor = _shell(trimesh.creation.box(extents=[W, 0.05, D]), [0, -0.025, 0], (200, 176, 148))
    scene.add_geometry(floor, node_name="floor", geom_name="floor")
    wall_h, wt = 2.6, 0.05
    if walls >= 1:
        w1 = _shell(trimesh.creation.box(extents=[W, wall_h, wt]), [0, wall_h / 2, -D / 2 - wt / 2], (244, 241, 235))
        scene.add_geometry(w1, node_name="wall_back", geom_name="wall_back")
    if walls >= 2:
        w2 = _shell(trimesh.creation.box(extents=[wt, wall_h, D]), [-W / 2 - wt / 2, wall_h / 2, 0], (236, 239, 243))
        scene.add_geometry(w2, node_name="wall_left", geom_name="wall_left")

    warnings, rows, fitted = [], [], []
    for i, it in enumerate(items):
        name = it.get("name") or f"item{i + 1}"
        cat = it.get("category", "")
        kind, target = category_size(cat)
        sz = _num(it.get("size"))
        if sz and sz > 0:
            target = sz
        rot = _num(it.get("rot_deg"), 0.0)
        try:
            ms, lo, hi = _fit_item(load_item_meshes(it["path"]), kind, target, rot)
        except Exception as e:  # keep going, report
            warnings.append(f"Bỏ qua '{name}': {type(e).__name__}: {e}")
            continue
        fitted.append(dict(name=name, cat=cat, meshes=ms, lo=lo, hi=hi, kind=kind, target=target, rot=rot, rot_given=_num(it.get("rot_deg")) is not None,
                           x=_num(it.get("x")), z=_num(it.get("z"))))

    occupied = []  # (x0, z0, x1, z1) of non-rug items

    def hit(r, m=margin):
        return any(r[0] < o[2] + m and r[2] > o[0] - m and r[1] < o[3] + m and r[3] > o[1] - m for o in occupied)

    def half(f):
        return (f["hi"][0] - f["lo"][0]) / 2, (f["hi"][2] - f["lo"][2]) / 2

    def inside(r):
        return r[0] >= -W / 2 - 1e-9 and r[2] <= W / 2 + 1e-9 and r[1] >= -D / 2 - 1e-9 and r[3] <= D / 2 + 1e-9

    def try_place(f, x, z, m=margin):
        hw, hd = half(f)
        r = (x - hw, z - hd, x + hw, z + hd)
        if inside(r) and not hit(r, m):
            f["x"], f["z"] = x, z
            occupied.append(r)
            return True
        return False

    def rotate(f, deg):
        """Extra rotation about the item's own centre (the fitted footprint is centred at the origin)."""
        R = trimesh.transformations.rotation_matrix(math.radians(deg), [0, 1, 0])
        for m in f["meshes"]:
            m.apply_transform(R)
        allv = np.concatenate([m.vertices for m in f["meshes"]])
        f["lo"], f["hi"] = allv.min(0), allv.max(0)
        f["rot"] += deg

    def scan(f):
        """First free spot scanning from the back-left corner (back-to-front, left-to-right)."""
        hw, hd = half(f)
        z = -D / 2 + 0.05 + hd
        while z + hd <= D / 2 + 1e-9:
            x = -W / 2 + 0.05 + hw
            while x + hw <= W / 2 + 1e-9:
                if try_place(f, x, z):
                    return True
                x += step
            z += step
        return False

    def place_at_wall(f):
        """Back wall (left to right), then left wall (turned to face +x), then right wall (facing -x)."""
        hw, hd = half(f)
        z = -D / 2 + 0.05 + hd
        x = -W / 2 + 0.05 + hw
        while x + hw <= W / 2 + 1e-9:
            if try_place(f, x, z):
                return True
            x += step
        if f["rot"] == 0 and not f["rot_given"]:  # auto-turn so the front (+z) faces into the room
            hw2, hd2 = hd, hw  # footprint after a quarter turn
            for deg, side in ((90, -1), (-90, 1)):
                x = side * (W / 2 - 0.05 - hw2)
                z = -D / 2 + 0.05 + hd2
                while z + hd2 <= D / 2 + 1e-9:
                    r = (x - hw2, z - hd2, x + hw2, z + hd2)
                    if inside(r) and not hit(r):
                        rotate(f, deg)
                        f["x"], f["z"] = x, z
                        occupied.append(r)
                        return True
                    z += step
        return False

    def axes(f):
        """((front unit x, z), (lateral unit x, z), half-extent along front, half-extent along lateral)."""
        a = math.radians(f["rot"])
        fx, fz = math.sin(a), math.cos(a)
        lx, lz = math.cos(a), -math.sin(a)
        hw, hd = half(f)
        return (fx, fz), (lx, lz), abs(fx) * hw + abs(fz) * hd, abs(lx) * hw + abs(lz) * hd

    for f in fitted:  # manual items first so that auto items avoid them
        if f["x"] is not None and f["z"] is not None and f["kind"] != "flat":
            hw, hd = half(f)
            occupied.append((f["x"] - hw, f["z"] - hd, f["x"] + hw, f["z"] + hd))

    def pending(group=None, rugs=False):
        return [f for f in fitted if (f["x"] is None or f["z"] is None) and (f["kind"] == "flat") == rugs
                and (group is None or f["cat"] in group)]

    def fallback(f):
        if not scan(f):
            warnings.append(f"'{f['name']}' không còn chỗ trống trong phòng {W:g}x{D:g} m; đặt ở giữa (có thể chồng lấn).")
            f["x"], f["z"] = 0.0, 0.0

    # 1. seating + storage against the walls (input order)
    for f in pending(WALL_ITEMS):
        if not place_at_wall(f):
            fallback(f)
    anchor = next((f for f in fitted if f["cat"] in SEATING and f["x"] is not None), None)
    # 2. coffee tables ~0.45 m in front of the first sofa / armchair
    for f in pending(COFFEE):
        ok = False
        if anchor is not None:
            (fx, fz), _, ad, _ = axes(anchor)
            td = axes(f)[2]
            for k in range(10):
                g = 0.45 + k * step
                if try_place(f, anchor["x"] + fx * (ad + g + td), anchor["z"] + fz * (ad + g + td)):
                    ok = True
                    break
        if not ok:
            fallback(f)
    # 3. lamps next to a sofa end, back flush with the sofa back
    for f in pending(LAMPS):
        ok = False
        if anchor is not None:
            (fx, fz), (lx, lz), ad, aw = axes(anchor)
            _, _, td, tw = axes(f)
            off_l, off_f = aw + 0.1 + tw, ad - td
            for sgn in (1, -1):
                if try_place(f, anchor["x"] + sgn * lx * off_l - fx * off_f,
                             anchor["z"] + sgn * lz * off_l - fz * off_f, 0.05):
                    ok = True
                    break
        if not ok:
            fallback(f)
    # 4. small decor in the remaining free corners (back-left, back-right, front-left, front-right)
    for f in pending(DECOR):
        hw, hd = half(f)
        if not any(try_place(f, sx * (W / 2 - 0.05 - hw), sz * (D / 2 - 0.05 - hd), 0.05)
                   for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1))):
            fallback(f)
    # 5. everything else: first free spot from the back-left corner
    for f in pending():
        fallback(f)
    # 6. rugs: centred under the (first sofa/armchair + coffee tables) group, else at the room centre
    group = [g for g in fitted if g["x"] is not None and (g is anchor or g["cat"] in COFFEE)]
    for f in pending(rugs=True):
        f["x"], f["z"] = 0.0, 0.0
        if anchor is not None:
            hw, hd = half(f)
            cx = (min(g["x"] - half(g)[0] for g in group) + max(g["x"] + half(g)[0] for g in group)) / 2
            cz = (min(g["z"] - half(g)[1] for g in group) + max(g["z"] + half(g)[1] for g in group)) / 2
            f["x"] = min(max(cx, -W / 2 + hw), max(W / 2 - hw, -W / 2 + hw))
            f["z"] = min(max(cz, -D / 2 + hd), max(D / 2 - hd, -D / 2 + hd))

    for f in fitted:
        cx, cz = (f["lo"][0] + f["hi"][0]) / 2, (f["lo"][2] + f["hi"][2]) / 2
        for k, m in enumerate(f["meshes"]):
            m.apply_translation([f["x"] - cx, 0, f["z"] - cz])
            scene.add_geometry(m, node_name=f"{f['name']}_{k}", geom_name=f"{f['name']}_{k}")
        hw, hd = half(f)
        if abs(f["x"]) + hw > W / 2 + 1e-6 or abs(f["z"]) + hd > D / 2 + 1e-6:
            warnings.append(f"'{f['name']}' vượt ra ngoài sàn.")
        rows.append([f["name"], f["cat"], round(float(f["target"]), 2), round(float(f["rot"]), 1),
                     round(float(f["x"]), 2), round(float(f["z"]), 2)])
    if out_path:
        scene.export(out_path)
    return scene, rows, warnings


# ----------------------------------------------------------------------------------------------------------------------
# 3. Gradio app (GPU)
# ----------------------------------------------------------------------------------------------------------------------
EXAMPLES = [
    ["Ghế bành", "Scandinavian", "Xanh lá", "Gỗ sồi (oak wood)", "velvet cushion, slim legs"],
    ["Bàn cà phê", "Japandi", NONE, "Gỗ óc chó (walnut wood)", "round, low"],
    ["Đèn cây", "Industrial", "Đen", "Kim loại xước (brushed metal)", "arched neck"],
    ["Ghế sofa", "Modern minimalist", "Xám", "Vải nhung (velvet fabric)", "three seats"],
]

# server-side per-session state: generated objects (GPU tensors can't live in gr.State), kept until the next generation
SESSIONS = {}


def build_demo():
    import gradio as gr
    import imageio
    import torch
    from trellis.utils import postprocessing_utils, render_utils

    def sid(req):
        return str(getattr(req, "session_hash", None) or "local")

    def session_dir(req):
        d = os.path.join(TMP_DIR, sid(req))
        os.makedirs(d, exist_ok=True)
        return d

    def end_session(req: gr.Request):
        SESSIONS.pop(sid(req), None)
        shutil.rmtree(os.path.join(TMP_DIR, sid(req)), ignore_errors=True)

    def vram():
        return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    def preview_prompt(obj, style, color, material, details, manual, manual_text):
        if manual:
            return compose_prompt(obj, custom=manual_text or "") if (manual_text or "").strip() else "(chưa nhập prompt)"
        return compose_prompt(obj, style, color, material, details)

    def _load_variant(S, idx, req):
        """Lazy: export GLB (to_glb, tens of s) + turntable video only for the selected variant; cached afterwards."""
        v = S["variants"][idx]
        info = []
        if v["glb"] is None:
            t = time.time()
            glb = postprocessing_utils.to_glb(v["gs"], v["mesh"], simplify=S["simplify"],
                                              texture_size=S["texture_size"], verbose=False)
            v["glb"] = os.path.join(session_dir(req), f"model_{int(time.time())}_{v['seed']}.glb")
            glb.export(v["glb"])
            info.append(f"xuất GLB {time.time() - t:.1f} s")
        if v["video"] is None:
            t = time.time()
            color = render_utils.render_video(v["gs"], num_frames=90)["color"]
            normal = render_utils.render_video(v["mesh"], num_frames=90)["normal"]
            frames = [np.concatenate([c, n], axis=1) for c, n in zip(color, normal)]
            v["video"] = os.path.join(session_dir(req), f"turntable_{int(time.time())}_{v['seed']}.mp4")
            imageio.mimsave(v["video"], frames, fps=15)
            info.append(f"render video {time.time() - t:.1f} s")
        S["selected"] = idx
        msg = f"Biến thể {idx + 1} (seed {v['seed']})" + (": " + ", ".join(info) if info else " (đã có sẵn)")
        return v["video"], v["glb"], gr.DownloadButton(value=v["glb"], interactive=True), msg

    def generate(obj, style, color, material, details, manual, manual_text, n_var, seed, randomize,
                 ss_steps, ss_cfg, slat_steps, slat_cfg, simplify, texture_size, req: gr.Request):
        if manual and not (manual_text or "").strip():
            raise gr.Error("Bạn đã bật 'Tự viết prompt' nhưng chưa nhập prompt.")
        prompt = compose_prompt(obj, custom=manual_text) if manual else compose_prompt(obj, style, color, material, details)
        base = int(np.random.randint(0, MAX_SEED - 16)) if randomize else int(seed)
        n = int(n_var)
        S = SESSIONS[sid(req)] = dict(prompt=prompt, category=obj, variants=[], simplify=float(simplify),
                                      texture_size=int(texture_size), selected=None)
        gallery, timings = [], []
        torch.cuda.reset_peak_memory_stats()
        keep = gr.update()
        try:
            for k in range(n):
                s = base + k
                t = time.time()
                out = pipeline.run(
                    prompt, seed=s, formats=["gaussian", "mesh"],
                    sparse_structure_sampler_params={"steps": int(ss_steps), "cfg_strength": float(ss_cfg)},
                    slat_sampler_params={"steps": int(slat_steps), "cfg_strength": float(slat_cfg)},
                )
                gs, mesh = out["gaussian"][0], out["mesh"][0]
                # preview: one Gaussian render, front-left 3/4 view (TRELLIS assets face -y, so yaw 210 deg, pitch 20 deg, r=2, fov 40), white bg
                ext, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
                    [210 / 180 * math.pi], [20 / 180 * math.pi], 2, 40)
                img = render_utils.render_frames(gs, ext, intr, {"resolution": 512, "bg_color": (1, 1, 1)},
                                                 verbose=False)["color"][0]
                torch.cuda.synchronize()
                prev = os.path.join(session_dir(req), f"preview_{int(time.time())}_{s}.png")
                imageio.imwrite(prev, img)
                timings.append(time.time() - t)
                S["variants"].append(dict(seed=s, gs=gs, mesh=mesh, preview=prev, glb=None, video=None))
                gallery.append((prev, f"Biến thể {k + 1} (seed {s})"))
                yield (gallery, keep, keep, keep,
                       f"Đang sinh... {k + 1}/{n} biến thể xong ({timings[-1]:.1f} s). Prompt: `{prompt}`", base)
            res = _load_variant(S, 0, req)  # auto-load variant 1 so there is immediately a 3D result
            yield (gallery, res[0], res[1], res[2],
                   f"**Xong.** Prompt: `{prompt}` | Seed gốc `{base}` | Sinh 3D mỗi biến thể: "
                   f"{', '.join(f'{x:.1f}' for x in timings)} s | {res[3]} | VRAM đỉnh: **{vram():.1f} GB**. "
                   f"Bấm vào ảnh khác để xem GLB/video của biến thể đó (xuất GLB theo yêu cầu).", base)
        except Exception as e:
            yield (gallery or keep, keep, keep, keep, f"**Lỗi:** {type(e).__name__}: {e}", base)
        finally:
            torch.cuda.empty_cache()

    def on_select(evt: gr.SelectData, req: gr.Request):
        S = SESSIONS.get(sid(req))
        if not S or evt.index >= len(S["variants"]):
            return gr.update(), gr.update(), gr.update(), "Chưa có biến thể nào."
        try:
            torch.cuda.reset_peak_memory_stats()
            r = _load_variant(S, int(evt.index), req)
            return r[0], r[1], r[2], f"{r[3]} | VRAM đỉnh: {vram():.1f} GB"
        except Exception as e:
            return gr.update(), gr.update(), gr.update(), f"**Lỗi:** {type(e).__name__}: {e}"

    # ---- room -----------------------------------------------------------------------------------------------------
    def _table(items):
        return [[it["name"], it["category"], round(category_size(it["category"])[1], 2), 0, None, None] for it in items]

    def add_to_room(items, req: gr.Request):
        S = SESSIONS.get(sid(req))
        items = list(items or [])
        if not S or S.get("selected") is None:
            return items, _table(items), "Hãy tạo và chọn một biến thể trước."
        try:
            v = S["variants"][S["selected"]]
            glb = os.path.join(session_dir(req), f"item_{len(items) + 1}_{v['seed']}.glb")
            shutil.copyfile(v["glb"], glb)  # stable copy, independent of later regenerations
            noun = OBJECTS.get(S["category"], (S["category"],))[0]
            items.append(dict(name=f"#{len(items) + 1} {noun} (seed {v['seed']})", category=S["category"], path=glb,
                              prompt=S["prompt"]))
            return items, _table(items), f"Đã thêm '{items[-1]['name']}' vào phòng ({len(items)} món)."
        except Exception as e:
            return items, _table(items), f"**Lỗi:** {type(e).__name__}: {e}"

    def build_room(items, table, w, d, two_walls, req: gr.Request):
        items = items or []
        if not items:
            return None, gr.DownloadButton(interactive=False), table, "Phòng trống: hãy thêm đồ vật từ tab 'Tạo đồ nội thất'."
        try:
            rows = table.values.tolist() if hasattr(table, "values") else (table or [])
            ov = {str(r[0]): r for r in rows if len(r) >= 6}  # edits are matched to items by unique name
            specs = []
            for it in items:
                s = dict(it)
                r = ov.get(it["name"])
                if r is not None:
                    s.update(size=_num(r[2]), rot_deg=_num(r[3], 0.0), x=_num(r[4]), z=_num(r[5]))
                specs.append(s)
            out = os.path.join(session_dir(req), f"room_{int(time.time())}.glb")
            _, new_rows, warn = compose_room(specs, floor_w=float(w), floor_d=float(d), walls=2 if two_walls else 1,
                                             out_path=out)
            msg = f"Đã dựng phòng {float(w):g} x {float(d):g} m với {len(new_rows)} món."
            if warn:
                msg += "\n\n" + "\n".join(f"- {x}" for x in warn)
            return out, gr.DownloadButton(value=out, interactive=True), new_rows, msg
        except Exception as e:
            return None, gr.DownloadButton(interactive=False), table, f"**Lỗi:** {type(e).__name__}: {e}"

    def clear_room():
        return [], [], None, gr.DownloadButton(interactive=False), "Đã xoá phòng."

    # ---- UI -------------------------------------------------------------------------------------------------------
    with gr.Blocks(title="Phác thảo nội thất với TRELLIS") as demo:
        gr.Markdown("# Phác thảo ý tưởng nội thất & trang trí nhà bằng ngôn ngữ tự nhiên (TRELLIS text-to-3D)\n"
                    "Chọn loại đồ vật, phong cách, vật liệu, màu sắc -> app ghép thành prompt **tiếng Anh** "
                    "(text encoder là CLIP) và sinh nhiều biến thể 3D. Thêm các món vào **Phòng thử** để xem bố cục "
                    "trong không gian có tỉ lệ thật.")
        items_state = gr.State([])
        with gr.Tabs():
            with gr.Tab("Tạo đồ nội thất"):
                with gr.Row():
                    with gr.Column(scale=1):
                        obj = gr.Dropdown(list(OBJECTS), value="Ghế bành", label="Loại đồ vật")
                        with gr.Row():
                            style = gr.Dropdown(list(STYLES), value="Scandinavian", label="Phong cách")
                            material = gr.Dropdown(list(MATERIALS), value="Gỗ sồi (oak wood)", label="Vật liệu chính")
                            color = gr.Dropdown(list(COLORS), value="Xanh lá", label="Màu chủ đạo")
                        details = gr.Textbox(label="Chi tiết thêm (tiếng Anh)", placeholder="velvet cushion, slim legs")
                        manual = gr.Checkbox(label="Tự viết prompt", value=False)
                        manual_text = gr.Textbox(label="Prompt tự viết (tiếng Anh)", lines=2, visible=False,
                                                 placeholder="A cozy rattan armchair with a white cushion.")
                        prompt_box = gr.Textbox(
                            label="Prompt sau khi ghép (chỉ đọc)", interactive=False,
                            value=compose_prompt("Ghế bành", "Scandinavian", "Xanh lá", "Gỗ sồi (oak wood)"))
                        with gr.Row():
                            n_var = gr.Slider(1, 4, value=2, step=1, label="Số biến thể")
                            seed = gr.Slider(0, MAX_SEED, label="Seed gốc", value=0, step=1)
                            randomize = gr.Checkbox(label="Seed ngẫu nhiên", value=True)
                        with gr.Accordion("Nâng cao (Advanced)", open=False):
                            with gr.Row():
                                ss_cfg = gr.Slider(0.0, 10.0, label="CFG (stage 1)", value=7.5, step=0.1)
                                ss_steps = gr.Slider(1, 50, label="Số bước (stage 1)", value=25, step=1)
                            with gr.Row():
                                slat_cfg = gr.Slider(0.0, 10.0, label="CFG (stage 2)", value=7.5, step=0.1)
                                slat_steps = gr.Slider(1, 50, label="Số bước (stage 2)", value=25, step=1)
                            simplify = gr.Slider(0.9, 0.98, label="Tỉ lệ giảm mesh (simplify)", value=0.95, step=0.01)
                            texture_size = gr.Dropdown([512, 1024, 2048], value=1024, label="Kích thước texture")
                        run_btn = gr.Button("Tạo các biến thể", variant="primary")
                        gr.Examples(examples=EXAMPLES, inputs=[obj, style, color, material, details], label="Ví dụ")
                    with gr.Column(scale=1):
                        gallery = gr.Gallery(label="Các biến thể (bấm để chọn)", columns=2, height=360,
                                             object_fit="contain", allow_preview=False)
                        status = gr.Markdown("Chưa có kết quả.")
                        video = gr.Video(label="Video xoay (Gaussian màu | mesh normal)", autoplay=True, loop=True)
                with gr.Row():
                    model3d = gr.Model3D(label="Mô hình GLB của biến thể đang chọn", height=460,
                                         clear_color=(0.9, 0.9, 0.9, 1.0))
                with gr.Row():
                    download = gr.DownloadButton("Tải xuống .glb", interactive=False)
                    add_btn = gr.Button("Thêm vào phòng", variant="secondary")
                add_status = gr.Markdown("")

                pin = [obj, style, color, material, details, manual, manual_text]
                for c in pin:
                    c.change(preview_prompt, pin, prompt_box)
                manual.change(lambda m: gr.update(visible=m), manual, manual_text)
                run_btn.click(generate, pin + [n_var, seed, randomize, ss_steps, ss_cfg, slat_steps, slat_cfg,
                                               simplify, texture_size],
                              [gallery, video, model3d, download, status, seed])
                gallery.select(on_select, None, [video, model3d, download, status])

            with gr.Tab("Phòng thử (room board)") as room_tab:
                gr.Markdown("Mỗi món được chuẩn hoá về kích thước thực (mét) theo loại, đặt đứng trên sàn và tự xếp dọc "
                            "tường không chồng lấn (ghế/tủ sát tường, bàn cà phê trước sofa, đèn cạnh sofa, thảm dưới nhóm sofa, đồ trang trí ở góc). Sửa **Kích thước / Xoay / x / z** trong bảng (x, z là toạ độ tâm, "
                            "để trống = tự xếp) rồi bấm **Cập nhật phòng**.")
                with gr.Row():
                    floor_w = gr.Number(5.0, label="Rộng sàn (m)", minimum=2, maximum=12)
                    floor_d = gr.Number(4.0, label="Sâu sàn (m)", minimum=2, maximum=12)
                    two_walls = gr.Checkbox(True, label="Hai tường (sau + trái)")
                table = gr.Dataframe(headers=ROOM_COLUMNS,
                                     datatype=["str", "str", "number", "number", "number", "number"],
                                     col_count=(6, "fixed"), interactive=True, label="Danh sách đồ trong phòng",
                                     wrap=True)
                with gr.Row():
                    upd_btn = gr.Button("Cập nhật phòng", variant="primary")
                    clr_btn = gr.Button("Xoá hết")
                room_status = gr.Markdown("")
                room3d = gr.Model3D(label="Phòng (kéo chuột để xoay, WebGL)", height=520,
                                    clear_color=(0.95, 0.95, 0.95, 1.0))
                room_dl = gr.DownloadButton("Tải room.glb", interactive=False)

        add_btn.click(add_to_room, [items_state], [items_state, table, add_status])
        upd_btn.click(build_room, [items_state, table, floor_w, floor_d, two_walls],
                      [room3d, room_dl, table, room_status])
        # Model3D given a new value while its tab is hidden stays blank (Babylon canvas has size 0): rebuild on tab select
        room_tab.select(build_room, [items_state, table, floor_w, floor_d, two_walls],
                        [room3d, room_dl, table, room_status])
        clr_btn.click(clear_room, None, [items_state, table, room3d, room_dl, room_status])
        demo.unload(end_session)
    return demo


def main():
    global pipeline
    import torch
    from trellis.pipelines import TrellisTextTo3DPipeline

    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("TRELLIS_MODEL", "microsoft/TRELLIS-text-xlarge"))
    p.add_argument("--share", action="store_true", help="tạo link công khai *.gradio.live (cần internet)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--server-name", default="0.0.0.0")
    a = p.parse_args()

    t0 = time.time()
    print(f"Loading {a.model} ...", flush=True)
    pipeline = TrellisTextTo3DPipeline.from_pretrained(a.model)
    pipeline.cuda()
    print(f"Loaded in {time.time() - t0:.0f}s on {torch.cuda.get_device_name(0)}", flush=True)

    demo = build_demo()
    demo.queue(max_size=8).launch(server_name=a.server_name, server_port=a.port, share=a.share,
                                  allowed_paths=[TMP_DIR])


if __name__ == "__main__":
    main()
