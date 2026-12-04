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
import threading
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
    "Tranh treo tường": ("framed painting", ("max", 0.8)),
}
DEFAULT_SPEC = ("max", 0.8)

# layout groups (Vietnamese labels)
SEATING = ("Ghế sofa", "Ghế bành")
WALL_ITEMS = SEATING + ("Tủ quần áo", "Kệ sách", "Tủ TV", "Giường", "Bàn làm việc")  # stand against a wall
COFFEE = ("Bàn cà phê",)
LAMPS = ("Đèn cây", "Đèn bàn")
DECOR = ("Bình hoa", "Chậu cây", "Tượng trang trí")
WALL_MOUNT = {"Đồng hồ treo tường": 1.9, "Gương": 1.35, "Tranh treo tường": 1.55}  # height of the item's centre (m)
CEILING = ("Đèn thả trần",)  # hung with the top at ceiling height
TABLES = ("Bàn ăn", "Bàn cà phê", "Bàn làm việc")

# label -> concrete English shape/material description. Style NAMES alone barely change the model output (experiment E6).
STYLES = {
    NONE: "",
    "Bắc Âu: đơn giản, chân gỗ sáng": "simple clean lines, slim light wood legs",
    "Nhật tối giản: thấp, gỗ mộc": "low profile, simple shapes, natural light wood",
    "Công nghiệp: khung sắt đen": "black metal frame, raw industrial look",
    "Đông Dương: gỗ sẫm, đan mây": "dark wood with woven cane panels",
    "Tân cổ điển: chạm khắc, uốn lượn": "ornate carved details and curved legs",
    "Hiện đại: khối gọn, bề mặt trơn": "minimalist boxy shape, smooth surfaces",
    "Retro 1960: bo tròn, chân côn": "rounded shape, tapered splayed wooden legs",
    "Boho: hoa văn, kiểu thủ công": "colorful patterns, handmade look",
}

MATERIALS = {
    NONE: "", "Gỗ sồi (màu sáng)": "oak wood", "Gỗ óc chó (nâu sẫm)": "walnut wood", "Mây đan": "rattan",
    "Tre": "bamboo", "Đá cẩm thạch": "marble", "Vải nhung": "velvet fabric", "Da": "leather",
    "Kim loại xước": "brushed metal", "Kính (dễ ra bề mặt đục)": "glass", "Gốm sứ": "ceramic",
}

COLORS = {
    NONE: "", "Trắng": "white", "Đen": "black", "Xám": "gray", "Be / kem": "beige", "Nâu": "brown",
    "Xanh dương": "blue", "Xanh navy": "navy blue", "Xanh lá": "green", "Xanh rêu": "olive green",
    "Vàng nghệ": "mustard yellow", "Cam đất": "terracotta orange", "Đỏ": "red", "Hồng": "pink",
    "Tím": "purple", "Vàng đồng": "gold",
}
# swatch colour for each entry of COLORS after NONE (same order)
SWATCHES = ["#ffffff", "#111111", "#9a9a9a", "#e8dcc0", "#7a4a25", "#2f6fd6", "#1f2a5c", "#2e9e4f", "#6b7234",
            "#d9a514", "#c8603c", "#d0262e", "#f08fb0", "#7d4bb3", "#c9a44a"]
SWATCH_CSS = "<style>" + "".join(
    f"#color-swatches label:nth-of-type({i})::before{{content:'';width:14px;height:14px;border-radius:50%;"
    f"border:1px solid #888;background:{c};display:inline-block;margin-right:4px}}"
    for i, c in enumerate(SWATCHES, start=2)) + (
    "#color-swatches input{display:none}"  # the swatch replaces the radio dot; mark the chosen one with a ring
    "#color-swatches label:has(input:checked){outline:2px solid #f97316;font-weight:600}</style>")


def _article(word: str) -> str:
    return "An" if word[:1].lower() in "aeiou" else "A"


def compose_prompt(object_label, style=NONE, color=NONE, material=NONE, details="", custom=None) -> str:
    """Compose the English prompt: 'A {color} {object} made of {material}, {style description}, {details}.'
    Labels are the Vietnamese UI labels (looked up in OBJECTS/STYLES/COLORS/MATERIALS); unknown strings are used as is.
    If `custom` is a non-empty string it is returned (whitespace-cleaned) instead."""
    if custom is not None and custom.strip():
        return re.sub(r"\s+", " ", custom.strip())
    obj = OBJECTS[object_label][0] if object_label in OBJECTS else (object_label or "object").strip()
    sty = STYLES.get(style, style if style != NONE else "")
    col = COLORS.get(color, color if color != NONE else "")
    mat = MATERIALS.get(material, material if material != NONE else "")
    head = " ".join(w for w in (col, obj) if w)
    text = f"{_article(head)} {head}"
    if mat:
        text += f" made of {mat}"
    det = re.sub(r"\s+", " ", (details or "").strip()).strip(" .,;")
    for extra in (sty, det):
        if extra:
            text += f", {extra}"
    return text + "."


# ----------------------------------------------------------------------------------------------------------------------
# 2. Room composition (pure python, trimesh)
# ----------------------------------------------------------------------------------------------------------------------
ROOM_COLUMNS = ["Tên", "Loại", "Kích thước thực (m)", "Xoay (độ)", "x (m)", "z (m)"]


TRASH = "🗑️"  # last table column in the UI: click it to remove that row's item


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


def resolve_rows(items, rows, auto):
    """Merge the (possibly edited) table into the item specs.
    `auto` = {name: {"rot": deg or None, "xz": [x, z] or None}}: what the app itself wrote into the table last time.
    A cell still holding that value was not edited by the user, so it is treated as empty and placed again."""
    ov = {str(r[0]): r for r in rows if len(r) >= 6}  # edits are matched to items by unique name
    specs = []
    for it in items:
        s = dict(it)
        r = ov.get(it["name"])
        if r is not None:
            prev = (auto or {}).get(it["name"], {})
            rot, x, z = _num(r[3]), _num(r[4]), _num(r[5])
            if prev.get("rot") is not None and rot is not None and abs(rot - prev["rot"]) < 1e-6:
                rot = None
            if prev.get("rot") is None and rot == 0:
                rot = None  # 0 is the table default: let the layout turn wall items to face the room
            if prev.get("xz") and x is not None and z is not None and \
                    abs(x - prev["xz"][0]) < 1e-6 and abs(z - prev["xz"][1]) < 1e-6:
                x = z = None
            s.update(size=_num(r[2]), rot_deg=rot, x=x, z=z)
        specs.append(s)
    return specs


def auto_values(specs, new_rows):
    """Which cells of `new_rows` were chosen by the layout (not by the user)."""
    by = {r[0]: r for r in new_rows}
    out = {}
    for s in specs:
        r = by.get(s.get("name"))
        if r:
            out[s["name"]] = {"rot": r[3] if s.get("rot_deg") is None else None,
                              "xz": [r[4], r[5]] if s.get("x") is None or s.get("z") is None else None}
    return out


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
    Not on the floor: ceiling lamps hang at ceiling height (above a table if any); clocks, mirrors and paintings go
    flat on a wall at a fixed height (a typed x, z is snapped to the nearer wall).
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
                           x=_num(it.get("x")), z=_num(it.get("z")), y=0.0))
        f = fitted[-1]
        ext = f["hi"] - f["lo"]
        # a flat wall object generated "sideways" (thin along x) is turned so that its thin side is the depth
        if cat in WALL_MOUNT and not f["rot_given"] and ext[0] < 0.6 * ext[2]:
            R = trimesh.transformations.rotation_matrix(math.radians(90), [0, 1, 0])
            for m in f["meshes"]:
                m.apply_transform(R)
            allv = np.concatenate([m.vertices for m in f["meshes"]])
            f["lo"], f["hi"], f["rot"] = allv.min(0), allv.max(0), 90.0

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

    def is_mounted(f):
        return f["cat"] in WALL_MOUNT or f["cat"] in CEILING

    mounted = [f for f in fitted if is_mounted(f)]  # hung on a wall / the ceiling: they take no floor space
    everything, fitted = fitted, [f for f in fitted if not is_mounted(f)]
    for f in fitted:  # manual items first so that auto items avoid them
        if f["x"] is not None and f["z"] is not None:
            hw, hd = half(f)
            x = min(max(f["x"], -W / 2 + hw), max(W / 2 - hw, -W / 2 + hw))
            z = min(max(f["z"], -D / 2 + hd), max(D / 2 - hd, -D / 2 + hd))
            if abs(x - f["x"]) > 1e-6 or abs(z - f["z"]) > 1e-6:
                warnings.append(f"'{f['name']}' được kéo vào trong phòng vì vị trí nhập nằm ngoài sàn.")
                f["x"], f["z"] = x, z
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

    # 7. ceiling lamps: top at ceiling height, above a table if there is one, else the room centre
    def clamp(v, half_size, room):
        lim = max(room / 2 - half_size, 0.0)
        return min(max(v, -lim), lim)

    table_f = next((g for g in fitted if g["cat"] in TABLES), None)
    n_hung = 0
    for f in (m for m in mounted if m["cat"] in CEILING):
        hw, hd = half(f)
        if f["x"] is None or f["z"] is None:
            bx, bz = (table_f["x"], table_f["z"]) if table_f else (0.0, 0.0)
            f["x"], f["z"] = bx + n_hung * (2 * hw + 0.2), bz
            n_hung += 1
        f["x"], f["z"] = clamp(f["x"], hw, W), clamp(f["z"], hd, D)
        f["y"] = max(wall_h - (f["hi"][1] - f["lo"][1]), 0.0)

    # 8. wall objects: flat against the back (or left) wall, clear of tall furniture and of each other
    taken = {"back": [], "left": []}  # (start, end, bottom, top) along each wall
    for g in fitted:
        if g["kind"] == "flat":
            continue
        hw, hd = half(g)
        top = g["hi"][1] - g["lo"][1]
        if g["z"] - hd < -D / 2 + 0.2:
            taken["back"].append((g["x"] - hw, g["x"] + hw, 0.0, top))
        if g["x"] - hw < -W / 2 + 0.2:
            taken["left"].append((g["z"] - hd, g["z"] + hd, 0.0, top))
    for f in (m for m in mounted if m["cat"] in WALL_MOUNT):
        height = f["hi"][1] - f["lo"][1]
        y0 = min(max(WALL_MOUNT[f["cat"]] - height / 2, 0.0), max(wall_h - height, 0.0))
        manual = f["x"] is not None and f["z"] is not None
        sides = ["back", "left"] if walls >= 2 else ["back"]
        if manual:  # snap to the nearer wall
            sides = ["left"] if walls >= 2 and f["x"] + W / 2 < f["z"] + D / 2 else ["back"]

        def turn_to(side):
            want_left = side == "left"
            if not f["rot_given"] and want_left != f.get("on_left", False):
                rotate(f, 90 if want_left else -90)
                f["on_left"] = want_left
            hw, hd = half(f)
            return (hw, W) if side == "back" else (hd, D)  # half width along the wall, wall length

        spot = None
        for side in sides:
            hl, length = turn_to(side)
            if manual:
                spot = (side, clamp(f["x"] if side == "back" else f["z"], hl, length))
                break
            lim = max(length / 2 - hl, 0.0)
            for u in sorted(np.arange(-lim, lim + 1e-9, step), key=abs):  # from the middle of the wall outwards
                if not any(u - hl < b + 0.1 and u + hl > a - 0.1 and y0 < t and y0 + height > bo
                           for a, b, bo, t in taken[side]):
                    spot = (side, float(u))
                    break
            if spot:
                break
        if spot is None:
            warnings.append(f"'{f['name']}' không còn chỗ trống trên tường; có thể chồng lên đồ khác.")
            turn_to("back")
            spot = ("back", 0.0)
        side, u = spot
        hw, hd = half(f)
        f["x"], f["z"] = (u, -D / 2 + 0.005 + hd) if side == "back" else (-W / 2 + 0.005 + hw, u)
        f["y"] = y0
        hl = hw if side == "back" else hd
        taken[side].append((u - hl, u + hl, y0, y0 + height))

    for f in everything:
        cx, cz = (f["lo"][0] + f["hi"][0]) / 2, (f["lo"][2] + f["hi"][2]) / 2
        for k, m in enumerate(f["meshes"]):
            m.apply_translation([f["x"] - cx, f["y"], f["z"] - cz])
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
    ["Ghế bành", "Bắc Âu: đơn giản, chân gỗ sáng", "Xanh lá", "Vải nhung", ""],
    ["Bàn cà phê", "Nhật tối giản: thấp, gỗ mộc", NONE, "Gỗ óc chó (nâu sẫm)", "round"],
    ["Đèn cây", "Công nghiệp: khung sắt đen", "Đen", "Kim loại xước", ""],
    ["Ghế sofa", "Hiện đại: khối gọn, bề mặt trơn", "Xám", "Vải nhung", "three seats"],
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
        """Lazy: export GLB only for the selected variant; cached afterwards."""
        v = S["variants"][idx]
        info = []
        # one export per variant even if a click arrives while it is running; publish the path only once the file is complete
        with v.setdefault("lock", threading.Lock()):
            if v["glb"] is None:
                t = time.time()
                glb = postprocessing_utils.to_glb(v["gs"], v["mesh"], simplify=S["simplify"],
                                                  texture_size=S["texture_size"], verbose=False)
                path = os.path.join(session_dir(req), f"model_{int(time.time())}_{v['seed']}.glb")
                glb.export(path)
                v["glb"] = path
                info.append(f"tạo mô hình 3D {time.time() - t:.1f} s")
        S["selected"] = idx
        msg = f"Biến thể {idx + 1} (seed {v['seed']})" + (": " + ", ".join(info) if info else " (đã có sẵn)")
        return v["glb"], gr.DownloadButton(value=v["glb"], interactive=True), msg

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
                S["variants"].append(dict(seed=s, gs=gs, mesh=mesh, preview=prev, glb=None))
                gallery.append((prev, f"Biến thể {k + 1} (seed {s})"))
                yield (gallery, keep, keep,
                       f"Đang sinh... {k + 1}/{n} biến thể xong ({timings[-1]:.1f} s). Prompt: `{prompt}`", base)
            res = _load_variant(S, 0, req)  # auto-load variant 1 so there is immediately a 3D result
            yield (gallery, res[0], res[1],
                   f"**Xong.** Prompt: `{prompt}` | Seed gốc `{base}` | Sinh 3D mỗi biến thể: "
                   f"{', '.join(f'{x:.1f}' for x in timings)} s | {res[2]} | VRAM đỉnh: **{vram():.1f} GB**. "
                   f"Bấm vào ảnh khác để xem mô hình 3D của biến thể đó.", base)
        except Exception as e:
            yield (gallery or keep, keep, keep, f"**Lỗi:** {type(e).__name__}: {e}", base)
        finally:
            torch.cuda.empty_cache()

    def on_select(evt: gr.SelectData, req: gr.Request):
        """Step 1 of switching variants: empty the viewer at once, so the previous variant is not shown meanwhile."""
        S = SESSIONS.get(sid(req))
        if not S or int(evt.index) >= len(S["variants"]):
            return gr.update(), gr.update(), "Chưa có biến thể nào."
        S["pending"], S["selected"] = int(evt.index), None  # nothing can be added to the room until it is loaded
        return None, gr.DownloadButton(interactive=False), f"Đang mở mô hình 3D của biến thể {int(evt.index) + 1}..."

    def load_pending(req: gr.Request):
        """Step 2: build (or reuse) the model of the clicked variant."""
        S = SESSIONS.get(sid(req))
        if not S or S.get("pending") is None:
            return gr.update(), gr.update(), gr.update()
        try:
            torch.cuda.reset_peak_memory_stats()
            time.sleep(0.5)
            r = _load_variant(S, S["pending"], req)
            return r[0], r[1], f"{r[2]} | VRAM đỉnh: {vram():.1f} GB"
        except Exception as e:
            return None, gr.update(), f"**Lỗi:** {type(e).__name__}: {e}"

    def current_model(req: gr.Request):
        """Send the selected model again after the viewer was cleared (see the .then() chains below)."""
        time.sleep(1)  # let the viewer finish loading its 3D engine
        S = SESSIONS.get(sid(req))
        if not S or S.get("selected") is None:
            return None
        return S["variants"][S["selected"]]["glb"]

    # ---- room -----------------------------------------------------------------------------------------------------
    def _table(items):
        return [[it["name"], it["category"], round(category_size(it["category"])[1], 2), 0, None, None, TRASH] for it in items]

    def add_to_room(items, req: gr.Request):
        S = SESSIONS.get(sid(req))
        items = list(items or [])
        if not S or S.get("selected") is None:
            return items, _table(items), "Hãy tạo và chọn một biến thể trước."
        try:
            v = S["variants"][S["selected"]]
            glb = os.path.join(session_dir(req), f"item_{int(time.time() * 1000)}_{v['seed']}.glb")
            shutil.copyfile(v["glb"], glb)  # stable copy, independent of later regenerations
            noun = OBJECTS.get(S["category"], (S["category"],))[0]
            num = 1 + max((int(it["name"].split()[0][1:]) for it in items), default=0)  # stays unique after removals
            items.append(dict(name=f"#{num} {noun} (seed {v['seed']})", category=S["category"], path=glb,
                              prompt=S["prompt"]))
            return items, _table(items), f"Đã thêm '{items[-1]['name']}' vào phòng ({len(items)} món)."
        except Exception as e:
            return items, _table(items), f"**Lỗi:** {type(e).__name__}: {e}"

    def build_room(items, table, w, d, two_walls, auto, req: gr.Request):
        items = items or []
        if not items:
            return None, gr.DownloadButton(interactive=False), table, "Phòng trống: hãy thêm đồ vật từ tab 'Tạo đồ nội thất'.", {}
        try:
            rows = table.values.tolist() if hasattr(table, "values") else (table or [])
            specs = resolve_rows(items, rows, auto)
            out = os.path.join(session_dir(req), f"room_{int(time.time())}.glb")
            _, new_rows, warn = compose_room(specs, floor_w=float(w), floor_d=float(d), walls=2 if two_walls else 1,
                                             out_path=out)
            msg = f"Đã dựng phòng {float(w):g} x {float(d):g} m với {len(new_rows)} món."
            if warn:
                msg += "\n\n" + "\n".join(f"- {x}" for x in warn)
            shown = [r + [TRASH] for r in new_rows]
            return out, gr.DownloadButton(value=out, interactive=True), shown, msg, auto_values(specs, new_rows)
        except Exception as e:
            return None, gr.DownloadButton(interactive=False), table, f"**Lỗi:** {type(e).__name__}: {e}", auto

    def ask_remove(table, evt: gr.SelectData):
        """A click on the trash cell asks for confirmation; other cells are left alone."""
        if evt.index[1] != len(ROOM_COLUMNS):
            return (gr.skip(),) * 3
        name = str(evt.row_value[0])
        return name, gr.update(visible=True), f"Xoá **{name}** khỏi phòng?"

    def remove_confirmed(name, items, table, w, d, two_walls, auto, req: gr.Request):
        rows = table.values.tolist() if hasattr(table, "values") else (table or [])
        items = [it for it in items or [] if it["name"] != name]
        rows = [r for r in rows if str(r[0]) != name]  # edits of the other rows are kept
        return (items, *build_room(items, rows, w, d, two_walls, auto, req), gr.update(visible=False))

    def clear_room():
        return [], [], None, gr.DownloadButton(interactive=False), "Đã xoá phòng."

    # ---- UI -------------------------------------------------------------------------------------------------------
    with gr.Blocks(title="Phác thảo nội thất với TRELLIS") as demo:
        gr.Markdown("# Phác thảo ý tưởng nội thất & trang trí nhà bằng ngôn ngữ tự nhiên (TRELLIS text-to-3D)\n"
                    "Mô tả món đồ bạn đang hình dung, ứng dụng sẽ tạo vài mẫu 3D để bạn xoay xem và tải về. "
                    "Ưng mẫu nào thì thêm vào **Phòng thử** để xem các món đặt cạnh nhau trông ra sao.")
        gr.HTML(SWATCH_CSS + "<style>footer{display:none!important}</style>", padding=False)  # hide Gradio footer
        items_state = gr.State([])
        auto_state = gr.State({})  # table cells filled by the layout
        with gr.Tabs():
            with gr.Tab("Tạo đồ nội thất"):
                with gr.Row():
                    with gr.Column(scale=1):
                        obj = gr.Dropdown(list(OBJECTS), value="Ghế bành", label="Loại đồ vật", allow_custom_value=True,
                                          info="Không có trong danh sách? Gõ tên bằng tiếng Anh (vd: shoe rack) rồi Enter.")
                        style = gr.Dropdown(list(STYLES), value=EXAMPLES[0][1], label="Phong cách")
                        material = gr.Dropdown(list(MATERIALS), value="Vải nhung", label="Vật liệu chính")
                        color = gr.Radio(list(COLORS), value="Xanh lá", label="Màu chủ đạo", elem_id="color-swatches")
                        details = gr.Textbox(label="Chi tiết thêm (tiếng Anh)", placeholder="round, three seats")
                        manual = gr.Checkbox(label="Tự viết prompt", value=False)
                        manual_text = gr.Textbox(label="Prompt tự viết (tiếng Anh)", lines=2, visible=False,
                                                 placeholder="A cozy rattan armchair with a white cushion.")
                        prompt_box = gr.Textbox(
                            label="Prompt sau khi ghép (chỉ đọc)", interactive=False,
                            value=compose_prompt("Ghế bành", EXAMPLES[0][1], "Xanh lá", "Vải nhung"))
                        n_var = gr.Slider(1, 4, value=2, step=1, label="Số biến thể (số phương án để chọn)")
                        with gr.Row(equal_height=True):
                            seed = gr.Number(0, label="Seed gốc", precision=0, minimum=0, maximum=MAX_SEED,
                                             info="Cùng seed và cùng mô tả cho lại cùng kết quả.")
                            randomize = gr.Checkbox(label="Seed ngẫu nhiên", value=True)
                        with gr.Accordion("Nâng cao", open=False):
                            gr.Markdown("Giai đoạn 1 quyết định **hình khối**, giai đoạn 2 quyết định **màu và chi tiết**. "
                                        "Giá trị mặc định là giá trị khuyến nghị.")
                            with gr.Row():
                                ss_cfg = gr.Slider(0.0, 10.0, label="Bám mô tả: hình khối (CFG)", value=7.5, step=0.1,
                                                   info="Thấp: tự do hơn, dễ lệch mô tả.")
                                ss_steps = gr.Slider(1, 50, label="Số bước: hình khối", value=25, step=1,
                                                     info="Nhiều bước chậm hơn, chất lượng tăng rất ít.")
                            with gr.Row():
                                slat_cfg = gr.Slider(0.0, 10.0, label="Bám mô tả: màu, chi tiết (CFG)", value=7.5, step=0.1,
                                                     info="Thấp: tự do hơn, dễ lệch mô tả.")
                                slat_steps = gr.Slider(1, 50, label="Số bước: màu, chi tiết", value=25, step=1,
                                                       info="Nhiều bước chậm hơn.")
                            simplify = gr.Slider(0.9, 0.98, label="Mức giản lược lưới", value=0.95, step=0.01,
                                                 info="Cao: file .glb nhẹ hơn, bề mặt kém chi tiết hơn.")
                            texture_size = gr.Dropdown([512, 1024, 2048], value=1024, label="Độ phân giải ảnh bề mặt",
                                                       info="Cao: nét hơn, file nặng hơn, tạo lâu hơn.")
                            reset_btn = gr.Button("Khôi phục mặc định", size="sm")
                        run_btn = gr.Button("Tạo các biến thể", variant="primary")
                        gr.Examples(examples=EXAMPLES, inputs=[obj, style, color, material, details], label="Ví dụ")
                    with gr.Column(scale=1):
                        gallery = gr.Gallery(label="Các biến thể (bấm để chọn)", columns=2, height=360,
                                             object_fit="contain", allow_preview=False)
                        status = gr.Markdown("Chưa có kết quả.")
                        model3d = gr.Model3D(label="Mô hình 3D (kéo chuột để xoay, lăn để phóng to)", height=460,
                                             clear_color=(0.9, 0.9, 0.9, 1.0))
                        with gr.Row():
                            download = gr.DownloadButton("Tải xuống .glb", interactive=False)
                            add_btn = gr.Button("Thêm vào phòng", variant="secondary")
                        add_status = gr.Markdown("")

                pin = [obj, style, color, material, details, manual, manual_text]
                for c in pin:
                    c.change(preview_prompt, pin, prompt_box)
                manual.change(lambda m: gr.update(visible=m), manual, manual_text)
                gen_done = run_btn.click(generate, pin + [n_var, seed, randomize, ss_steps, ss_cfg, slat_steps, slat_cfg,
                                                          simplify, texture_size],
                                         [gallery, model3d, download, status, seed])
                reset_btn.click(lambda: (7.5, 25, 7.5, 25, 0.95, 1024), None,
                                [ss_cfg, ss_steps, slat_cfg, slat_steps, simplify, texture_size])
                gallery.select(on_select, None, [model3d, download, status]).then(
                    load_pending, None, [model3d, download, status])
                # Gradio's 3D viewer can stay blank for the first model it receives: clear it and send it again.
                gen_done.then(lambda: None, None, model3d).then(current_model, None, model3d)

            with gr.Tab("Phòng thử") as room_tab:
                gr.Markdown("Các món bạn thêm được tự xếp vào phòng theo kích thước thật. Muốn đổi, sửa số trong bảng "
                            "rồi bấm **Cập nhật phòng**: *x, z* là vị trí tâm món đồ tính từ giữa phòng (mét), "
                            "ô nào bạn không sửa thì ứng dụng tự sắp lại.")
                with gr.Row():
                    floor_w = gr.Number(5.0, label="Rộng sàn (m)", minimum=2, maximum=12)
                    floor_d = gr.Number(4.0, label="Sâu sàn (m)", minimum=2, maximum=12)
                    two_walls = gr.Checkbox(True, label="Hai tường (sau + trái)")
                table = gr.Dataframe(headers=ROOM_COLUMNS + ["Xoá"],
                                     datatype=["str", "str", "number", "number", "number", "number", "str"],
                                     col_count=(7, "fixed"), static_columns=[0, 1, 6], interactive=True,
                                     label=f"Danh sách đồ trong phòng (bấm {TRASH} để xoá một món)",
                                     wrap=True)
                with gr.Row():
                    upd_btn = gr.Button("Cập nhật phòng", variant="primary")
                    clr_btn = gr.Button("Xoá hết")
                with gr.Row(visible=False, equal_height=True) as confirm_row:
                    confirm_text = gr.Markdown("")
                    yes_btn = gr.Button("Xoá", variant="stop", size="sm")
                    no_btn = gr.Button("Huỷ", size="sm")
                del_name = gr.State(None)  # item waiting for confirmation
                room_status = gr.Markdown("")
                room3d = gr.Model3D(label="Phòng (kéo chuột để xoay, WebGL)", height=520,
                                    clear_color=(0.95, 0.95, 0.95, 1.0))
                room_dl = gr.DownloadButton("Tải room.glb", interactive=False)

        add_btn.click(add_to_room, [items_state], [items_state, table, add_status]).then(lambda: {}, None, auto_state)
        upd_btn.click(build_room, [items_state, table, floor_w, floor_d, two_walls, auto_state],
                      [room3d, room_dl, table, room_status, auto_state])
        # Model3D given a new value while its tab is hidden stays blank (Babylon canvas has size 0): rebuild on tab select
        room_tab.select(build_room, [items_state, table, floor_w, floor_d, two_walls, auto_state],
                        [room3d, room_dl, table, room_status, auto_state])
        clr_btn.click(clear_room, None, [items_state, table, room3d, room_dl, room_status]).then(lambda: {}, None, auto_state)
        table.select(ask_remove, [table], [del_name, confirm_row, confirm_text])
        yes_btn.click(remove_confirmed, [del_name, items_state, table, floor_w, floor_d, two_walls, auto_state],
                      [items_state, room3d, room_dl, table, room_status, auto_state, confirm_row])
        for ev in (no_btn.click, clr_btn.click):
            ev(lambda: gr.update(visible=False), None, confirm_row)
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
