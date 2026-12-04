"""Test local (CPU, khong can torch/gradio) cho compose_prompt va compose_room cua app.py.

Chay (tu thu muc goc repo): python tests/test_app_local.py   (can numpy + trimesh)
"""
import os
import sys
import tempfile

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import app  # noqa: E402  (torch/gradio are imported lazily, so this works without a GPU)


def test_prompt():
    assert app.compose_prompt("Ghế bành", "Bắc Âu: đơn giản, chân gỗ sáng", "Xanh lá", "Gỗ sồi (màu sáng)", "velvet cushion") == \
        "A green armchair made of oak wood, simple clean lines, slim light wood legs, velvet cushion."
    assert app.compose_prompt("Bình hoa") == "A vase."
    assert app.compose_prompt("Đèn bàn", "Công nghiệp: khung sắt đen", "(không)", "(không)", "") == "A table lamp, black metal frame, raw industrial look."
    assert app.compose_prompt("Thảm", app.NONE, "Be / kem", "Mây đan", " round,  ") == "A beige rug made of rattan, round."
    assert app.compose_prompt("Ghế sofa", custom="  A  red sofa. ") == "A red sofa."
    for lab in app.OBJECTS:
        p = app.compose_prompt(lab, "Tân cổ điển: chạm khắc, uốn lượn", "Xanh navy", "Da", "tufted back, brass legs")
        assert len(p.split()) < 30, p  # CLIP 77 tokens is far away
    print("prompt ok")


def _glb(d, name, extents, up_tall=True):
    m = trimesh.creation.box(extents=extents)
    m.apply_translation([0.3, 0.2, -0.1])  # off-centre, not on floor: must be normalised
    p = os.path.join(d, name)
    trimesh.Scene(m).export(p)
    return p


def test_room():
    with tempfile.TemporaryDirectory() as d:
        sofa = _glb(d, "sofa.glb", [1.0, 0.4, 0.5])
        lamp = _glb(d, "lamp.glb", [0.2, 1.0, 0.2])
        chairs = [_glb(d, f"chair{i}.glb", [0.5, 0.6, 0.5]) for i in range(3)]
        rug = _glb(d, "rug.glb", [1.0, 0.3, 0.8])
        items = [dict(name="sofa", category="Ghế sofa", path=sofa),
                 dict(name="lamp", category="Đèn cây", path=lamp),
                 dict(name="rug", category="Thảm", path=rug, rot_deg=0)]
        items += [dict(name=f"chair{i}", category="Ghế ăn", path=p, rot_deg=30 * i) for i, p in enumerate(chairs)]
        items.append(dict(name="broken", category="Ghế ăn", path=os.path.join(d, "missing.glb")))
        out = os.path.join(d, "room.glb")
        scene, rows, warn = app.compose_room(items, 5, 4, walls=2, out_path=out)
        assert os.path.getsize(out) > 0 and len(rows) == 6 and any("broken" in w for w in warn), (rows, warn)
        by = {r[0]: r for r in rows}
        assert by["sofa"][2] == 2.1 and by["lamp"][2] == 1.6

        sc2 = trimesh.load(out, force="scene")
        geoms = {k: g for k, g in sc2.geometry.items()}
        # sizes / floor contact (look at bounds per item in the in-memory scene)
        boxes = {}
        for node in scene.graph.nodes_geometry:
            T, gname = scene.graph[node]
            b = scene.geometry[gname].copy()
            b.apply_transform(T)
            boxes[node] = b.bounds
        for n in ("sofa_0", "lamp_0", "chair0_0", "rug_0"):
            assert abs(boxes[n][0][1]) < 1e-6, (n, boxes[n])  # stands on floor (min-y == 0)
        assert abs(np.ptp([boxes["sofa_0"][0][1], boxes["sofa_0"][1][1]]) - (0.4 / 1.0) * 2.1) < 1e-6  # uniform scale of max extent
        assert abs(boxes["lamp_0"][1][1] - 1.6) < 1e-6  # height of floor lamp
        assert abs(boxes["chair1_0"][1][1] - 0.9) < 1e-6
        rugsz = boxes["rug_0"][1] - boxes["rug_0"][0]
        assert abs(rugsz[1] - 0.02) < 1e-6 and abs(rugsz[0] - 2.0) < 1e-6
        # no overlap among non-rug items, all inside the floor
        names = ["sofa_0", "lamp_0", "chair0_0", "chair1_0", "chair2_0"]
        for i, a in enumerate(names):
            A = boxes[a]
            assert A[0][0] >= -2.5 - 1e-6 and A[1][0] <= 2.5 + 1e-6 and A[0][2] >= -2 - 1e-6 and A[1][2] <= 2 + 1e-6, a
            for b in names[i + 1:]:
                B = boxes[b]
                ov = A[0][0] < B[1][0] and A[1][0] > B[0][0] and A[0][2] < B[1][2] and A[1][2] > B[0][2]
                assert not ov, (a, b, A, B)
        # manual override: x, z centre respected
        _, rows2, _ = app.compose_room([dict(name="s", category="Ghế sofa", path=sofa, x=1.0, z=-1.0)], out_path=None)
        assert rows2[0][4] == 1.0 and rows2[0][5] == -1.0
        # overflow warning
        many = [dict(name=f"b{i}", category="Giường", path=sofa) for i in range(8)]
        _, _, w3 = app.compose_room(many, 5, 4)
        assert any("không còn chỗ" in w for w in w3)
    print("room ok")


def test_layout():
    """Smart layout: seating/storage at walls, coffee table 0.45 m in front, lamp beside sofa, rug under group, decor in corners."""
    with tempfile.TemporaryDirectory() as d:
        g = lambda n, e: _glb(d, n + ".glb", e)
        items = [dict(name="vase", category="Bình hoa", path=g("vase", [0.2, 0.4, 0.2])),
                 dict(name="rug", category="Thảm", path=g("rug", [1, 0.1, 1])),
                 dict(name="lamp", category="Đèn cây", path=g("lamp", [0.2, 1.0, 0.2])),
                 dict(name="table", category="Bàn cà phê", path=g("table", [1.0, 0.4, 0.6])),
                 dict(name="wardrobe", category="Tủ quần áo", path=g("wardrobe", [1.0, 2.0, 0.5])),
                 dict(name="sofa", category="Ghế sofa", path=g("sofa", [1.0, 0.4, 0.5])),
                 dict(name="plant", category="Chậu cây", path=g("plant", [0.4, 0.8, 0.4]))]
        scene, rows, warn = app.compose_room(items, 5, 4, walls=2)
        assert not warn, warn
        by = {r[0]: r for r in rows}
        bb = {}
        for node in scene.graph.nodes_geometry:
            T, gn = scene.graph[node]
            b = scene.geometry[gn].copy()
            b.apply_transform(T)
            bb[node.rsplit("_", 1)[0]] = b.bounds
        # seating + storage touch the back wall (z = -2 + 0.05)
        assert abs(bb["sofa"][0][2] - (-1.95)) < 1e-6 and abs(bb["wardrobe"][0][2] - (-1.95)) < 1e-6
        # coffee table: centred-x in front of the sofa, gap 0.45 m
        gap = bb["table"][0][2] - bb["sofa"][1][2]
        assert abs(gap - 0.45) < 1e-6, gap
        assert abs(by["table"][4] - by["sofa"][4]) < 1e-6
        # lamp beside the sofa end, back flush with the sofa back
        lamp = bb["lamp"]
        assert (lamp[0][0] >= bb["sofa"][1][0] or lamp[1][0] <= bb["sofa"][0][0]) and abs(lamp[0][2] - bb["sofa"][0][2]) < 0.2
        # rug centred under sofa + table group
        gx = (min(bb["sofa"][0][0], bb["table"][0][0]) + max(bb["sofa"][1][0], bb["table"][1][0])) / 2
        gz = (bb["sofa"][0][2] + bb["table"][1][2]) / 2
        assert abs(by["rug"][4] - gx) < 1e-6 and abs(by["rug"][5] - gz) < 1e-6, (by["rug"], gx, gz)
        # decor sits in a corner (touching two walls), the first free one
        for n in ("vase", "plant"):
            b = bb[n]
            cx = min(abs(b[0][0] + 2.5), abs(2.5 - b[1][0])) < 0.06
            cz = min(abs(b[0][2] + 2), abs(2 - b[1][2])) < 0.06
            assert cx and cz, (n, b)
        # without a sofa the rug goes to the room centre
        _, r2, _ = app.compose_room([dict(name="rug", category="Thảm", path=g("rug2", [1, 0.1, 1]))])
        assert r2[0][4] == 0.0 and r2[0][5] == 0.0
        # overflow on the back wall turns items to the left wall (rot 90) and keeps them inside the room
        wide = [dict(name=f"w{i}", category="Tủ TV", path=g(f"w{i}", [1, 0.5, 0.4])) for i in range(4)]
        _, r3, w3 = app.compose_room(wide, 5, 4)
        assert not w3 and any(r[3] == 90.0 for r in r3), (r3, w3)
    print("layout ok")


def test_resize_relayout():
    """Auto-filled coordinates must be recomputed when the room shrinks; user edits are kept (pulled inside)."""
    with tempfile.TemporaryDirectory() as d:
        sofa, lamp = _glb(d, "s.glb", [1.0, 0.4, 0.5]), _glb(d, "l.glb", [0.2, 1.0, 0.2])
        items = [dict(name="s", category="Ghế sofa", path=sofa), dict(name="l", category="Đèn cây", path=lamp)]
        table = [["s", "Ghế sofa", 2.1, 0, None, None], ["l", "Đèn cây", 1.6, 0, None, None]]
        specs = app.resolve_rows(items, table, {})
        _, rows, _ = app.compose_room(specs, 6, 5)
        auto = app.auto_values(specs, rows)
        again = app.resolve_rows(items, rows, auto)
        assert all(s["x"] is None and s["rot_deg"] is None for s in again), again
        _, small, warn = app.compose_room(again, 3, 3)
        assert not any("ngoài sàn" in w for w in warn), warn
        rows = [list(r) for r in small]
        rows[1][4], rows[1][5] = 9.0, 9.0  # user types a position far outside
        specs = app.resolve_rows(items, rows, app.auto_values(again, small))
        assert specs[1]["x"] == 9.0 and specs[0]["x"] is None
        _, fixed, warn = app.compose_room(specs, 3, 3)
        assert abs(fixed[1][4]) <= 1.5 and abs(fixed[1][5]) <= 1.5 and any("kéo vào trong" in w for w in warn)
    print("resize ok")


def test_mounted():
    """Pendant lamps hang from the ceiling; clocks / mirrors / paintings are on a wall, clear of tall furniture."""
    with tempfile.TemporaryDirectory() as d:
        box = _glb(d, "b.glb", [0.4, 0.4, 0.05])
        tall = _glb(d, "w.glb", [0.5, 1.0, 0.3])
        items = [dict(name="w", category="Tủ quần áo", path=tall), dict(name="c", category="Đồng hồ treo tường", path=box),
                 dict(name="m", category="Gương", path=box), dict(name="l", category="Đèn thả trần", path=tall)]
        scene, rows, warn = app.compose_room(items, 5, 4)
        b = {n: scene.geometry[f"{n}_0"].bounds for n in "wcml"}
        assert abs(b["l"][1][1] - 2.6) < 1e-6, b["l"]
        for n in "cm":
            assert b[n][0][1] > 0.5 and abs(b[n][0][2] + 2) < 0.02, (n, b[n])
            apart = any(b[n][1][i] <= b["w"][0][i] or b[n][0][i] >= b["w"][1][i] for i in (0, 1))
            assert apart, (n, b[n], b["w"])
        assert b["c"][1][0] <= b["m"][0][0] or b["c"][0][0] >= b["m"][1][0] or b["c"][0][1] >= b["m"][1][1]
        items[1].update(x=-2.4, z=0.5)  # typed near the left wall
        scene, _, _ = app.compose_room(items, 5, 4)
        assert abs(scene.geometry["c_0"].bounds[0][0] + 2.5) < 0.02
    print("mounted ok")


if __name__ == "__main__":
    test_mounted()
    test_resize_relayout()
    test_prompt()
    test_room()
    test_layout()
    print("ALL OK")
