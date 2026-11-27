"""Hardware-free checks for the multiview (hologram-like) disc feature."""

from __future__ import annotations

import json
import os
import struct
import tempfile

import numpy as np


def _tiny_obj(path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3\nf 1 3 4\n")


def _tiny_glb(path: str) -> None:
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    binary = positions.tobytes() + indices.tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": positions.nbytes},
            {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": indices.nbytes},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0,
    }
    text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(binary))
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I4s", len(text), b"JSON"))
        fh.write(text)
        fh.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        fh.write(binary)


def run(c):
    from . import holo, holorender, imagedisc
    from PIL import Image

    print("holo project: a reproducible multiview plan")
    project = holo.new_project("models/character.glb", views=18)
    c.check(project["views"] == 18 and project["disc"]["media"] == "dvd",
            "a new project holds the DVD plan")
    c.check(len(holo.project_sha256(project)) == 64, "the plan has a reproducible sha256")

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "nested", "project.json")
        holo.save(project, path)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        c.check("models/character.glb" in text and '"views": 18' in text,
                "the saved file keeps the model path relative and the view count")
        loaded = holo.load(path)
        c.check(loaded["views"] == project["views"] and loaded["arc"] == project["arc"]
                and loaded["disc"]["dark"] == project["disc"]["dark"],
                "a saved project reads back with the same settings")

    for bad in (1, 19, 0):
        try:
            holo.new_project("x.glb", views=bad)
        except ValueError:
            c.check(True, f"{bad} views is refused")
        else:
            c.check(False, f"{bad} views is refused")
    for good in (2, 4, 8, 18):
        try:
            holo.new_project("x.glb", views=good)
        except ValueError as e:
            c.check(False, f"{good} views is accepted ({e})")
        else:
            c.check(True, f"{good} views is accepted")

    try:
        holo.new_project("x.glb", arc=dict(start_deg=40, end_deg=-40))
    except ValueError:
        c.check(True, "a backwards camera arc is refused")
    else:
        c.check(False, "a backwards camera arc is refused")

    print("holo renderer: viewpoint PNGs without a GPU")
    with tempfile.TemporaryDirectory() as folder:
        obj = os.path.join(folder, "model.obj")
        glb = os.path.join(folder, "model.glb")
        _tiny_obj(obj)
        _tiny_glb(glb)
        c.check(holorender.load_mesh(obj).faces.shape == (2, 3)
                and holorender.load_mesh(glb).faces.shape == (1, 3),
                "OBJ and GLB meshes load without trimesh")
        for count in (2, 4, 8, 18):
            plan = holo.new_project(obj, views=count, render=dict(size_px=64))
            views_dir = os.path.join(folder, f"views-{count}")
            plan["output"]["views_dir"] = views_dir
            images = holorender.render_views(plan, log=lambda *_: None)
            pngs = sorted(name for name in os.listdir(views_dir) if name.startswith("view_"))
            c.check(len(images) == count and len(pngs) == count
                    and all(image.shape == (64, 64) for image in images),
                    f"{count} views render as square grey images")
            with Image.open(os.path.join(views_dir, "view_00.png")) as first:
                c.check(first.size == (64, 64) and first.mode == "L", f"{count}: the PNG is 64 x 64 grey")
            c.check(os.path.isfile(os.path.join(views_dir, "contact_sheet.png")),
                    f"{count}: a contact sheet is written")
        asymmetric = holorender.Mesh(
            np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
            np.array([(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)], dtype=np.int64))
        angles = holo.new_project(obj, render=dict(size_px=96))
        spread = holorender.render_view(asymmetric, -35, angles)
        other = holorender.render_view(asymmetric, 35, angles)
        c.check(not np.array_equal(spread, other), "the camera arc really changes the view")

    print("holo masks: rendered views become disc cells")
    plan = holo.new_project("model.obj", views=2, render=dict(size_px=64))
    gray = np.full((64, 64), 255, dtype=np.uint8)
    gray[16:48, 16:48] = 0
    mask = holo.view_mask(plan, gray, 0)
    c.check(mask.shape == (imagedisc.SIZE, imagedisc.SIZE) and mask.dtype == bool,
            "a view mask is 6000 x 6000 boolean cells")
    packed = holo.pack_mask(mask)
    c.check(packed.shape == (imagedisc.SIZE, imagedisc.SIZE // 8)
            and np.array_equal(holo.unpack_mask(packed), mask),
            "packing a view mask round-trips")
    wrong = holo.new_project("model.obj", views=2)
    try:
        holo.view_mask(wrong, np.full((64, 64), 255, dtype=np.uint8), 0)
    except ValueError as e:
        c.check("1024 x 1024" in str(e), "a view of the wrong size is refused clearly")
    else:
        c.check(False, "a view of the wrong size is refused clearly")
