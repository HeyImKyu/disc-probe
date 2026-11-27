"""Hardware-free checks for the multiview (hologram-like) disc feature."""

from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import tempfile
from unittest import mock

import numpy as np

from . import imagedisc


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


def _packed(value: int) -> np.ndarray:
    return np.full((imagedisc.SIZE, imagedisc.SIZE // 8), value, dtype=np.uint8)


def run(c):
    from . import __main__ as cli, holo, holoencode, holorender, holosim, imagedisc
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
            if count == 2:
                preview_dir = os.path.join(folder, "preview")
                paths = holosim.preview(plan, images, preview_dir)
                c.check(all(os.path.isfile(path) for path in paths.values())
                        and os.path.basename(paths["tilt_sheet"]) == "tilt_sheet.png"
                        and len([p for p in paths if p.startswith("view_")]) == count,
                        "preview writes predicted views, a tilt sheet and disc placement")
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

    print("holo encoder: byte lanes, ISO and verification")
    u, v, bit_nm = 180518.4692643996, 5.591207637041575, 133.3
    light = np.zeros((6000, 6000 // 8), dtype=np.uint8)
    dark = np.full((6000, 6000 // 8), 255, dtype=np.uint8)
    group = holoencode.compose_groups([light, dark], u, v, bit_nm, 40, 1)[0]
    c.check(group[0] == 0xB9 and group[1] == 0xA5 and (group[2:16] == 0xAA).all(),
            "two views occupy the first two byte lanes, unused lanes stay neutral")
    c.check(holoencode.lane_map(4) == [0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
            and holoencode.lane_map(8)[8] == -1,
            "4 and 8 views use one fixed lane each")
    seen = set()
    for index in range(128):
        seen.update(holoencode.lane_map(18, index))
    c.check(seen == set(range(18)) and holoencode.lane_map(18, 0) != holoencode.lane_map(18, 1),
            "banked mapping covers all 18 views across groups")
    banked = holoencode.compose_groups([light] * 18, u, v, bit_nm, 40, 2,
                                       channel_map="banked")
    c.check(banked.shape == (2, 2048) and set(banked[0, :16]) == {0xB9},
            "18 views compose without crashing")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "holo.iso")
        spec_path = holoencode.write_holo_iso(path, [light, dark], u, v, bit_nm, 64,
                                             log=lambda *_: None)
        with open(spec_path, encoding="utf-8") as fh:
            spec = json.load(fh)
        c.check(spec["kind"] == "dvd-holo" and spec["view_count"] == 2
                and spec["total_sectors"] == 64, "the ISO writes a hologram spec")
        c.check(os.path.getsize(path) == 64 * 2048, "the small ISO has the expected size")
        c.check(not holoencode.verify_holo_iso(path, [light, dark], u, v, bit_nm, 64, samples=8),
                "sampled sectors descramble back to the composed lanes")

    print("holo CLI: nested commands")
    p, _, _ = cli._build_parser()
    for argv, func in ((["holo", "new", "--model", "m.glb"], cli.cmd_holo_new),
                       (["holo", "render", "--project", "p.json"], cli.cmd_holo_render),
                       (["holo", "preview", "--project", "p.json"], cli.cmd_holo_preview),
                       (["holo", "iso", "--project", "p.json", "--geo", "latest"], cli.cmd_holo_iso)):
        args = p.parse_args(argv)
        c.check(args.func is func, f"the CLI parses {' '.join(argv[:2])}")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "project.json")
        cli._main(["holo", "new", "--model", "models/character.glb", "--views", "4",
                   "--size-px", "64", "--output", path])
        saved = holo.load(path)
        c.check(saved["views"] == 4 and saved["render"]["size_px"] == 64,
                "holo new writes a project through the CLI")

    with tempfile.TemporaryDirectory() as folder:
        model = os.path.join(folder, "model.obj")
        _tiny_obj(model)
        path = os.path.join(folder, "project.json")
        views_dir = os.path.join(folder, "views")
        preview_dir = os.path.join(folder, "preview")
        with contextlib.redirect_stdout(io.StringIO()):
            cli._main(["holo", "new", "--model", model, "--views", "2",
                       "--size-px", "64", "--output", path])
            cli._main(["holo", "render", "--project", path, "--output", views_dir])
            cli._main(["holo", "preview", "--project", path, "--views-dir", views_dir,
                       "--output", preview_dir])
        c.check(os.path.isfile(os.path.join(views_dir, "view_00.png"))
                and os.path.isfile(os.path.join(views_dir, "contact_sheet.png"))
                and os.path.isfile(os.path.join(preview_dir, "tilt_sheet.png"))
                and os.path.isfile(os.path.join(preview_dir, "placement.png")),
                "holo render and preview run through the CLI")

    print("holo CLI: ISO handler arguments")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "project.json")
        cli._main(["holo", "new", "--model", "models/character.glb", "--views", "2",
                   "--size-px", "64", "--output", path])
        plan = holo.load(path)
        plan["output"]["preview_dir"] = os.path.join(folder, "preview")
        holo.save(plan, path)
        args = p.parse_args(["holo", "iso", "--project", path, "--geo", "latest",
                             "--output", os.path.join(folder, "holo.iso"), "--samples", "7"])
        fit = {"u": 180518.4692643996, "v": 5.591207637041575, "bit_nm_assumed": 133.3,
               "media": "dvd"}
        write = mock.Mock(return_value=os.path.join(folder, "holo.image.json"))
        verify = mock.Mock(return_value=[])
        quiet = contextlib.nullcontext()
        with mock.patch.object(cli, "_geo_fit", return_value=fit), \
                mock.patch.object(cli.ui, "writing", return_value=quiet), \
                mock.patch.object(cli.ui, "busy", return_value=quiet), \
                mock.patch.object(holorender, "render_views", return_value=[]), \
                mock.patch.object(holo, "packed_masks", return_value=[]), \
                mock.patch.object(holosim, "preview", return_value={}), \
                mock.patch.object(holoencode, "write_holo_iso", write), \
                mock.patch.object(holoencode, "verify_holo_iso", verify):
            cli.cmd_holo_iso(args)
        c.check(write.call_count == 1 and verify.call_count == 1,
                "holo iso writes and verifies an ISO through the CLI")
        call = verify.call_args.kwargs
        c.check(call["samples"] == 7 and call["bank_seed"] == 1 and call["seed"] == 3,
                "verification gets the sampling and bank seeds the writer used")
