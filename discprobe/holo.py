"""Reproducible projects for the DVD multiview (hologram-like) writer.

A project records the model, the camera arc, how each view is placed on the disc, the
texture/lane encoding and the output paths.  It deliberately stores no raster: the
views are rendered again from the model before an ISO is written, so a project file
plus a model is enough to reproduce an image.

Paths are stored relative to the project file where possible.  `load()` resolves them
again, so a folder can be moved as a whole.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os

import numpy as np

from . import design as design_file
from . import imagedisc

VERSION = 1
VIEW_COUNTS = (2, 4, 8, 18)        # the burn order that is worth calibrating
MAX_VIEWS = 18
PATH_KEYS = (("model",), ("disc", "geo"), ("disc", "correction"),
             ("output", "views_dir"), ("output", "preview_dir"), ("output", "iso"))

DEFAULTS = {
    "version": VERSION,
    "model": "",
    "views": 18,
    "arc": {
        "start_deg": -35.0,
        "end_deg": 35.0,
        "distance_mm": 500.0,
        "height_mm": 0.0,
        "up_axis": "y",
        "orthographic": True,
    },
    "focus": {
        "focus_mm": 0.0,
        "parallax_mm": 12.0,
        "note": "positive = toward the viewer, negative = behind the disc",
    },
    "placement": {
        "x_mm": 0.0,
        "y_mm": 0.0,
        "size_mm": 92.0,
        "rotate_deg": 0.0,
    },
    "disc": {
        "media": "dvd",
        "r_min_mm": 24.5,
        "r_max_mm": 56.0,
        "dark": "A5",
        "light": "B9",
        "neutral": "AA",
        "geo": "latest",
        "correction": None,
        "allow_wide": False,
    },
    "render": {
        "size_px": 1024,
        "background": "white",
        "dither": "bayer8",
        "threshold": 0.5,
        "invert": False,
        "silhouette": False,
    },
    "encode": {
        "channel_map": "auto",     # auto: direct lanes to 16 views, banked for 17-18
        "lane_rotation": "auto",
        "unused_lane": "neutral",
        "seed": 1,
    },
    "output": {
        "views_dir": "holo/views",
        "preview_dir": "holo/preview",
        "iso": "iso/holo.iso",
    },
}

_BAYER8 = np.array((
    (0, 32, 8, 40, 2, 34, 10, 42),
    (48, 16, 56, 24, 50, 18, 58, 26),
    (12, 44, 4, 36, 14, 46, 6, 38),
    (60, 28, 52, 20, 62, 30, 54, 22),
    (3, 35, 11, 43, 1, 33, 9, 41),
    (51, 19, 59, 27, 49, 17, 57, 25),
    (15, 47, 7, 39, 13, 45, 5, 37),
    (63, 31, 55, 23, 61, 29, 53, 21),
), dtype=np.float64)


def new_project(model: str, views: int = 18, **sections) -> dict:
    """A fresh project with defaults, overridden by e.g. arc=dict(start_deg=-30)."""
    project = copy.deepcopy(DEFAULTS)
    project["model"] = str(model)
    project["views"] = int(views)
    for name, values in sections.items():
        if values is None:
            continue
        if name not in project or not isinstance(project[name], dict):
            raise ValueError(f"unknown holo project section {name!r}")
        project[name].update({key: value for key, value in values.items() if value is not None})
    warnings = validate(project)
    for warning in warnings:
        print(f"holo: {warning}")
    return project


def _get(project: dict, keys: tuple[str, ...]):
    value = project
    for key in keys:
        value = value[key]
    return value


def _set(project: dict, keys: tuple[str, ...], value) -> None:
    for key in keys[:-1]:
        project = project[key]
    project[keys[-1]] = value


def _relative(path: str, base: str) -> str:
    if not path or path.lower() in ("latest", "pick"):
        return path
    try:
        return os.path.relpath(os.path.abspath(path), base).replace(os.sep, "/")
    except ValueError:          # another Windows drive
        return os.path.abspath(path).replace(os.sep, "/")


def save(project: dict, path: str) -> None:
    """Save with paths relative to the project, so the folder can be moved."""
    validate(project)
    base = os.path.dirname(os.path.abspath(path))
    data = copy.deepcopy(project)
    for keys in PATH_KEYS:
        value = _get(data, keys)
        if isinstance(value, str):
            _set(data, keys, _relative(value, base))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(temporary, path)


def load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            project = json.load(fh)
    except OSError as e:
        raise ValueError(f"cannot read the holo project {path}: {e}") from None
    except ValueError:
        raise ValueError(f"{path} is not a holo project (it is not JSON)") from None
    if not isinstance(project, dict):
        raise ValueError(f"{path} is not a holo project")
    warnings = validate(project)
    for warning in warnings:
        print(f"holo: {warning}")
    base = os.path.dirname(os.path.abspath(path))
    for keys in PATH_KEYS:
        value = _get(project, keys)
        if isinstance(value, str) and value and value.lower() not in ("latest", "pick") and not os.path.isabs(value):
            _set(project, keys, os.path.normpath(os.path.join(base, value)))
    return project


def _number(section: dict, name: str, where: str, low: float | None = None,
            high: float | None = None) -> float:
    value = section.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: {name} must be a finite number")
    value = float(value)
    if low is not None and value < low:
        raise ValueError(f"{where}: {name} must be at least {low}")
    if high is not None and value > high:
        raise ValueError(f"{where}: {name} must be at most {high}")
    return value


def _texture(spec: str, where: str) -> str:
    if not isinstance(spec, str) or not spec:
        raise ValueError(f"{where}: a texture must be a string")
    try:
        imagedisc.texture_bytes(spec, np.zeros(1, dtype=np.int64))
    except (ValueError, TypeError, IndexError) as e:
        raise ValueError(f"{where}: {spec!r} is not a texture ({e})") from None
    return spec


def validate(project: dict) -> list[str]:
    """Check a project; return warnings for choices that are legal but unlikely to burn well."""
    warnings: list[str] = []
    if not isinstance(project, dict) or project.get("version") != VERSION:
        raise ValueError(f"this is holo project version {project.get('version') if isinstance(project, dict) else None}; "
                         f"this disc-probe reads version {VERSION}")
    for name in ("model", "arc", "focus", "placement", "disc", "render", "encode", "output"):
        if name not in project:
            raise ValueError(f"holo project has no {name!r} section")
    if not isinstance(project["model"], str) or not project["model"]:
        raise ValueError("holo project needs the path of a .glb, .gltf or .obj model")
    views = project["views"]
    if isinstance(views, bool) or not isinstance(views, int) or not 2 <= views <= MAX_VIEWS:
        raise ValueError(f"views must be a whole number from 2 to {MAX_VIEWS}")
    if views not in VIEW_COUNTS:
        warnings.append(f"{views} views is allowed, but 2, 4, 8 and 18 are the calibrated test counts")
    arc = project["arc"]
    start = _number(arc, "start_deg", "arc", -180.0, 180.0)
    end = _number(arc, "end_deg", "arc", -180.0, 180.0)
    if start >= end:
        raise ValueError("arc: start_deg must be less than end_deg")
    _number(arc, "distance_mm", "arc", 1.0)
    _number(arc, "height_mm", "arc")
    if arc.get("up_axis") not in ("x", "y", "z"):
        raise ValueError("arc: up_axis must be x, y or z")
    if not isinstance(arc.get("orthographic"), bool):
        raise ValueError("arc: orthographic must be true or false")
    focus = project["focus"]
    _number(focus, "focus_mm", "focus")
    _number(focus, "parallax_mm", "focus")
    place = project["placement"]
    _number(place, "x_mm", "placement")
    _number(place, "y_mm", "placement")
    size = _number(place, "size_mm", "placement", 1.0)
    _number(place, "rotate_deg", "placement")
    disc = project["disc"]
    if disc.get("media") != "dvd":
        raise ValueError("the first holo writer makes DVD images only; use media 'dvd'")
    r_min = _number(disc, "r_min_mm", "disc", 24.5)
    r_max = _number(disc, "r_max_mm", "disc", r_min + 1.0)
    if r_max > 57.6:
        if disc.get("allow_wide") is not True:
            raise ValueError(f"disc: r_max_mm {r_max:g} is past the usual 57.6 mm drawable radius; "
                             "set allow_wide to true only for a measured disc that really goes further")
        warnings.append(f"drawing out to {r_max:g} mm; this needs a geometry that reaches that far")
    for name in ("dark", "light", "neutral"):
        _texture(disc.get(name), f"disc.{name}")
    if disc.get("geo") is not None and not isinstance(disc["geo"], str):
        raise ValueError("disc: geo must be a path, 'latest', 'pick' or null")
    if disc.get("correction") is not None and not isinstance(disc["correction"], str):
        raise ValueError("disc: correction must be a path or null")
    render = project["render"]
    if isinstance(render.get("size_px"), bool) or not isinstance(render.get("size_px"), int) \
            or render["size_px"] < 64:
        raise ValueError("render: size_px must be a whole number of at least 64")
    if render.get("background") not in ("white", "black"):
        raise ValueError("render: background must be white or black")
    if render.get("dither") not in ("none", "bayer8"):
        raise ValueError("render: dither must be none or bayer8")
    _number(render, "threshold", "render", 0.01, 0.99)
    for name in ("invert", "silhouette"):
        if not isinstance(render.get(name), bool):
            raise ValueError(f"render: {name} must be true or false")
    encode = project["encode"]
    if encode.get("channel_map") not in ("auto", "lane", "banked"):
        raise ValueError("encode: channel_map must be auto, lane or banked")
    if encode.get("lane_rotation") not in ("auto", "rotate"):
        raise ValueError("encode: lane_rotation must be auto or rotate")
    if encode.get("unused_lane") not in ("neutral", "light", "dark"):
        raise ValueError("encode: unused_lane must be neutral, light or dark")
    seed = encode.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("encode: seed must be a whole number")
    output = project["output"]
    for name in ("views_dir", "preview_dir", "iso"):
        if not isinstance(output.get(name), str) or not output[name]:
            raise ValueError(f"output: {name} must be a path")
    reach = max(abs(place["x_mm"]), abs(place["y_mm"])) + size / 2
    if reach > 57.6:
        warnings.append(f"the view reaches about {reach:.1f} mm from the centre, past the usual drawable radius")
    return warnings


def project_sha256(project: dict) -> str:
    """A stable id for the settings that went into an ISO."""
    text = json.dumps(project, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shift_for_focus(gray: np.ndarray, index: int, project: dict) -> np.ndarray:
    """Move a view sideways by focus + parallax, in disc millimetres converted to pixels."""
    from PIL import Image
    count = project["views"]
    ordered = 0.0 if count <= 1 else 2.0 * index / (count - 1) - 1.0
    mm = project["focus"]["parallax_mm"] * ordered + project["focus"]["focus_mm"]
    shift = mm * project["render"]["size_px"] / project["placement"]["size_mm"]
    if abs(shift) < 0.01:
        return gray
    fill = 255 if project["render"]["background"] == "white" else 0
    image = Image.fromarray(gray)
    return np.asarray(image.transform(image.size, Image.AFFINE, (1, 0, -shift, 0, 1, 0),
                                      fillcolor=fill))


def dither(gray: np.ndarray, project: dict) -> np.ndarray:
    """Ordered 8x8 dither, so grey shading becomes a stable dark/light pattern."""
    if project["render"]["dither"] == "none":
        return gray
    size = gray.shape[0]
    offset = ((_BAYER8 + 0.5) / 64.0 - 0.5) * 48.0
    tiles = np.tile(offset, (size // 8 + 1, size // 8 + 1))[:size, :size]
    return np.clip(gray.astype(np.float64) + tiles, 0, 255).astype(np.uint8)


def view_mask(project: dict, gray: np.ndarray, index: int) -> np.ndarray:
    """One 6000 x 6000 boolean disc design (True = dark) for a rendered view."""
    if gray.ndim != 2 or gray.shape[0] != gray.shape[1]:
        raise ValueError("a holo view must be a square grey image")
    size = project["render"]["size_px"]
    if gray.shape != (size, size):
        raise ValueError(f"a holo view must be {size} x {size} pixels")
    from PIL import Image
    shifted = shift_for_focus(gray, index, project)
    dithered = dither(shifted, project)
    place = project["placement"]
    render = project["render"]
    key = f"view_{index:02d}"
    source = design_file.Source(Image.fromarray(dithered), None, dithered.shape)
    layer = design_file.Layer(key, place["x_mm"], place["y_mm"], place["size_mm"],
                              place["rotate_deg"], render["threshold"], render["invert"])
    mask = design_file.render(design_file.Project([layer]), size=imagedisc.SIZE, sources={key: source})
    return imagedisc.clear_inside(mask, project["disc"]["r_min_mm"])


def packed_masks(project: dict, images: list[np.ndarray]) -> list[np.ndarray]:
    """Disc designs packed one bit per cell, in the order the views are numbered."""
    if len(images) != project["views"]:
        raise ValueError(f"expected {project['views']} views, got {len(images)}")
    return [pack_mask(view_mask(project, image, index)) for index, image in enumerate(images)]


def pack_mask(mask: np.ndarray) -> np.ndarray:
    """36 MB of bool becomes 4.5 MB of uint8; bit 7 of byte 0 is cell (0, 0)."""
    if mask.shape != (imagedisc.SIZE, imagedisc.SIZE) or mask.dtype != bool:
        raise ValueError(f"a view mask must be {imagedisc.SIZE} x {imagedisc.SIZE} boolean cells")
    return np.packbits(mask, axis=1)


def unpack_mask(packed: np.ndarray) -> np.ndarray:
    """The inverse of pack_mask, for tests and previews."""
    if packed.shape != (imagedisc.SIZE, imagedisc.SIZE // 8) or packed.dtype != np.uint8:
        raise ValueError("not a packed holo view mask")
    return np.unpackbits(packed, axis=1).astype(bool)
