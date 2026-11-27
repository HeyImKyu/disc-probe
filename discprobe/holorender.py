"""Draw the viewpoints for a holo project without a GPU, Blender or a GUI.

OBJ, glTF and GLB are read here for the common triangle-mesh case; trimesh is used as a
fallback when it is installed and the small reader cannot handle a file.  Rendering is a
software z-buffer with simple Lambert shading: it is meant to show the parallax before a
disc is burned, not to win a rendering contest.
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
from dataclasses import dataclass

import numpy as np

from . import holo

_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_ACCESSOR_DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


@dataclass
class Mesh:
    vertices: np.ndarray       # (V, 3), float
    faces: np.ndarray          # (F, 3), indices into vertices


def synthetic_mesh() -> Mesh:
    """A cube for tests and for trying the pipeline without a model file."""
    v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)
    f = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                  (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)], dtype=np.int64)
    return Mesh(v, f)


def _read_obj(path: str) -> Mesh:
    vertices: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f" and len(parts) >= 4:
                indices = []
                for token in parts[1:]:
                    raw = int(token.split("/")[0])
                    index = raw - 1 if raw > 0 else len(vertices) + raw
                    if index < 0 or index >= len(vertices):
                        raise ValueError("a face refers to a vertex the OBJ file does not have")
                    indices.append(index)
                for i in range(1, len(indices) - 1):
                    faces.append((indices[0], indices[i], indices[i + 1]))
    if not vertices or not faces:
        raise ValueError("the OBJ file has no triangles")
    return Mesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def _buffer_uri(uri: str, base: str, binary: bytes) -> bytes:
    if not uri:
        if binary:
            return binary
        raise ValueError("a glTF buffer has no data")
    if uri.startswith("data:"):
        head, _, payload = uri.partition(",")
        if not head.endswith(";base64"):
            raise ValueError("a glTF data: buffer is not base64")
        return base64.b64decode(payload)
    if binary:
        raise ValueError("a GLB buffer has an external URI")
    return open(os.path.join(base, uri), "rb").read()


def _glb_chunks(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a GLB file")
    version, _ = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"GLB version {version} is not supported")
    chunks, at = [], 12
    while at + 8 <= len(data):
        size, kind = struct.unpack_from("<I4s", data, at)
        at += 8
        chunks.append((kind, data[at:at + size]))
        at += size
    text = next((c for k, c in chunks if k == b"JSON"), None)
    binary = next((c for k, c in chunks if k == b"BIN\x00"), b"")
    if text is None:
        raise ValueError("the GLB file has no JSON chunk")
    return json.loads(text.decode("utf-8").rstrip("\x00 \r\n\t")), binary


def _accessor(gltf: dict, buffers: list[bytes], index: int) -> np.ndarray:
    acc = gltf["accessors"][index]
    components = _COMPONENTS.get(acc.get("type", "SCALAR"))
    kind = _ACCESSOR_DTYPES.get(acc.get("componentType"))
    if components is None or kind is None:
        raise ValueError(f"unsupported glTF accessor {acc.get('type')}/{acc.get('componentType')}")
    dtype = np.dtype(kind)
    view = gltf["bufferViews"][acc["bufferView"]]
    buffer = buffers[view.get("buffer", 0)]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    stride = view.get("byteStride")
    if stride is None or stride == components * dtype.itemsize:
        return np.frombuffer(buffer, dtype=dtype, count=count * components, offset=start).reshape(count, components)
    return np.ndarray((count, components), dtype=dtype, buffer=buffer, offset=start,
                      strides=(stride, dtype.itemsize))


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T   # glTF is column-major
    matrix = np.eye(4)
    if "translation" in node:
        matrix[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = (float(v) for v in node["rotation"])
        matrix[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    if "scale" in node:
        matrix[:3, :3] *= np.asarray(node["scale"], dtype=np.float64)
    return matrix


def _read_gltf(path: str) -> Mesh:
    with open(path, "rb") as fh:
        data = fh.read()
    ext = os.path.splitext(path)[1].lower()
    binary = b""
    if ext == ".glb":
        gltf, binary = _glb_chunks(data)
    else:
        gltf = json.loads(data.decode("utf-8"))
    base = os.path.dirname(os.path.abspath(path))
    buffers = [_buffer_uri(b.get("uri", ""), base, binary) for b in gltf.get("buffers", [])]
    nodes = gltf.get("nodes", [])
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []

    def visit(index: int, parent: np.ndarray, seen: tuple[int, ...]) -> None:
        if index in seen or not 0 <= index < len(nodes):
            return
        node = nodes[index]
        matrix = parent @ _node_matrix(node)
        if "mesh" in node and 0 <= node["mesh"] < len(gltf.get("meshes", [])):
            for primitive in gltf["meshes"][node["mesh"]].get("primitives", []):
                if primitive.get("mode", 4) != 4 or "POSITION" not in primitive.get("attributes", {}):
                    continue
                local = _accessor(gltf, buffers, primitive["attributes"]["POSITION"])
                if "indices" in primitive:
                    indices = _accessor(gltf, buffers, primitive["indices"])[:, 0].astype(np.int64)
                else:
                    indices = np.arange(len(local), dtype=np.int64)
                if len(indices) < 3 or len(indices) % 3:
                    raise ValueError("a glTF triangle primitive has a partial triangle")
                moved = local[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
                faces.append(indices.reshape(-1, 3))
                vertices.append(moved)
        for child in node.get("children", []):
            visit(int(child), matrix, (*seen, index))

    scenes = gltf.get("scenes", [])
    if scenes:
        roots = scenes[gltf.get("scene", 0)].get("nodes", [])
    else:
        roots = range(len(nodes))
    for root in roots:
        visit(int(root), np.eye(4), ())
    if not vertices:
        raise ValueError("the glTF file has no triangle mesh")
    offsets, start = [], 0
    for part in vertices:
        offsets.append(start)
        start += len(part)
    mesh_faces = np.vstack([f + offset for f, offset in zip(faces, offsets)])
    return Mesh(np.vstack(vertices), mesh_faces)


def _read_trimesh(path: str) -> Mesh:
    try:
        import trimesh
    except ImportError:
        raise ValueError(f"cannot read {path}: this format needs trimesh "
                         "(python -m pip install trimesh)") from None
    try:
        loaded = trimesh.load(path, force="mesh")
    except Exception as e:                                   # noqa: BLE001 - optional third-party loader
        raise ValueError(f"trimesh cannot read {path}: {e}") from None
    parts = loaded.geometry.values() if isinstance(loaded, trimesh.Scene) else [loaded]
    vertices, faces, start = [], [], 0
    for part in parts:
        if not hasattr(part, "vertices") or not hasattr(part, "faces"):
            continue
        vertices.append(np.asarray(part.vertices, dtype=np.float64))
        faces.append(np.asarray(part.faces, dtype=np.int64) + start)
        start += len(part.vertices)
    if not vertices:
        raise ValueError(f"trimesh found no mesh in {path}")
    return Mesh(np.vstack(vertices), np.vstack(faces))


def load_mesh(path: str) -> Mesh:
    if not os.path.isfile(path):
        raise ValueError(f"no model at {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".obj", ".glb", ".gltf"):
        try:
            return _read_obj(path) if ext == ".obj" else _read_gltf(path)
        except (ValueError, KeyError, IndexError, TypeError, OSError) as e:
            try:
                return _read_trimesh(path)
            except ValueError:
                raise ValueError(f"cannot read {path}: {e}; install trimesh for more mesh formats") from None
    return _read_trimesh(path)


def normalize_mesh(mesh: Mesh) -> Mesh:
    """Centre on the bounding box and scale the longest side to two units."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3 or not len(faces):
        raise ValueError("the model has no triangle mesh")
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    span = float(extent.max())
    if not np.isfinite(span) or span <= 0:
        raise ValueError("the model has no size")
    vertices = vertices - (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    return Mesh(vertices * (2.0 / span), faces)


def _camera(up_axis: str, angle_deg: float, distance: float, height: float):
    up = np.zeros(3)
    up["xyz".index(up_axis)] = 1.0
    reference = np.array([0.0, 0.0, 1.0]) if abs(up[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    reference -= up * float(reference @ up)
    reference /= np.linalg.norm(reference)
    side = np.cross(up, reference)
    side /= np.linalg.norm(side)
    angle = math.radians(angle_deg)
    outward = reference * math.cos(angle) + side * math.sin(angle)
    eye = outward * distance + up * height
    forward = -outward
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)
    return eye, forward, right, camera_up


def render_view(mesh: Mesh, angle_deg: float, project: dict) -> np.ndarray:
    """One grey square: white background, shaded model in front of it."""
    size = project["render"]["size_px"]
    arc, place = project["arc"], project["placement"]
    scale = max(place["size_mm"] / 2, 1.0)
    eye, forward, right, camera_up = _camera(arc["up_axis"], angle_deg,
                                             arc["distance_mm"] / scale, arc["height_mm"] / scale)
    relative = mesh.vertices - eye
    depth = -(relative @ forward)
    x, y = relative @ right, relative @ camera_up
    if not arc["orthographic"]:
        perspective = arc["distance_mm"] / scale / np.maximum(depth, 0.1)
        x, y = x * perspective, y * perspective
    extent = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), 0.5) * 1.12
    px = (x / extent * 0.5 + 0.5) * (size - 1)
    py = (0.5 - y / extent * 0.5) * (size - 1)

    background = 255 if project["render"]["background"] == "white" else 0
    image = np.full((size, size), background, dtype=np.uint8)
    zbuf = np.full((size, size), np.inf)
    light = (-forward * 0.8 + camera_up * 0.5 - right * 0.3)
    light /= np.linalg.norm(light)
    for face in mesh.faces:
        a, b, c = (int(i) for i in face)
        ax, ay, az = px[a], py[a], depth[a]
        bx, by, bz = px[b], py[b], depth[b]
        cx, cy, cz = px[c], py[c], depth[c]
        x0, x1 = max(0, int(math.floor(min(ax, bx, cx)))), min(size - 1, int(math.ceil(max(ax, bx, cx))))
        y0, y1 = max(0, int(math.floor(min(ay, by, cy)))), min(size - 1, int(math.ceil(max(ay, by, cy))))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-12:
            continue
        w0 = ((by - cy) * (xx - cx) + (cx - bx) * (yy - cy)) / denominator
        w1 = ((cy - ay) * (xx - cx) + (ax - cx) * (yy - cy)) / denominator
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * az + w1 * bz + w2 * cz
        region = zbuf[y0:y1 + 1, x0:x1 + 1]
        nearer = inside & (z < region)
        if not nearer.any():
            continue
        region[nearer] = z[nearer]
        if project["render"]["silhouette"]:
            shade = 0 if background == 255 else 255
        else:
            normal = np.cross(mesh.vertices[b] - mesh.vertices[a], mesh.vertices[c] - mesh.vertices[a])
            length = np.linalg.norm(normal)
            lambert = max(0.0, float(normal @ light) / length) if length else 0.0
            shade = round(35 + 90 * (0.25 + 0.75 * lambert)) if background == 255 \
                else round(150 + 80 * (0.25 + 0.75 * lambert))
        image[y0:y1 + 1, x0:x1 + 1][nearer] = shade
    return image


def contact_sheet(images: list[np.ndarray], path: str | None = None,
                  cols: int | None = None) -> object:
    """Numbered thumbnails of the viewpoints, saved beside the view PNGs."""
    from PIL import Image, ImageDraw
    if not images:
        raise ValueError("there are no views for a contact sheet")
    cols = cols or min(6, len(images))
    cell = min(256, images[0].shape[0])
    rows = math.ceil(len(images) / cols)
    white = images[0][0, 0] > 127
    sheet = Image.new("L", (cols * cell, rows * cell), 255 if white else 0)
    draw = ImageDraw.Draw(sheet)
    for i, gray in enumerate(images):
        thumb = Image.fromarray(gray).resize((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * cell
        sheet.paste(thumb, (x, y))
        draw.rectangle((x, y, x + 30, y + 13), fill=255 if white else 0)
        draw.text((x + 2, y + 1), f"{i:02d}", fill=0 if white else 255)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sheet.save(path)
    return sheet


def render_views(project: dict, log=print) -> list[np.ndarray]:
    """Render every view into project['output']['views_dir'] and make the contact sheet."""
    from PIL import Image
    holo.validate(project)
    mesh = normalize_mesh(load_mesh(project["model"]))
    count = project["views"]
    folder = project["output"]["views_dir"]
    os.makedirs(folder, exist_ok=True)
    angles = np.linspace(project["arc"]["start_deg"], project["arc"]["end_deg"], count)
    images = []
    for index, angle in enumerate(angles):
        gray = render_view(mesh, float(angle), project)
        path = os.path.join(folder, f"view_{index:02d}.png")
        Image.fromarray(gray).save(path)
        images.append(gray)
        log(f"  view {index + 1}/{count}: {angle:+.1f} deg -> {path}")
    sheet = os.path.join(folder, "contact_sheet.png")
    contact_sheet(images, sheet)
    log(f"contact sheet: {os.path.abspath(sheet)}")
    return images
