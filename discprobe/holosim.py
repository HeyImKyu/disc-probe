"""Predicted views of a multiview disc, before anything is burned.

This is an idealised preview: it blends the rendered viewpoints the way a narrow viewing
slot might, and shows one view's placement on the disc.  It is not a measurement of a
burned DVD-RW and cannot predict its channel response or blur.
"""

from __future__ import annotations

import math
import os

import numpy as np

from . import holo, holorender, imagedisc


def load_views(project: dict, folder: str | None = None) -> list[np.ndarray]:
    """Read the PNGs written by `holo render`, in view order."""
    from PIL import Image
    folder = folder or project["output"]["views_dir"]
    images = []
    for index in range(project["views"]):
        path = os.path.join(folder, f"view_{index:02d}.png")
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("L")))
    size = project["render"]["size_px"]
    if any(image.shape != (size, size) for image in images):
        raise ValueError(f"rendered views must be {size} x {size} grey pixels")
    return images


def tilt_view(images: list[np.ndarray], project: dict, angle_deg: float,
              width_deg: float = 16.0) -> np.ndarray:
    """Blend nearby views around one direction; `width_deg` stands in for a viewing slit."""
    arc = project["arc"]
    if project["views"] < 2:
        raise ValueError("a tilt preview needs at least two views")
    angles = np.linspace(arc["start_deg"], arc["end_deg"], len(images))
    weight = np.exp(-0.5 * ((angles - angle_deg) / width_deg) ** 2)
    weight /= weight.sum()
    out = np.zeros(images[0].shape, dtype=np.float64)
    for value, image in zip(weight, images):
        out += value * image.astype(np.float64)
    return np.clip(out, 0, 255).astype(np.uint8)


def tilt_sheet(images: list[np.ndarray], project: dict, path: str,
               angles: int | list[float] = 7) -> object:
    """A row of predicted views at tilt angles across the camera arc."""
    from PIL import Image, ImageDraw
    arc = project["arc"]
    samples = (list(np.linspace(arc["start_deg"], arc["end_deg"], angles))
               if isinstance(angles, int) else list(angles))
    cell = min(256, images[0].shape[0])
    background = int(images[0][0, 0])
    sheet = Image.new("L", (len(samples) * cell, cell + 14), background)
    draw = ImageDraw.Draw(sheet)
    for index, angle in enumerate(samples):
        gray = tilt_view(images, project, float(angle))
        thumb = Image.fromarray(gray).resize((cell, cell))
        x = index * cell
        sheet.paste(thumb, (x, 0))
        draw.text((x + 3, cell + 1), f"{angle:+.0f} deg", fill=255 - background)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sheet.save(path)
    return sheet


def placement_preview(project: dict, image: np.ndarray, path: str, size: int = 1200) -> None:
    """The first view thresholded onto the disc, in the same style as image's preview."""
    mask = holo.view_mask(project, image, 0)
    imagedisc.preview(mask, path, size)


def preview(project: dict, images: list[np.ndarray] | None = None,
            folder: str | None = None) -> dict[str, str]:
    """Write predicted view PNGs, a tilt sheet, a contact sheet and disc placement."""
    from PIL import Image
    folder = folder or project["output"]["preview_dir"]
    os.makedirs(folder, exist_ok=True)
    if images is None:
        images = load_views(project)
    if len(images) != project["views"]:
        raise ValueError(f"expected {project['views']} views, got {len(images)}")
    paths = {}
    for index, gray in enumerate(images):
        path = os.path.join(folder, f"view_{index:02d}_predicted.png")
        Image.fromarray(gray).save(path)
        paths[f"view_{index:02d}"] = path
    paths["contact_sheet"] = os.path.join(folder, "contact_sheet.png")
    holorender.contact_sheet(images, paths["contact_sheet"])
    paths["tilt_sheet"] = os.path.join(folder, "tilt_sheet.png")
    tilt_sheet(images, project, paths["tilt_sheet"])
    paths["placement"] = os.path.join(folder, "placement.png")
    placement_preview(project, images[len(images) // 2], paths["placement"])
    return paths
