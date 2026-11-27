"""Hardware-free checks for the multiview (hologram-like) disc feature."""

from __future__ import annotations

import os
import tempfile

import numpy as np


def run(c):
    from . import holo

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

    gray = np.full((64, 64), 255, dtype=np.uint8)
    try:
        holo.view_mask(project, gray, 0)
    except ValueError as e:
        c.check("1024 x 1024" in str(e), "a view of the wrong size is refused clearly")
    else:
        c.check(False, "a view of the wrong size is refused clearly")
