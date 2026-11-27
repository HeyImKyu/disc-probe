# DVD multiview (`holo`): 3D-like views from a model

`holo` is an additive CLI for making a **DVD-RW** ISO that places several rendered viewpoints of a 3D model around the disc's spiral. Tilt the finished disc in a narrow light and the views swap, giving a hologram-like parallax effect. It is a practical approximation, not a physical hologram or a clone of Blu-ray Holo Studio. **Blu-ray is out of scope** for this version.

All generation and tests are software-only: no drive, GPU or Blender is needed until you burn the ISO yourself.

## Install and dependencies

The renderer and encoder use the `numpy` and `Pillow` already used by `disc-probe`'s picture commands. OBJ, GLB and glTF are read by a small built-in triangle reader; `trimesh` is only an optional fallback for other mesh formats (`pip install trimesh`). Nothing here imports Blender or a GPU library.

## Quick start

```bash
# 1. Save a project. Every setting that affects the ISO is recorded here.
python -m discprobe holo new --model models/character.glb --views 2 --output holo/project.json

# 2. Render viewpoints; inspect holo/views/contact_sheet.png before spending a disc.
python -m discprobe holo render --project holo/project.json

# 3. Predict what tilting might look like; inspect holo/preview/tilt_sheet.png
#    and holo/preview/placement.png.
python -m discprobe holo preview --project holo/project.json

# 4. Write a DVD ISO from a measured geometry, verify sampled sectors, then burn.
python -m discprobe holo iso --project holo/project.json --geo latest --output iso/holo.iso
```

`holo iso` writes the ISO, an `.image.json` spec beside it, and the previews. It does not touch a drive. Burning is left to your usual tool (Windows Disc Image Burner, `cdrdao`, `growisofs`, etc.).

`--geo` accepts a `summary.json` from `geo`, a geo result folder, `latest`, or `pick` to choose interactively. Reuse the geometry you successfully used for ordinary pictures on the **same batch** of DVD-RW discs. If your pictures need a correction file, pass the same one with `--correction`; keep the `--dark`/`--light` textures you know work on your drive (the defaults are `A5` and `B9`; the existing picture command recommends `A5` and `92`, and both are worth comparing).

## What the settings mean

`holo new` stores a complete project; edit the JSON to tune it and keep the edited file with the model. Paths are stored relative to the project so a folder can be moved.

- `views`: 2–18 are accepted. **2, 4, 8 and 18 are the recommended burn-test counts**; other counts work but have no calibration history.
- `arc.start_deg` / `arc.end_deg`: horizontal camera arc, default −35° to +35°.
- `placement.size_mm`: side of the view on the disc, default 92 mm; keep it inside the drawable annulus (about radius 24.5–57.6 mm).
- `focus.focus_mm`: moves every view sideways together; positive is toward the viewer.
- `focus.parallax_mm`: shifts the views across the arc, default 12 mm; this is the simple parallax approximation.
- `render.size_px`: square grey render size, default 1024; Bayer-8 dithering turns shading into stable dark/light cells.
- `disc.dark`, `disc.light`, `disc.neutral`: texture bytes/labels for dark cells, light cells and unused byte lanes (`AA` by default).
- `encode.channel_map`: `auto` (default) uses one byte lane per view up to 16 views, then banks 17–18; `lane` forces direct lanes where possible; `banked` rotates banks for any count. With 17–18 views, each group of 16 recorded bytes carries a rotating subset of views, so every view appears across nearby groups.
- `encode.lane_rotation`: `auto` rotates the bank once per 16-byte group; `rotate` holds one seed-chosen bank, useful when comparing against a real disc.
- `encode.seed`: seed for the banked view order; keep it fixed when comparing burns.
- `output.views_dir`, `output.preview_dir`, `output.iso`: where the command writes things.

`--size-mm`, `--start-deg`, `--end-deg`, `--focus-mm`, `--parallax-mm`, `--size-px`, `--dark`, `--light`, `--neutral`, `--channel-map` and `--seed` on `holo new` set these without editing JSON. `holo render --size-px` and `holo render --output` override the project for one render; `holo preview --views-dir/--output` and `holo iso --output/--r-max` override the output paths and drawing radius for one run.

## Outputs

```text
holo/project.json                 reproducible settings and project sha256
holo/views/view_00.png ...        one square grey image per viewpoint
holo/views/contact_sheet.png      numbered thumbnails: check this first
holo/preview/view_00_predicted.png ...
holo/preview/tilt_sheet.png       ideal blend of nearby views across the arc
holo/preview/placement.png        first view thresholded onto the disc
iso/holo.iso                      burnable DVD image
iso/holo.image.json               geometry, channel map, textures, project hash
```

`holo iso` re-renders from the model and checks sampled sectors against the composed views. The check proves the ISO matches the project's own model; it **cannot** prove the effect will look right on a burned disc. `holo image` and the rest of the existing picture/design flow are unchanged.

## Calibration and burn order

1. Start from a known-good `geo` result and textures from your working 2D DVD-RW burns.
2. Burn a **2-view** disc. Inspect how the two views swap when you tilt it and whether the brightness/colour separation is clean.
3. If 2 views work, burn **4**, then **8**, then **18**. Keep the same geometry, textures and viewing setup while comparing.
4. If a step is muddy or the views bleed together, go back to the last clean count. Tune `neutral`, `light`, `channel_map`, `lane_rotation`, the correction file and the parallax/focus settings one at a time; a calibration made for ordinary pictures may not be ideal for multiview data.
5. Fine text and thin lines distort badly at high view counts. Use bold shapes and simple shading.

## Caveats

- **DVD-RW channel separation is empirical.** Each 16-byte group has 16 byte lanes, so 17–18 views use a rotating bank. The effect depends on how your burner, disc and reader respond to those byte patterns; the software only models the layout, not the optics.
- **Tilt range is narrow.** Beyond a small angle, colours/rainbow overlap from the factory groove takes over. The preview is an idealised blend from the rendered images, not a photograph or a measurement of channel response.
- **18 views is the upper limit and may be less clean on DVD-RW than on Blu-ray**, where the reference workflow had a dedicated hologram calibration. Expect 18 to need the most tuning; 2/4/8 are the useful validation steps.
- A project is reproducible only with the same model file, geometry, textures and code version. The `.image.json` records the project hash so a burned disc can be traced back to its settings.
