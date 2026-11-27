"""Compose several boolean view masks into one DVD image, byte lane by byte lane.

The existing picture writer picks one recorded byte per 16-byte group.  Here each lane of a
group carries the dark/light texture chosen by one view at that group's place on the disc.
Up to 16 views get fixed lanes; 17 and 18 views rotate which two are left out of each
group, so every view is present across nearby groups.  This is a practical approximation:
the optical response of DVD-RW still has to be measured on real discs.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from . import dvd, holo, imagedisc, iso9660
from .calib import sector_bits, theta

SIZE = imagedisc.SIZE
CELL_MM = imagedisc.CELL_MM
HALF_MM = imagedisc.HALF_MM
GROUPS = dvd.SECTOR_BYTES // imagedisc.GROUP_BYTES
_HOLO_JOB: dict = {}


def as_packed(mask: np.ndarray) -> np.ndarray:
    """Accept a 6000 x 6000 bool mask or an already packed one; return packed uint8."""
    if isinstance(mask, np.ndarray) and mask.dtype == np.uint8 \
            and mask.shape == (SIZE, SIZE // 8):
        return mask
    return holo.pack_mask(mask)


def lane_map(view_count: int, group_index: int = 0, channel_map: str = "auto",
             seed: int = 1, lane_rotation: str = "auto") -> list[int]:
    """Which view each of the 16 byte lanes carries in one group; -1 means unused.

    With more views than lanes, each group is a different bank of 16 views.  `auto` turns
    the bank once per group; `rotate` holds one seed-chosen bank, which is useful for
    comparing against a measured disc.
    """
    if not 2 <= view_count <= 18:
        raise ValueError("holo needs 2 to 18 views")
    if channel_map not in ("auto", "lane", "banked"):
        raise ValueError("channel_map must be auto, lane or banked")
    if lane_rotation not in ("auto", "rotate"):
        raise ValueError("lane_rotation must be auto or rotate")
    if view_count <= 16:
        return [*range(view_count), *([-1] * (16 - view_count))]
    start = seed % view_count if lane_rotation == "rotate" else (group_index + seed) % view_count
    return [(start + lane) % view_count for lane in range(16)]


def _sample_coords(u: float, v: float, bit_mm: float, lba0: int, count: int,
                   correction=None, media: str = "dvd"):
    """Cell (x, y) of every 16-byte group, copied from imagedisc._sample's geometry."""
    bits, group_bits = sector_bits(media)
    lbas = np.arange(lba0, lba0 + count, dtype=np.float64)
    n = lbas[:, None] * bits + group_bits[None, :]
    s = np.sqrt(u * u + v * n / math.pi)
    th = -theta(n, u, v)
    r = bit_mm * s
    if correction is not None:
        th = th + np.radians(correction(r))
    ix = np.floor((r * np.cos(th) + HALF_MM) / CELL_MM).astype(np.int64)
    iy = np.floor((HALF_MM - r * np.sin(th)) / CELL_MM).astype(np.int64)
    ok = (ix >= 0) & (ix < SIZE) & (iy >= 0) & (iy < SIZE)
    np.clip(ix, 0, SIZE - 1, out=ix)
    np.clip(iy, 0, SIZE - 1, out=iy)
    return ix, iy, ok


def _samples(packed_masks: list[np.ndarray], coords) -> np.ndarray:
    """Boolean value of each view at every group: (views, sectors, groups)."""
    ix, iy, ok = coords
    byte_index = iy * (SIZE // 8) + (ix >> 3)
    shift = 7 - (ix & 7)
    out = np.empty((len(packed_masks), ix.shape[0], ix.shape[1]), dtype=bool)
    for index, mask in enumerate(packed_masks):
        flat = mask.reshape(-1)
        bits = (flat[byte_index] >> shift) & 1
        bits[~ok] = 0
        out[index] = bits.astype(bool)
    return out


def compose_groups(view_masks: list[np.ndarray], u: float, v: float, bit_nm: float,
                   lba0: int, count: int, dark: str = "A5", light: str = "B9",
                   neutral: str = "AA", channel_map: str = "auto", seed: int = 1,
                   lane_rotation: str = "auto", unused_lane: str = "neutral",
                   correction=None, media: str = "dvd") -> np.ndarray:
    """Recorded-domain bytes (count x 2048) before the drive's scramble."""
    masks = [as_packed(mask) for mask in view_masks]
    views = len(masks)
    if not 2 <= views <= 18:
        raise ValueError("holo needs 2 to 18 view masks")
    if media != "dvd":
        raise ValueError("the first holo writer encodes DVD images only")
    if unused_lane not in ("neutral", "light", "dark"):
        raise ValueError("unused_lane must be neutral, light or dark")
    lbas = np.arange(lba0, lba0 + count, dtype=np.int64)
    specs = {
        "dark": imagedisc.texture_bytes(dark, lbas),
        "light": imagedisc.texture_bytes(light, lbas),
        "neutral": imagedisc.texture_bytes(neutral, lbas),
    }
    unused = specs[unused_lane]
    samples = _samples(masks, _sample_coords(u, v, bit_nm * 1e-6, lba0, count, correction, media))
    q = np.empty((count, dvd.SECTOR_BYTES), dtype=np.uint8)

    if views <= 16 and channel_map != "banked":
        assignment = lane_map(views, 0, channel_map, seed, lane_rotation)
        for lane, view in enumerate(assignment):
            columns = np.arange(GROUPS) * imagedisc.GROUP_BYTES + lane
            if view < 0:
                q[:, columns] = unused[:, columns]
            else:
                q[:, columns] = np.where(samples[view], specs["dark"][:, columns],
                                         specs["light"][:, columns])
        return q

    flat_q = q.reshape(-1)

    groups = lbas * GROUPS
    lanes = np.arange(imagedisc.GROUP_BYTES)
    for group in range(GROUPS):
        if lane_rotation == "rotate":
            starts = np.full(count, seed % views, dtype=np.int64)
        else:
            starts = (groups + group + seed) % views
        assignment = (starts[:, None] + lanes[None, :]) % views
        for view in range(views):
            slots = np.where(assignment == view, lanes, -1)
            rows, lane = np.nonzero(slots >= 0)
            if not rows.size:
                continue
            columns = group * imagedisc.GROUP_BYTES + lane
            flat_q[rows * dvd.SECTOR_BYTES + columns] = np.where(
                samples[view][rows, group], specs["dark"][rows, columns], specs["light"][rows, columns])
    return q


def _job_init(job: dict) -> None:
    _HOLO_JOB.clear()
    _HOLO_JOB.update(job)


def _job_chunk(span):
    a, n = span
    job = _HOLO_JOB
    q = compose_groups(job["masks"], job["u"], job["v"], job["bit_nm"], a, n,
                       job["dark"], job["light"], job["neutral"], job["channel_map"],
                       job["seed"], job["lane_rotation"], job["unused_lane"],
                       job["correction"], job["media"])
    if a < job["lead_lba"]:
        k = min(n, job["lead_lba"] - a)
        q[:k] = np.random.default_rng(a).integers(0, 256, (k, dvd.SECTOR_BYTES), dtype=np.uint8)
    return a, n, (q ^ imagedisc._scramble_masks(job["media"], np.arange(a, a + n))).tobytes()


def _job_chunk_to_file(span):
    a, n, data = _job_chunk(span)
    if "file" not in _HOLO_JOB:
        _HOLO_JOB["file"] = open(_HOLO_JOB["path"], "r+b")
    fh = _HOLO_JOB["file"]
    fh.seek((a - _HOLO_JOB["first_lba"]) * dvd.SECTOR_BYTES)
    fh.write(data)
    fh.flush()
    return a, n


def _write_chunks(path: str, job: dict, spans, first_lba: int):
    """Serial for small images; a pool writing disjoint chunks in place for a whole disc."""
    total = sum(n for _, n in spans)
    count = imagedisc.workers()
    if count == 1 or total < imagedisc.PARALLEL_MIN_SECTORS:
        _job_init(job)
        try:
            with open(path, "wb") as fh:
                for a, n, data in map(_job_chunk, spans):
                    fh.write(data)
                    yield a, n
        finally:
            _HOLO_JOB.clear()
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with open(path, "wb") as fh:
        fh.truncate(total * dvd.SECTOR_BYTES)
    with ProcessPoolExecutor(max_workers=count, initializer=_job_init,
                             initargs=({**job, "path": path, "first_lba": first_lba},)) as pool:
        for done in as_completed([pool.submit(_job_chunk_to_file, span) for span in spans]):
            yield done.result()


def write_holo_iso(path: str, view_masks: list[np.ndarray], u: float, v: float, bit_nm: float,
                   total_sectors: int, project: dict | None = None, dark: str = "A5",
                   light: str = "B9", neutral: str = "AA", correction=None, log=print,
                   lead_lba: int = 0, first_lba: int = 0, media: str = "dvd",
                   channel_map: str = "auto", seed: int = 1, lane_rotation: str = "auto",
                   unused_lane: str = "neutral", geometry_from: str | None = None,
                   meta: dict | None = None) -> str:
    """Write a hologram ISO and its .image.json; return the spec path."""
    if media != "dvd":
        raise ValueError("the first holo writer encodes DVD images only")
    masks = [as_packed(mask) for mask in view_masks]
    if not 2 <= len(masks) <= 18:
        raise ValueError("holo needs 2 to 18 view masks")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    job = {"masks": masks, "u": u, "v": v, "bit_nm": bit_nm, "dark": dark, "light": light,
           "neutral": neutral, "channel_map": channel_map, "seed": seed,
           "lane_rotation": lane_rotation, "unused_lane": unused_lane,
           "correction": correction, "media": media, "lead_lba": lead_lba}
    spans = [(a, min(imagedisc.CHUNK, total_sectors - a))
             for a in range(first_lba, total_sectors, imagedisc.CHUNK)]
    next_report, count, written = 0.0, total_sectors - first_lba, 0
    for a, n in _write_chunks(path, job, spans, first_lba):
        written += n
        if count and written / count >= next_report:
            log(f"  {100 * written / count:5.1f} %")
            next_report += 0.2
    if not first_lba:
        iso9660.add(path, total_sectors, "DISCPROBE_HOLO_IMAGE")
    resolved = "banked" if len(masks) > 16 or channel_map == "banked" else "lane"
    spec = {
        "kind": "dvd-holo", "media": media, "view_count": len(masks),
        "channel_map": channel_map, "resolved_channel_map": resolved,
        "first_group_lanes": lane_map(len(masks), 0, channel_map, seed, lane_rotation),
        "lane_rotation": lane_rotation, "unused_lane": unused_lane,
        "seed": seed, "geometry_from": geometry_from, "u": u, "v": v, "bit_nm": bit_nm,
        "total_sectors": total_sectors, "first_lba": first_lba, "lead_lba": lead_lba,
        "textures": [dark, light, neutral], "correction": correction.path if correction else None,
        "cell_mm": CELL_MM,
    }
    if project is not None:
        spec["project"] = project
        spec["project_sha256"] = holo.project_sha256(project)
    spec.update(meta or {})
    spec_path = os.path.splitext(path)[0] + ".image.json"
    with open(spec_path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    return spec_path


def verify_holo_iso(path: str, view_masks: list[np.ndarray], u: float, v: float, bit_nm: float,
                    total_sectors: int, dark: str = "A5", light: str = "B9", neutral: str = "AA",
                    samples: int = 300, seed: int = 3, correction=None, lead_lba: int = 0,
                    first_lba: int = 0, media: str = "dvd", channel_map: str = "auto",
                    lane_rotation: str = "auto", unused_lane: str = "neutral",
                    bank_seed: int = 1) -> list[str]:
    """Descramble random sectors and compare every byte with a fresh composition."""
    problems = []
    if os.path.getsize(path) != (total_sectors - first_lba) * dvd.SECTOR_BYTES:
        return ["size mismatch"]
    masks = [as_packed(mask) for mask in view_masks]
    low = max(32, first_lba, lead_lba)
    if total_sectors <= low:
        return ["no sectors left to verify"]
    rng = np.random.default_rng(seed)
    with open(path, "rb") as fh:
        for value in rng.integers(low, total_sectors, samples):
            lba = int(value)
            fh.seek((lba - first_lba) * dvd.SECTOR_BYTES)
            recorded = np.frombuffer(fh.read(dvd.SECTOR_BYTES), dtype=np.uint8) \
                ^ imagedisc._scramble_masks(media, np.array([lba]))[0]
            want = compose_groups(masks, u, v, bit_nm, lba, 1, dark, light, neutral,
                                  channel_map, bank_seed, lane_rotation, unused_lane,
                                  correction, media)[0]
            if not np.array_equal(recorded, want):
                problems.append(f"LBA {lba} differs from the view masks")
    return problems
