"""Pure-Python causal history planning and immutable run provenance.

No model is imported here, so the causal protocol can be tested without a GPU.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


MAIN_BRANCHES = ("A0", "A1", "A2", "A3")
DIAGNOSTIC_BRANCHES = ("restart", "clean", "sham", "perturb")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_protocol(protocol):
    p = protocol["inference"]
    required = {"timestep": 250, "width": 1024, "height": 576,
                "dtype": "bfloat16", "history_offsets": [-1, -2, -3, -4],
                "burn_in": 4, "input_resize": "BILINEAR",
                "output_resize": "BICUBIC", "output_format": "PNG_RGB8",
                "seed_policy": "physical_exposure_sha256",
                "vae_skip_connection": False}
    for key, expected in required.items():
        if p.get(key) != expected:
            raise ValueError(f"Protocol {key}: expected {expected!r}, got {p.get(key)!r}")
    if not isinstance(p.get("seed"), int):
        raise ValueError("Explicit integer seed required")
    if p.get("deterministic_algorithms") is not True:
        raise ValueError("Deterministic execution is required for sham verification")
    return p


def physical_seed(row, seed):
    # Excludes branch, condition and restart position; the same exposure gets
    # the same random state in all paired comparisons and after resume.
    identity = [seed, row["sequence_id"], row["sample_data_token"], row["timestamp_us"]]
    return int(canonical_sha(identity)[:15], 16)


def read_groups(manifest, data_root=None):
    manifest = Path(manifest).resolve()
    root = Path(data_root).resolve() if data_root else manifest.parent
    groups = {}
    with manifest.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["manifest_line"] = line_number
            row["paths"] = dict(row["paths"])
            for role in ("input", "target", "gt"):
                path = Path(row["paths"][role])
                row["paths"][role] = str((root / path).resolve())
            row["paths"]["masks"] = {
                role: str((root / Path(path)).resolve())
                for role, path in row["paths"].get("masks", {}).items()}
            key = (row["sequence_id"], int(row["reconstruction_step"]), row["edit_mode"])
            groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda row: row["frame_index"])
        if len({r["frame_index"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate frame index: {key}")
        if len({r["sample_data_token"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate exposure: {key}")
        for field in ("scene", "log_token", "camera", "research_split"):
            if len({r[field] for r in rows}) != 1:
                raise ValueError(f"Mixed {field}: {key}")
        for previous, current in zip(rows, rows[1:]):
            if current["frame_index"] != previous["frame_index"] + 1:
                raise ValueError(f"Non-contiguous exposure indices: {key}")
            if current["timestamp_us"] <= previous["timestamp_us"]:
                raise ValueError(f"Non-increasing timestamps: {key}")
            if current.get("gap_before") not in (None, False, "none", "contiguous", "adjacent_sample_data_next"):
                raise ValueError(f"Undeclared gap policy at {key}/{current['frame_index']}")
    return groups


def diagnostic_positions(rows, protocol):
    d = dict(protocol["diagnostics"])
    d.update(d.get("sequence_overrides", {}).get(rows[0]["sequence_id"], {}))
    n = len(rows)
    restart = int(d.get("restart_index", math.floor(n * d["restart_fraction"])))
    perturb = int(d.get("perturb_index", math.floor(n * d["perturb_fraction"])))
    followup = int(d["minimum_followup_frames"])
    if int(d.get("followup_frames", n)) < followup:
        raise ValueError("Requested followup is shorter than the registered minimum")
    if restart < 4 or n - restart < 5:
        raise ValueError(f"Too short for registered restart: n={n}, restart={restart}")
    if perturb < 4 or n - perturb < followup:
        raise ValueError(f"Too short for registered perturbation: n={n}, perturb={perturb}")
    if followup <= 4 or int(d["history_lag"]) not in (1, 2, 3, 4):
        raise ValueError("Perturbation must outlive the original four-image history")
    x0, y0, x1, y1 = d["region_xyxy"]
    if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
        raise ValueError("region_xyxy must be a nonempty normalized rectangle")
    if len(d["delta_rgb_8bit"]) != 3 or not all(isinstance(v, int) for v in d["delta_rgb_8bit"]):
        raise ValueError("delta_rgb_8bit requires three integers")
    return restart, perturb, d


def history_paths(branch, rows, position, start, generated, initial_history=()):
    """Return newest first, keeping four complete burn-in frames for restarts."""
    if branch == "A0":
        return []
    if branch in ("A1", "A2"):
        if position - start < 4:
            return []
        role = "gt" if branch == "A1" else "input"
        return [rows[position - lag]["paths"][role] for lag in (1, 2, 3, 4)]
    queue = list(initial_history) + list(generated)
    return [str(queue[-lag]) for lag in (1, 2, 3, 4)] if len(queue) >= 4 else []


def perturb_rgb_png(source, destination, region_xyxy, delta_rgb_8bit):
    from PIL import Image
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    x0, y0, x1, y1 = region_xyxy
    box = (math.floor(x0 * width), math.floor(y0 * height),
           math.ceil(x1 * width), math.ceil(y1 * height))
    patch = image.crop(box)
    channels = [channel.point([min(255, max(0, value + delta)) for value in range(256)])
                for channel, delta in zip(patch.split(), delta_rgb_8bit)]
    image.paste(Image.merge("RGB", channels), box)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG")
    return list(box)


def load_committed_records(path, expected_positions, branch_dir):
    """Read a crash-safe commit journal and verify every committed RGB image."""
    from PIL import Image
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        # Only the uncommitted final JSON line may be discarded after a crash.
        raw = b"".join(lines[:-1])
        with path.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        lines = lines[:-1]
    records = [json.loads(line) for line in lines]
    for index, record in enumerate(records):
        if index >= len(expected_positions) or record["position"] != expected_positions[index]:
            raise ValueError(f"Non-prefix journal or changed exposure order: {path}")
        output = Path(record["output_path"])
        expected = Path(branch_dir) / f"{record['frame_index']:06d}.png"
        if output.resolve() != expected.resolve():
            raise ValueError(f"Foreign output in journal: {output}")
        if sha256_file(output) != record["output_sha256"]:
            raise ValueError(f"Changed/missing output: {output}")
        with Image.open(output) as image:
            image.load()
            if image.mode != "RGB" or list(image.size) != record["original_size"]:
                raise ValueError(f"Invalid committed RGB output: {output}")
    return records
