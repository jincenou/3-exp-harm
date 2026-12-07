"""Freeze one visible-asset crop per row using the archived lossless masks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image

from shared import ARCHIVE, FROZEN_CROPS, assert_source, asset_bounds, digest, load_selection

SIZE = (512, 288)


def opengray(path, expected):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"Mask checksum mismatch {path}")
    with Image.open(BytesIO(blob)) as file:
        return file.convert("L")


def crop(row):
    mask = opengray(Path(row["asset_mask"]), row["source_reference_sha256"]["mask"])
    with Image.open(row["source"]) as original:
        if original.size != mask.size:
            raise RuntimeError(f'Image and mask do not share a native camera grid: {row["id"]}')
    bounds = asset_bounds(mask)
    basis = "native opacity at least 128"
    if bounds is None:
        mask = opengray(ARCHIVE / row["staged_paths"]["masks"], row["staged_sha256"]["masks"])
        assert mask.size == SIZE
        bounds = asset_bounds(mask)
        if bounds is None:
            raise RuntimeError(f'No archived foreground for {row["id"]}')
        basis = "archived visible mask (native mask had no pixels >=128)"
    x0, y0, x1, y1 = bounds
    box = [math.floor(x0 * SIZE[0]), math.floor(y0 * SIZE[1]), math.ceil(x1 * SIZE[0]), math.ceil(y1 * SIZE[1])]
    assert 0 <= box[0] < box[2] <= SIZE[0] and 0 <= box[1] < box[3] <= SIZE[1]
    return dict(id=row["id"], box=box, mask_basis=basis)


def main():
    assert_source()
    selection = load_selection()
    assert len(selection) == 4229
    with ThreadPoolExecutor(max_workers=10) as threads:
        crops = list(threads.map(crop, selection))
    content = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in crops).encode()
    if FROZEN_CROPS.exists():
        assert FROZEN_CROPS.read_bytes() == content
    else:
        temp = FROZEN_CROPS.with_suffix(".part")
        temp.write_bytes(content)
        temp.replace(FROZEN_CROPS)
    print(f"FROZEN {len(crops)} crops {digest(FROZEN_CROPS)} {dict(Counter(x['mask_basis'] for x in crops))}", flush=True)


if __name__ == "__main__":
    main()
