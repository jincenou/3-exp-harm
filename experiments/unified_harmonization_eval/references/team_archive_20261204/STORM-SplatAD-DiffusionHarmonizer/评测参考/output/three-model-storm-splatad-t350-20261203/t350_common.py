"""Shared immutable inputs for the t=350 extension."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("/data/juziwei/hlk")
ASSET = BASE / "three_model_storm_splatad_asset_dino_512x288_20261203"
SCENE = BASE / "three_model_storm_splatad_scene_fid_512x288_20261203"
EARLIER = BASE / "three_model_storm_splatad_zeroshot_timestep_512x288_20261203"
SELECTION = EARLIER / "selection.jsonl"
CROPS = ASSET / "asset_crops.jsonl"
DINO = ASSET / "dino_by_image.jsonl"
T = 350
WH = (512, 288)
SEED = 42
MODELS = ("Harmonizer", "DiFix", "R3D2")
SHARDS = {"Harmonizer": 2, "DiFix": 3, "R3D2": 2}
DOMAINS = {"STORM": (3032, 98), "SplatAD": (1197, 29)}
NATIVE = {"Harmonizer": 250, "DiFix": 199, "R3D2": 200}
OLD_GRID = (150, 200, 250, 300, 400)
GRID = tuple(sorted((*OLD_GRID, T)))
REFS = ("composite_input", "camera_gt")
EXPECTED = {
    SELECTION: "ba1b0d9f2bbdd7961f80e6fa9bad359af16aef15bac1d5e76d1ed75b61593fab",
    CROPS: "2ec072089da98a2f1a546f966d4011b33d71bdc2722f8305e50e62a16a0d8562",
    DINO: "57b3ecd20c175eeec05cab5473ac11d8c9d098328bf7fe7068b28f3a579670a4",
    ASSET / "RESULTS.json": "d3338416f65005e5387473009c3c3eadcc161f0155e7ec224ddcabde15c5c1ee",
    ASSET / "asset_sweep.py": "444bbd21f1a9bd59860bcbe3f25310e63c0b5456ad40a22b7651de62a2e2065a",
    ASSET / "receipts.json": "75241b922012198bc275669a2fc1a8779bc0a3462e1037e3e4cd97d14294b9cd",
    EARLIER / "sweep_full.py": "ff03cbb0277add071612c44b4ebf8ebc492a09775ac836685227c03e8f4ae41a",
    SCENE / "RESULTS.json": "43381a2033ee0d0ebe6c493babdb7ddd2cba092108b2439fef3316ef2a194162",
    SCENE / "analysis_receipt.json": "859adec63a5830a6035f7cd18e73a08f4b0308450df0cbc6544e8401c47f1d38",
    SCENE / "inputs_receipt.json": "4c703ebd000d92e372c330e79180695b99a7adcb5b8ee9998b6da49751b77c84",
    SCENE / "scene_bootstrap.py": "5e1f85dc4b1bfcdce2c967089f021ffd2e9f991422413f00d0a52a0ee7cd6496",
}


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**21), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_file(path):
    expected = EXPECTED[path]
    if sha(path) != expected:
        raise ValueError(f"Source changed at {path}")


def read(path):
    return json.loads(path.read_text())


def json_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def save(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def rows():
    assert_file(SELECTION)
    result = json_lines(SELECTION)
    assert len(result) == len({r["id"] for r in result}) == 4229
    assert Counter(r["dataset"] for r in result) == {d:n for d,(n,_) in DOMAINS.items()}
    for d,(_,s) in DOMAINS.items():
        assert len({r["scene"] for r in result if r["dataset"]==d}) == s
    return result


def segments(selected, model, rank):
    subset = selected[rank::SHARDS[model]]
    return [subset[i:i+96] for i in range(0, len(subset), 96)]


def record_path(model, rank, i):
    return HERE / "features" / f"{model.lower()}-{rank}-block{i:03}.npz"


def prediction_path(model, row):
    return HERE / "predictions" / model.lower() / row["dataset"] / f't{T}/{row["id"]}.png'
