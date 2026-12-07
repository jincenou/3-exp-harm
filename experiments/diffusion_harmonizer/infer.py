"""Run the upstream entry point and record decoded references and actual forward inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import torch
import inference_pix2pix_turbo_harmonizer as official

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--input_image", type=Path, required=True)
parser.add_argument("--nontemporal", action="store_true")
options, _ = parser.parse_known_args()
input_dir = options.input_image
run = input_dir.parent
out = run / "input_enhanced"
if out.exists():
    raise FileExistsError(out)
sources = sorted(input_dir.iterdir())
for path in sources:
    with Image.open(path) as im:
        im.load()
if not sources:
    raise ValueError("Empty frame list")
for weight in json.loads((root / "logs/weights.json").read_text()):
    if weight["file"] == "harmonizer_nontemporal.pt":
        continue
    path = Path(weight["path"])
    if not weight["verified"] or path.stat().st_size != weight["size"]:
        raise ValueError(f"Missing or unverified weight: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != weight["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Inference requires exactly one visible CUDA device")
torch.manual_seed(42)
reads = []
events = []
load_tensor = official.load_image_tensor
forward = official.Pix2Pix_Turbo.forward

def load_reference(path, *args, **kwargs):
    tensor = load_tensor(path, *args, **kwargs)
    reads.append(str(path))
    return tensor

def traced_forward(model, x, *args, **kwargs):
    caller = sys._getframe(1)
    while caller is not None and caller.f_code is not official.main.__code__:
        caller = caller.f_back
    if caller is None:
        raise RuntimeError("Unable to identify official inference frame")
    state = caller.f_locals
    path = Path(state["img_path"])
    i = len(events)
    if path != sources[i] or list(state["args"].offset_list) != [-1, -2, -3, -4]:
        raise RuntimeError(f"Unexpected order or history offsets at {path}")
    temporal = not options.nontemporal and i >= 4
    expected = [str(out / sources[i-j].name) for j in (1, 2, 3, 4)] if temporal else []
    if reads != expected or state["have_history"] != temporal:
        raise RuntimeError(f"Invalid history for {path}: {reads}")
    if tuple(x.shape) != (1, 3, 1 + len(expected), 576, 1024) or not x.is_cuda:
        raise RuntimeError(f"Unexpected model input: {x.shape}, {x.device}")
    result = forward(model, x, *args, **kwargs)
    if not torch.isfinite(result).all().item():
        raise ValueError(f"Nonfinite prediction for {path}")
    event = dict(frame=path.name, offsets=list(state["args"].offset_list), temporal_branch=temporal,
                 decoded_output_references=reads.copy(), input_shape=list(x.shape), device=str(x.device),
                 output_shape=list(result.shape))
    with (run / "history.jsonl").open("a") as log:
        log.write(json.dumps(event) + "\n")
    events.append(event)
    reads.clear()
    return result

official.load_image_tensor = load_reference
official.Pix2Pix_Turbo.forward = traced_forward
official.main()

if sorted(p.name for p in out.iterdir()) != [p.name for p in sources] or len(events) != len(sources):
    raise ValueError("Output filenames or forward count disagree with inputs")
sizes = []
for path in sources:
    with Image.open(path) as src, Image.open(out / path.name) as dst:
        dst.load()
        if src.size != dst.size or dst.mode != "RGB":
            raise ValueError(f"Output dimensions or mode disagree for {path.name}")
        sizes.append(dst.size)
summary = dict(status="passed", entrypoint=official.__file__, argv=sys.argv[1:], cwd=str(Path.cwd()),
               python=sys.executable, cuda=torch.version.cuda, gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
               nontemporal=options.nontemporal, seed=42, decoded_outputs=len(sources), sizes=sizes,
               preprocessing=[1024,576], history=str(run/"history.jsonl"), outputs=str(out))
(run/"result.json").write_text(json.dumps(summary,indent=2)+"\n")
print(f"PASS {len(sources)} decoded frames: {out}")
