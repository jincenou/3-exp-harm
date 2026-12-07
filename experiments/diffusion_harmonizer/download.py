from pathlib import Path
import hashlib
import json

from huggingface_hub import HfApi, hf_hub_download

root = Path(__file__).resolve().parent
shared = Path("/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights")
cosmos = "Cosmos-Predict2-0.6B-Text2Image"
targets = [
    ("nvidia/Harmonizer", "models", "diffusion_harmonizer.pkl", shared / "diffusion_harmonizer.pkl"),
    (f"nvidia/{cosmos}", f"checkpoints/nvidia/{cosmos}", "model.pt", shared / "cosmos/model.pt"),
    (f"nvidia/{cosmos}", f"checkpoints/nvidia/{cosmos}", "tokenizer/tokenizer.pth", shared / "cosmos/tokenizer/tokenizer.pth"),
    ("nvidia/Harmonizer", "models", "harmonizer_nontemporal.pt", None),
]
revisions = {"nvidia/Harmonizer": "20ca33d4612b1e98e0526b3a7ee604af5b289f58", f"nvidia/{cosmos}": "dd55b6858b22ad569976bff207880b8fea839da7"}
api = HfApi()
trees = {
    repo: {f.rfilename: f for f in api.model_info(repo, revision=revision, files_metadata=True).siblings}
    for repo, revision in revisions.items()
}
assets = []
record = root / "logs/weights.json"
def persist():
    temp = record.with_suffix(".tmp")
    temp.write_text(json.dumps(assets, indent=2) + "\n")
    temp.replace(record)
for repo, directory, name, source in targets:
    info = trees[repo][name]
    path = root / directory / name
    assets.append(dict(repo=repo, revision=revisions[repo], file=name, path=str(path), size=info.size,
                       sha256=info.lfs.sha256, source=str(source) if source else "Hugging Face Hub",
                       verified=False))
persist()
for asset, (repo, directory, name, source) in zip(assets, targets, strict=True):
    dest = root/directory/name
    if source is None:
        print("Downloading", repo, name, flush=True)
        source = Path(hf_hub_download(repo_id=repo, filename=name, revision=revisions[repo], local_dir=root/directory))
    if source.stat().st_size != asset["size"]:
        raise ValueError(f"Unexpected size: {source}")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != asset["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {source}")
    if source != dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(source)
        if dest.resolve(strict=True) != source:
            raise ValueError(f"Unexpected target: {dest}")
    asset["verified"] = True
    persist()
    print("Verified", source, digest, flush=True)
