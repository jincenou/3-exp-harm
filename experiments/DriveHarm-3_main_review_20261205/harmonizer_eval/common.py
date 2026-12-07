import hashlib
import json
import os
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent
RUN = ROOT / 'runs/tau_512x288_20261205'
GRID = (150, 200, 250, 300, 350, 400)
WH = (512, 288)
WEIGHTS = WORK / 'diffusion_harmonizer/models/diffusion_harmonizer.pkl'
COSMOS = WORK / 'diffusion_harmonizer/official/src/checkpoints/nvidia/Cosmos-Predict2-0.6B-Text2Image'
FID_WEIGHTS = WORK / 'dh_tau/cache/fid/weights-inception-2015-12-05-6726825d.pth'
DINO_WEIGHTS = ROOT / 'models/metrics/dino_vitbase8_pretrain.pth'
EXPECTED = {
    WEIGHTS: '6e65e9ec33019a49f7f0d15f81f5e089c2527e131bd5339d6a14f9b3531db524',
    COSMOS/'model.pt': '566cf8b4eb8409a645cffc1f550974608170cc7ba2f5ba7a05a85adeb379029d',
    COSMOS/'tokenizer/tokenizer.pth': '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981',
    FID_WEIGHTS: '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2',
    DINO_WEIGHTS: '575f0efc4838938314afa09897a62ed2b87919928b5edcd133abb907328995eb',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def image(path, expected=None, resize=True):
    from PIL import Image
    data = Path(path).read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Source SHA256 mismatch: {path}')
    with Image.open(BytesIO(data)) as raw:
        rgb = raw.convert('RGB')
        return rgb.resize(WH, Image.Resampling.LANCZOS) if resize else rgb.copy()


def source_identity():
    names=['common.py','runtime.py','metrics.py','fid_inception.py','prepare.py','worker.py','score_server.py']
    files = [ROOT/'harmonizer_eval'/n for n in names]
    files += [ROOT/'src/pix2pix_turbo_harmonizer.py', ROOT/'harmonizer_training/backend.py']
    files += [ROOT/'vendor/dino'/n for n in ['hubconf.py','utils.py','vision_transformer.py']]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
