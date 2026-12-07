"""Read-only dependency/device probe; writes only the requested experiment audit."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
packages = {}
for name in ['torch', 'torchvision', 'lpips', 'torchmetrics', 'numpy', 'Pillow',
             'cosmos-predict2', 'einops', 'scipy', 'matplotlib', 'imageio', 'imageio-ffmpeg']:
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None
import cosmos_predict2
from cosmos_predict2.tokenizers import tokenizer
data = {
    'time_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
    'executable': sys.executable, 'platform': platform.platform(), 'packages': packages,
    'cuda_available': torch.cuda.is_available(), 'cuda_runtime': torch.version.cuda,
    'devices': [{'index': i, 'name': torch.cuda.get_device_name(i),
                 'free_total_bytes': list(torch.cuda.mem_get_info(i))}
                for i in range(torch.cuda.device_count())],
    'cosmos_path': cosmos_predict2.__file__, 'tokenizer_path': tokenizer.__file__,
    'tokenizer_sha256': hashlib.sha256(Path(tokenizer.__file__).read_bytes()).hexdigest(),
}
(root/'audit/environment.json').write_text(json.dumps(data, indent=2)+'\n')
print(json.dumps(data, indent=2))
