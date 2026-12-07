"""Record the exact installed scaling and denoise source without allocating a model."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/mnt/ojc/workplace2/dh_tau')
sources={}
for relative in ('module/denoiser_scaling.py','configs/base/config_text2image.py','pipelines/text2image.py'):
    path=Path('/usr/local/lib/python3.12/dist-packages/cosmos_predict2')/relative
    content=path.read_bytes()
    destination=ROOT/'audit/source_snapshots'/relative
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(content)
    sources[str(path)]=hashlib.sha256(content).hexdigest()
pip=subprocess.run([sys.executable,'-m','pip','--version'],capture_output=True,text=True)
check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
value=dict(executable=sys.executable,prefix=sys.prefix,conda_prefix=os.getenv('CONDA_PREFIX'),conda_shlvl=os.getenv('CONDA_SHLVL'),
           pip_version=pip.stdout.strip(),pip_check_returncode=check.returncode,pip_check=check.stdout+check.stderr,sources=sources,
           environment_policy='Existing isolated conda interpreter inside pinned container; no dependency modifications')
(ROOT/'audit/environment_inspection.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
print(json.dumps(value,allow_nan=False))
