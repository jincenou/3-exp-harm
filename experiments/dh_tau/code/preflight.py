"""Host-side locked provenance check before GPU workers; no model imports."""
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path('/mnt/ojc/workplace2/dh_tau')

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_text())

def main():
    if len(sys.argv)<2 or sys.argv[1] not in ('code/scan.py','code/temporal.py'):return
    args=sys.argv[2:];split=args[args.index('--split')+1]
    with (ROOT/'audit/preflight.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        protocol=read(ROOT/'audit/protocol.json');smoke=read(ROOT/'audit/smoke.json')
        assert smoke['status']=='passed' and smoke['protocol_sha256']==sha(ROOT/'audit/protocol.json')
        assert sha(ROOT/'code/pix2pix_turbo_harmonizer.py')==protocol['wrapper_sha256']
        assert sha(ROOT/'code/core.py')==protocol['metric_source_sha256']
        assert sha(protocol['model_weights'])==protocol['weights_sha256']
        expected={'val':'81f75f378022523136f8a732bcc5a2c4ff33d2fbeb0d674d77487d948e7e8fe1',
                  'test':'5b3a485617803fc5b1477a177f9c97e7ae4275efb010bafe328cf936a93b33d0'}
        assert sha(ROOT/'audit'/f'{split}.jsonl')==expected[split]
        if sys.argv[1]=='code/scan.py' and '--limit' not in args:
            # Precreate every shared identity under this lock so workers never
            # race while creating the common identity.tmp file on a fresh split.
            for tau in protocol['grid']:
                identity=dict(protocol_sha256=sha(ROOT/'audit/protocol.json'),manifest_sha256=expected[split],
                              core_sha256=sha(ROOT/'code/core.py'),scan_sha256=sha(ROOT/'code/scan.py'),
                              tau=tau,protocol='single_history0')
                path=ROOT/'runs/single'/split/f'tau_{tau}'/'identity.json'
                if path.exists():assert read(path)==identity
                else:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n');tmp.replace(path)
        with (ROOT/'logs/preflight.jsonl').open('a') as out:
            out.write(json.dumps(dict(status='passed',time=time.time(),args=sys.argv[1:],protocol_sha256=sha(ROOT/'audit/protocol.json')))+'\n')

if __name__=='__main__':main()
