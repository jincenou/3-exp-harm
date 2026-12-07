"""Host-side selection/provenance receipts, executed before each new GPU worker."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'dh_tau'


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def get(args,key,default=None):
    return args[args.index(key)+1] if key in args else default


def main():
    args=sys.argv[1:]
    if not args or args[0]!='code/worker.py':return
    start=time.time()
    smoke=read(ROOT/'audit/smoke.json');assert smoke['status']=='passed'
    identity=smoke['numerical_identity']
    paths={'engine_sha256':ROOT/'code/engine.py','worker_sha256':ROOT/'code/worker.py',
           'statistical_plan_sha256':ROOT/'audit/statistical_plan.json',
           'old_protocol_sha256':OLD/'audit/protocol.json','core_sha256':OLD/'code/core.py',
           'wrapper_sha256':OLD/'code/pix2pix_turbo_harmonizer.py'}
    for key,path in paths.items():assert sha(path)==identity[key],(key,str(path))
    manifest=(ROOT/get(args,'--manifest')).resolve();manifest_sha=sha(manifest)
    lock=read(ROOT/'audit/execution_lock.json')
    if manifest.name in lock['canonical_manifests']:
        assert manifest_sha==lock['canonical_manifests'][manifest.name]
    else:
        assert manifest.name in ('B_zero_nonidentical.jsonl','B_one_sided.jsonl'),manifest.name
        zero_plan=read(ROOT/'audit/zero_reuse_plan.json')
        expected=zero_plan['nonidentical_manifest'] if manifest.name=='B_zero_nonidentical.jsonl' else zero_plan['sources']['B_one_sided']
        assert manifest_sha==expected['sha256'] and manifest==Path(expected['path']).resolve()
    split=get(args,'--split');selection_path=get(args,'--require-selection')
    tau_index=args.index('--taus')+1 if '--taus' in args else None
    taus=[]
    if tau_index:
        for value in args[tau_index:]:
            if value.startswith('--'):break
            taus.append(int(value))
    else:taus=[50,100,175,250,350,500,750]
    if manifest.name in ('A_all.jsonl','B_visible.jsonl') and split=='test':
        assert selection_path,'Main test scan requires prior development selection'
    selection=None
    if selection_path:
        selection_file=Path(selection_path);selection=read(selection_file)
        if manifest.name=='longseq_all.jsonl':
            assert selection['status']=='locked' and selection['history']==0
            assert set(taus)<=set(selection['taus'])
            for exp in ('A','B'):
                assert selection[f'source_{exp}_sha256']==sha(ROOT/'audit'/f'selection_{exp}.json')
        else:
            assert selection['selection_split']=='val'
            assert selection['preregistered_plan_sha256']==identity['statistical_plan_sha256']
            assert set(taus)<=set(selection['grid'])
            canonical='A_all.jsonl' if selection['experiment']=='A' else 'B_visible.jsonl'
            assert selection['manifest_sha256']==sha(ROOT/'manifests'/canonical)
            assert {selection[k] for k in ('a','b','c')}<=set(selection['grid'])
            if manifest.name in ('A_all.jsonl','B_visible.jsonl'):
                assert manifest.name==canonical
        selection={'path':str(selection_file),'sha256':sha(selection_file),'content':selection}
    # Serialized stat-bound hash cache rehashes weights after any inode/size/mtime change.
    weights=Path(read(OLD/'audit/protocol.json')['model_weights'])
    st=weights.stat();signature=dict(inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns)
    with (ROOT/'audit/preflight_weights.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        cache=ROOT/'audit/preflight_weights.json'
        value=read(cache) if cache.exists() else None
        if not value or value['signature']!=signature:
            value=dict(path=str(weights),signature=signature,sha256=sha(weights),verified=time.time())
            assert value['sha256']==identity['weights_sha256']
            cache.write_text(json.dumps(value,indent=2)+'\n')
        assert value['sha256']==identity['weights_sha256']
    receipt=dict(status='passed',time=time.time(),started=start,host_pid=os.getpid(),args=args,
                 manifest_sha256=manifest_sha,numerical_identity=identity,selection=selection,
                 preflight_sha256=sha(__file__),run_sh_sha256=sha(ROOT/'run.sh'))
    dest=ROOT/'logs/preflight';dest.mkdir(parents=True,exist_ok=True)
    (dest/f'{time.time_ns()}_{os.getpid()}.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
