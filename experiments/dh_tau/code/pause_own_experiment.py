"""Pause only dh_tau coordinators/workers, preserving every completed artifact."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/mnt/ojc/workplace2/dh_tau')
IMAGE='sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624'
TARGETS={95604:str(ROOT/'code/launch.py'),105935:str(ROOT/'code/accelerate_single.py')}

def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def own_containers():
    ids=subprocess.check_output(['docker','ps','-q','--filter','ancestor='+IMAGE],text=True).split()
    found=[]
    for cid in ids:
        query=subprocess.run(['docker','inspect','--format','{{json .Config.WorkingDir}} {{json .Config.Cmd}}',cid],capture_output=True,text=True)
        if query.returncode:continue
        decoder=json.JSONDecoder();workdir,index=decoder.raw_decode(query.stdout)
        command=json.loads(query.stdout[index:].strip())
        if workdir==str(ROOT):
            found.append(dict(id=cid,workdir=workdir,command=command))
    return found

def main():
    plan=[]
    for pid,expected in TARGETS.items():
        path=Path(f'/proc/{pid}/cmdline')
        if not path.exists():continue
        args=path.read_bytes().decode().split('\0')
        if expected not in args:raise RuntimeError(f'PID {pid} no longer matches expected coordinator')
        if Path(f'/proc/{pid}').stat().st_uid!=os.geteuid():raise RuntimeError('Coordinator is not owned by current user')
        plan.append(dict(pid=pid,entrypoint=expected))
    containers=own_containers()
    audit=dict(reason='User requested research completion and pause until GPU availability',started=time.time(),coordinators=plan,containers=containers)
    save(ROOT/'audit/user_pause.json',audit)
    for item in plan:
        try:os.kill(item['pid'],signal.SIGTERM)
        except ProcessLookupError:pass
    stops=[]
    for item in containers:
        result=subprocess.run(['docker','stop','--time','20',item['id']],capture_output=True,text=True)
        stops.append(dict(id=item['id'],returncode=result.returncode,stdout=result.stdout.strip(),stderr=result.stderr.strip()))
    remaining=own_containers()
    if remaining:raise RuntimeError(f'Own containers still running: {remaining}')
    changed=[]
    for marker in (ROOT/'runs/jobs').glob('*.json'):
        data=json.loads(marker.read_text())
        if data.get('status')=='running':
            data.update(status='interrupted_for_user_pause',interrupted_at=time.time(),resume_policy='Reenter unchanged worker and validate completed row/image identities')
            save(marker,data);changed.append(marker.stem)
    counts={split:{str(t):len(list((ROOT/f'runs/single/{split}/tau_{t}/rows').glob('*.json'))) for t in [50,100,175,250,350,500,750]} for split in ['val','test']}
    save(ROOT/'runs/queue.json',dict(stage='paused_waiting_for_idle_gpu',time_utc_epoch=time.time(),reason='User requested pause after research; resume only with idle GPU',preserved_records=counts))
    save(ROOT/'runs/acceleration.json',dict(stage='paused_by_user',time=time.time(),extra_lane_disabled_for_resume=True))
    audit.update(status='paused',finished=time.time(),stop_results=stops,remaining_own_containers=remaining,interrupted_jobs=changed,preserved_records=counts)
    save(ROOT/'audit/user_pause.json',audit)
    print(json.dumps(audit,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
