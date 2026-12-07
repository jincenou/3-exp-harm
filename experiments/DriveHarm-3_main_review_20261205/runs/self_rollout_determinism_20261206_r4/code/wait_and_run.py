"""Wait for observed external GPU queues, run two bounded diagnostics, then exit.

Does not signal external jobs, change their settings, or launch formal training.
Container identities are stored before any later inspection or cleanup.
"""
from pathlib import Path
import csv
import datetime
import io
import json
import os
import subprocess
import sys
import time

RUN=Path(__file__).resolve().parents[1]
PARENTS={2391368:[3,4],2395453:[0],2399625:[5,6],2401038:[1],2404469:[2,7]}

def proc_identity(pid):
    try:
        parts=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if parts[0]=='Z' else parts[19]
    except (FileNotFoundError,ProcessLookupError):
        return None

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)

def query():
    gpu_rows=csv.reader(io.StringIO(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)))
    gpus={int(a):{'uuid':b.strip(),'free_mib':int(c)} for a,b,c in gpu_rows}
    rows=csv.reader(io.StringIO(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)))
    occupied={r[0].strip() for r in rows if r}
    return gpus,occupied


def main():
    start=time.monotonic()
    parent_ids={pid:proc_identity(pid) for pid in PARENTS}
    save(RUN/'watcher_identity.json',{'pid':os.getpid(),'start_ticks':proc_identity(os.getpid()),
         'observed_parents':parent_ids,'maximum_wait_seconds':43200,'formal_training':False})
    idle_counts={gpu:0 for gpu in range(8)}
    finished={}
    pending=['B1','B2']
    while pending or len(finished)<2:
        now=datetime.datetime.now(datetime.timezone.utc).isoformat()
        queue=json.loads((RUN/'queue.json').read_text()) if (RUN/'queue.json').exists() else []
        pending=[b for b in ['B1','B2'] if b not in [j['branch'] for j in queue]]
        for job in queue:
            if job['branch'] in finished:
                continue
            inspection=subprocess.run(['docker','inspect','--format','{{json .State}}',job['id']],text=True,capture_output=True)
            if inspection.returncode:
                finished[job['branch']]={'status':'container_missing','stderr':inspection.stderr}
                continue
            state=json.loads(inspection.stdout)
            if not state['Running']:
                logs=subprocess.run(['docker','logs',job['id']],text=True,capture_output=True)
                (RUN/'logs'/f"{job['branch']}.log").write_text(logs.stdout+logs.stderr)
                result_path=RUN/'probes'/job['branch']/'result.json'
                result=json.loads(result_path.read_text()) if result_path.exists() else {}
                finished[job['branch']]={'state':state,'result_status':result.get('status','missing'),'finished_at_utc':now}
                # Only remove this exact, recorded, stopped probe container.
                removal=subprocess.run(['docker','rm',job['id']],text=True,capture_output=True)
                finished[job['branch']]['container_removed']=removal.returncode==0
        if not pending and len(finished)==2:
            save(RUN/'watcher_status.json',{'state':'completed','updated_at_utc':now,'finished':finished})
            return
        if time.monotonic()-start>43200 and pending:
            save(RUN/'watcher_status.json',{'state':'wait_deadline_reached','updated_at_utc':now,'pending':pending,'finished':finished})
            return
        try:
            gpus,occupied=query()
            blocked=set()
            live=[]
            for pid,expected in parent_ids.items():
                if expected is not None and proc_identity(pid)==expected:
                    blocked.update(PARENTS[pid]);live.append(pid)
            assigned={j['gpu'] for j in queue if j['branch'] not in finished}
            for gpu,details in gpus.items():
                good=(gpu not in blocked and gpu not in assigned and details['uuid'] not in occupied and details['free_mib']>=38000)
                idle_counts[gpu]=idle_counts[gpu]+1 if good else 0
            ready=[gpu for gpu,count in idle_counts.items() if count>=2]
            save(RUN/'watcher_status.json',{'state':'waiting_or_running','updated_at_utc':now,'pending':pending,
                 'active_probe_containers':[j['id'] for j in queue if j['branch'] not in finished],
                 'observed_external_parent_pids_live':live,'free_memory_mib':{g:d['free_mib'] for g,d in gpus.items()},
                 'idle_observation_counts':idle_counts,'finished':finished})
            if pending and ready:
                branch=pending[0];gpu=ready[0]
                result=subprocess.run([sys.executable,str(RUN/'code/launch.py'),'--gpu',str(gpu),'--branch',branch],text=True,capture_output=True)
                with (RUN/'logs/watcher.log').open('a') as log:
                    log.write(now+' '+result.stdout+result.stderr+'\n')
                if result.returncode:
                    save(RUN/'watcher_status.json',{'state':'launch_failed_no_automatic_retry','updated_at_utc':now,'branch':branch,'stderr':result.stderr,'finished':finished})
                    return
                idle_counts[gpu]=0
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            # An observation failure is not evidence that a running job exited.
            save(RUN/'watcher_status.json',{'state':'observation_retry','updated_at_utc':now,'error':str(exc),'finished':finished})
        time.sleep(20)


if __name__=='__main__':
    main()
