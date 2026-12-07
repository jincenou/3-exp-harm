from pathlib import Path
import json,os,subprocess,datetime,argparse
RUN=Path(__file__).resolve().parents[1]
REPO=RUN.parents[1]
IMAGE='sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624'
parser=argparse.ArgumentParser()
parser.add_argument('--gpu',type=int,required=True)
parser.add_argument('--branch',choices=['B1','B2'],required=True)
args=parser.parse_args()
evidence=RUN.parent/'self_rollout_strict_model_determinism_20261206_r6'/'probes'/args.branch/'result.json'
result=json.loads(evidence.read_text())
if result.get('status')!='passed' or result.get('fixed_vjp_exact_on_tested_steps')!={'gpu_fixed_vjp':True,'cpu_fixed_vjp':True}:
    raise RuntimeError('Strict model fixed-VJP storage evidence is not complete for this branch')
queue=RUN/'queue.json'
rows=json.loads(queue.read_text()) if queue.exists() else []
for gpu,branch in [(args.gpu,args.branch)]:
    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<44000:raise RuntimeError(f'GPU {gpu} has only {free} MiB free; no launch')
    out=RUN/'probes'/branch
    if out.exists():raise RuntimeError(f'Refusing to overwrite {out}')
    container=f'dh-storage-r7-{branch.lower()}'
    command=['docker','run','--detach','--name',container,'--network','none','--read-only',
          '--security-opt=no-new-privileges','--cap-drop','ALL','--gpus',f'device={gpu}',
          '--user',f'{os.getuid()}:{os.getgid()}','--memory','160g','--memory-swap','160g','--shm-size','2g',
          '--mount','type=bind,src=/mnt,dst=/mnt,readonly','--mount',f'type=bind,src={RUN},dst={RUN}',
          '--mount','type=bind,src=/etc/passwd,dst=/etc/passwd,readonly',
          '--mount','type=bind,src=/etc/group,dst=/etc/group,readonly',
          '--tmpfs','/tmp:rw,exec,nosuid,nodev,size=2147483648,mode=1777',
          '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONNOUSERSITE=1',
          '-e','TORCH_HOME=/mnt/ojc/workplace2/dh_history_rollout/cache/torch',
          '-e','XDG_CACHE_HOME=/tmp/xdg','-e','HF_HUB_OFFLINE=1',
          '-e','TRITON_CACHE_DIR=/tmp/triton','-e','TORCHINDUCTOR_CACHE_DIR=/tmp/inductor','-e','CUDA_CACHE_PATH=/tmp/cuda',
          '-e','OMP_NUM_THREADS=2','-e','MKL_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=1',
          '-e','CUBLAS_WORKSPACE_CONFIG=:4096:8','-e','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0',
          '-w',str(REPO),'--entrypoint','/mnt/ojc/miniconda3/envs/dh_moe/bin/python',IMAGE,
          '-u',str(RUN/'code/probe.py'),'--branch',branch,'--output',str(out),
          '--width','1024','--storage','cpu']
    identity=subprocess.check_output(command,text=True).strip()
    rows.append({'gpu':gpu,'branch':branch,'container':container,'id':identity,'command':command,'launched_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    temporary=RUN/'queue.tmp'
    temporary.write_text(json.dumps(rows,indent=2)+'\n')
    temporary.replace(queue)
    print('LAUNCHED',branch,'GPU',gpu,'CONTAINER',identity,flush=True)
