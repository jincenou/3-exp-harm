"""Run eight independent, bounded engineering witnesses on GPUs 0--7."""
from pathlib import Path
import argparse,json,os,subprocess,time

RUN=Path(__file__).resolve().parents[1]
REPO=RUN.parents[1]
IMAGE='sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624'
jobs=[(0,'S1',512,'gpu'),(1,'B1',512,'gpu'),(2,'B2',512,'gpu'),(3,'B1',512,'cpu'),
      (4,'B2',512,'cpu'),(5,'B1',1024,'cpu'),(6,'B2',1024,'cpu'),(7,'S1',1024,'gpu')]
parser=argparse.ArgumentParser();parser.add_argument("--gpus",type=int,nargs="+",required=True);args=parser.parse_args()
jobs=[j for j in jobs if j[0] in args.gpus]
running=[]
for gpu,branch,width,storage in jobs:
    name=f'{branch}_{width}_{storage}';out=RUN/'probes_gpu_repeat'/name
    if out.exists():raise RuntimeError(f'Refuse to overwrite probe {out}')
    container=f'dh-memory-r2repeat-{name.lower()}'
    command=['docker','run','--rm','--name',container,'--network','none','--read-only',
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
      '-u',str(RUN/'code/probe_v2.py'),'--width',str(width),'--branch',branch,'--storage',storage,'--output',str(out)]
    log=(RUN/'logs'/f'{name}_repeat.log').open('a');p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    running.append({'gpu':gpu,'name':name,'container':container,'pid':p.pid,'command':command,'process':p,'log':log})
    print('LAUNCHED',name,'GPU',gpu,'PID',p.pid,flush=True)
def save():
    data=[{k:v for k,v in j.items() if k not in ('process','log')}|{'returncode':j['process'].poll()} for j in running]
    target=RUN/('queue_repeat_'+ '_'.join(map(str,args.gpus))+'.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(target)
save()
while any(j['process'].poll() is None for j in running):
    save();time.sleep(2)
save()
for j in running:
    j['log'].close();print('FINISHED',j['name'],j['process'].returncode,flush=True)
