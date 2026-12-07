"""Launch one bounded E32 DDP diagnostic after the storage audit passes."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess

RUN = Path(__file__).resolve().parents[1]
OLD = Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment')
IMAGE = 'sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624'


def private_memory_bytes(pid):
    groups = [line.split(':', 2) for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines()]
    mounts = [line.split() for line in Path('/proc/mounts').read_text().splitlines()]
    # This host uses a hybrid hierarchy: the memory controller is cgroup v1,
    # even though it also exposes an unrelated 0:: unified hierarchy.
    memory_groups = [row for row in groups if 'memory' in row[1].split(',')]
    if memory_groups:
        mount = next(row[1] for row in mounts if row[2] == 'cgroup' and 'memory' in row[3].split(','))
        path = Path(mount) / memory_groups[0][2].lstrip('/') / 'memory.stat'
        stats = {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
        return stats['total_rss'] + stats.get('total_shmem', 0)
    relative = next(row[2] for row in groups if row[0] == '0' and not row[1])
    mount = next(row[1] for row in mounts if row[2] == 'cgroup2')
    path = Path(mount) / relative.lstrip('/') / 'memory.stat'
    stats = {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
    return stats['anon'] + stats['shmem']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=['S1', 'B1', 'B2'], required=True)
    parser.add_argument('--gpus', required=True)
    args = parser.parse_args()
    if json.loads((RUN/'argument_parse_check.json').read_text())['exit_code'] != 0:
        raise RuntimeError('torchrun argument-boundary check failed')
    if json.loads((RUN/'local_communication_check.json').read_text())['exit_code'] != 0:
        raise RuntimeError('Container local communication check failed')
    gpus = [int(x) for x in args.gpus.split(',')]
    if len(gpus) not in [2, 4, 8] or len(gpus) != len(set(gpus)) or not set(gpus) <= set(range(8)):
        raise ValueError('Use two, four, or eight distinct available GPU IDs')
    for branch in ['B1', 'B2']:
        evidence = RUN.parent / 'self_rollout_fullres_storage_audit_20261206_r7' / 'probes' / branch / 'result.json'
        result = json.loads(evidence.read_text())
        audit = result.get('storage_audit', {})
        if (result.get('status') != 'passed' or len(result.get('updates', [])) != 2
                or audit.get('failures') != [] or audit.get('actual_backward_unpack_byte_hash_checks', 0) == 0):
            raise RuntimeError(f'Full-resolution storage audit is incomplete: {branch}')
    measured_peaks = []
    for branch in ['B1', 'B2']:
        exact_path = RUN.parent / 'self_rollout_broadcast_storage_20261206_r9' / 'probes' / branch / 'result.json'
        exact = json.loads(exact_path.read_text())
        if exact.get('fixed_vjp_exact_on_tested_steps') != {'gpu_fixed_vjp': True, 'cpu_fixed_vjp': True}:
            raise RuntimeError(f'Broadcast storage model comparison is incomplete: {branch}')
        capacity_path = RUN.parent / 'self_rollout_broadcast_fullres_20261206_r10' / 'probes' / branch / 'result.json'
        capacity = json.loads(capacity_path.read_text())
        if capacity.get('status') != 'passed' or len(capacity.get('updates', [])) != 2:
            raise RuntimeError(f'Broadcast storage full-resolution capacity witness is incomplete: {branch}')
        measured_peaks.extend(s['max_host_rss_bytes'] for s in capacity['updates'])
    per_rank_budget = 24 * 2**30 if args.branch == 'S1' else max(measured_peaks) + 2 * 2**30
    rows = json.loads((RUN / 'queue.json').read_text()) if (RUN / 'queue.json').exists() else []
    if args.branch in [r['branch'] for r in rows]:
        raise RuntimeError('This branch already has a recorded launch; inspect it rather than restarting')
    active = []
    for row in rows:
        state = subprocess.run(['docker', 'inspect', '--format', '{{json .State}}', row['id']], text=True, capture_output=True)
        if state.returncode == 0 and json.loads(state.stdout)['Running']:
            active.append(row)
    if any(set(gpus) & set(row['gpus']) for row in active):
        raise RuntimeError('GPU already assigned to another active diagnostic in this run')
    temporal_ranks = sum(len(r['gpus']) for r in active if r['branch'] != 'S1')
    if args.branch != 'S1' and temporal_ranks + len(gpus) > 8:
        raise RuntimeError('At most eight temporal ranks are allowed')
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
    # MemAvailable already excludes the live anonymous memory of our active jobs.
    # Add that back, then reserve their full future peaks to avoid a launch race
    # while a previous job is still initializing or between microbatches.
    active_reservations = 0
    active_nonreclaimable = 0
    for row in active:
        state = json.loads(subprocess.check_output(['docker', 'inspect', '--format', '{{json .State}}', row['id']], text=True))
        if not state['Running']:
            continue
        active_nonreclaimable += private_memory_bytes(state['Pid'])
        active_reservations += row['host_peak_reservation_bytes']
    new_reservation = int(len(gpus) * per_rank_budget)
    margin = 48 * 2**30
    remaining_after_peaks = available + active_nonreclaimable - active_reservations - new_reservation
    if remaining_after_peaks < margin:
        raise RuntimeError(f'Future host RAM margin {remaining_after_peaks / 2**30:.1f} GiB is below the required 48 GiB; no launch')
    threshold = 45000 if args.branch == 'S1' else 41000
    free = {}
    for gpu in gpus:
        free[gpu] = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
        if free[gpu] < threshold:
            raise RuntimeError(f'GPU {gpu} has {free[gpu]} MiB free; need {threshold}')
    output = RUN / 'probes' / args.branch
    if output.exists():
        raise RuntimeError('Output exists; refusing to overwrite')
    single = args.branch == 'S1'
    manifest = OLD / 'data' / ('single_frames.jsonl' if single else 'windows_W9.jsonl')
    ledger = OLD / 'data' / ('ledger_single_seed20261203_steps10000_E32_v2.jsonl' if single else 'ledger_temporal_seed20261203_steps1500_E32_v2.jsonl')
    container = 'dh-ddp-r8-' + args.branch.lower()
    command = [
        'docker', 'run', '--detach', '--name', container, '--network', 'none', '--read-only',
        '--security-opt=no-new-privileges', '--cap-drop', 'ALL', '--gpus', '"device=' + ','.join(map(str, gpus)) + '"',
        '--user', f'{os.getuid()}:{os.getgid()}', '--memory', str(len(gpus) * (32 if single else 160)) + 'g',
        '--shm-size', '4g', '--mount', 'type=bind,src=/mnt,dst=/mnt,readonly',
        '--mount', f'type=bind,src={RUN},dst={RUN}',
        '--mount', 'type=bind,src=/etc/passwd,dst=/etc/passwd,readonly',
        '--mount', 'type=bind,src=/etc/group,dst=/etc/group,readonly',
        '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=2147483648,mode=1777',
    ]
    environment = {
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
        'TORCH_HOME': '/mnt/ojc/workplace2/dh_history_rollout/cache/torch',
        'XDG_CACHE_HOME': '/tmp/xdg', 'HF_HUB_OFFLINE': '1',
        'TRITON_CACHE_DIR': '/tmp/triton', 'TORCHINDUCTOR_CACHE_DIR': '/tmp/inductor',
        'CUDA_CACHE_PATH': '/tmp/cuda', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
        'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '0', 'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1',
        'NCCL_SOCKET_IFNAME': 'lo', 'GLOO_SOCKET_IFNAME': 'lo',
    }
    for key, value in environment.items():
        command.extend(['-e', key + '=' + value])
    command.extend([
        '-w', str(RUN), '--entrypoint', '/mnt/ojc/miniconda3/envs/dh_moe/bin/python', IMAGE,
        '-m', 'torch.distributed.run', '--rdzv-backend=static', '--master-addr=127.0.0.1', '--master-port=29500', '--node-rank=0', '--nnodes=1', f'--nproc-per-node={len(gpus)}', '--max-restarts=0', '--',
        str(RUN / 'code/train_probe.py'), '--engineering', '--max-updates', '2', '--workers', '2',
        '--config', str(RUN / 'configs' / (args.branch + '.json')),
        '--manifest', str(manifest), '--ledger', str(ledger), '--branch', args.branch, '--run', str(output),
    ])
    identity = subprocess.check_output(command, text=True).strip()
    rows.append({'branch': args.branch, 'gpus': gpus, 'id': identity, 'container': container, 'command': command,
                 'launched_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 'gpu_free_mib_before_launch': free, 'host_available_bytes_before_launch': available,
                 'host_peak_reservation_bytes': new_reservation,
                 'host_margin_after_reserved_peaks_bytes': remaining_after_peaks, 'formal_training': False})
    temp = RUN / 'queue.tmp'
    temp.write_text(json.dumps(rows, indent=2) + '\n')
    temp.replace(RUN / 'queue.json')
    print('LAUNCHED', args.branch, gpus, identity, flush=True)


if __name__ == '__main__':
    main()
