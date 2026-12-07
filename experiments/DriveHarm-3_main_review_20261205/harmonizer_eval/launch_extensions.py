"""Run the frozen eight-method LPIPS/FVD benchmark with resumable GPU lanes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import threading
from .common import ROOT, read_json, save_json, sha

OUT = ROOT / 'runs/shared_extensions_512x288_20261205'
LONG = ROOT / 'runs/shared_long_512x288_20261205'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', nargs='+', type=int, default=[2, 3])
    args = parser.parse_args()
    assert len(args.gpus) == len(set(args.gpus))
    handle = (OUT / 'queue.lock').open('w')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read_json(OUT / 'protocol.json')
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT / name) == expected, name
    assert sha(LONG / 'protocol.json') == protocol['core_long_protocol_sha256']
    assert sha(OUT / 'clips.jsonl') == protocol['clips_sha256']
    methods = [m + '_' + b for m in ('official', 'trained3000') for b in ('A0', 'A1', 'A2', 'A3')]
    status = {'stage': 'running', 'protocol_sha256': sha(OUT / 'protocol.json'),
              'launcher_sha256': sha(__file__), 'gpus': args.gpus,
              'methods': {m: {'stage': 'pending'} for m in methods}}
    mutex = threading.Lock()

    def update(method, stage, **extra):
        with mutex:
            status['methods'][method] = dict(stage=stage, **extra)
            status['updated_utc'] = datetime.now(timezone.utc).isoformat()
            save_json(OUT / 'queue.json', status)
            print('EXTENSION_QUEUE', method, stage, flush=True)

    def lane(gpu, assigned):
        for method in assigned:
            dest = OUT / 'methods' / method
            source = LONG / 'methods' / method
            dest.mkdir(parents=True, exist_ok=True)
            try:
                core = read_json(source / 'scores/summary.json')
                assert core['status'] == 'complete' and core['model_id'] == method
                receipt = dest / 'summary.json'
                if receipt.exists():
                    result = read_json(receipt)
                    assert result['status'] == 'complete' and result['model_id'] == method
                    identity = result['identity']
                    assert identity['extension_protocol_sha256'] == status['protocol_sha256']
                    assert identity['manifest_sha256'] == sha(source / 'scoring_manifest.jsonl')
                    assert identity['core_summary_sha256'] == sha(source / 'scores/summary.json')
                    for name, expected in result['artifact_sha256'].items():
                        assert sha(dest / name) == expected
                else:
                    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                    assert free >= 16000, f'GPU {gpu} free memory only {free} MiB'
                    update(method, 'scoring', gpu=gpu, log=str(dest / 'scoring.log'))
                    env = dict(os.environ, DH_EVAL_GPU=str(gpu), PYTHONDONTWRITEBYTECODE='1')
                    cmd = ['bash', 'run_eval.sh', '--score', '-m', 'harmonizer_eval.score_extensions',
                           '--manifest', str(source / 'scoring_manifest.jsonl'),
                           '--core-scores', str(source / 'scores'), '--output', str(dest)]
                    with (dest / 'scoring.log').open('a') as stream:
                        subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                    assert read_json(receipt)['status'] == 'complete'
                update(method, 'complete', gpu=gpu)
            except Exception as error:
                update(method, 'failed', gpu=gpu, error=str(error))
                raise

    errors = []
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(lane, gpu, methods[i::len(args.gpus)]) for i, gpu in enumerate(args.gpus)]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    status['stage'] = 'failed' if errors else 'scores_complete_comparison_audit_pending'
    status['errors'] = errors
    status['updated_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(OUT / 'queue.json', status)
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
