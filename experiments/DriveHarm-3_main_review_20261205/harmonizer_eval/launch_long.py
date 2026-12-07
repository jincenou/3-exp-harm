"""Resume eight frozen checkpoint/history methods on two explicitly selected GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import threading
from .common import ROOT, RUN, EXPECTED, read_json, save_json, sha, source_identity

OUT = ROOT / 'runs/shared_long_512x288_20261205'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', nargs=2, type=int, default=[0, 1])
    args = parser.parse_args()
    assert len(set(args.gpus)) == 2
    lock = (OUT / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read_json(OUT / 'protocol.json')
    assert protocol['status'] == 'frozen_before_predictions'
    assert source_identity() == read_json(RUN / 'protocol.json')['runtime_sources']
    for path, expected in EXPECTED.items():
        assert sha(path) == expected, path
    for checkpoint in protocol['checkpoints'].values():
        assert sha(checkpoint['path']) == checkpoint['sha256']
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT / name) == expected, name
    assert sha(OUT / 'records.jsonl') == protocol['records_sha256']
    assert sha(OUT / 'preflight.json') == protocol['preflight_sha256']
    assert sha(protocol['fvd_clip_source']) == protocol['fvd_clip_source_sha256']
    methods = [(model, branch) for model in ('official', 'trained3000') for branch in ('A0', 'A1', 'A2', 'A3')]
    status = {'stage': 'running', 'protocol_sha256': sha(OUT / 'protocol.json'),
              'launcher_sha256': sha(__file__), 'gpu_lanes': args.gpus,
              'scope': 'eight 512x288 frozen checkpoint/history methods; shared FID/DINO scoring',
              'remaining_extensions': ['LPIPS', 'FVD', 'cross-method comparisons and final audit'],
              'methods': {m + '_' + b: {'stage': 'pending'} for m, b in methods}}
    mutex = threading.Lock()

    def update(method, stage, **extra):
        with mutex:
            status['methods'][method] = dict(stage=stage, **extra)
            status['updated_utc'] = datetime.now(timezone.utc).isoformat()
            save_json(OUT / 'queue.json', status)
            print('LONG_QUEUE', method, stage, flush=True)

    def lane(gpu, assigned):
        for model, branch in assigned:
            method = model + '_' + branch
            dest = OUT / 'methods' / method
            dest.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, DH_EVAL_GPU=str(gpu), PYTHONDONTWRITEBYTECODE='1')
            try:
                steps = [
                    ('inference', dest / 'inference_complete.json',
                     ['bash', 'run_eval.sh', '-m', 'harmonizer_eval.long_worker', '--model', model, '--branch', branch]),
                    ('scoring', dest / 'scores/summary.json',
                     ['bash', 'run_eval.sh', '--score', '-m', 'harmonizer_eval.score_predictions',
                      '--manifest', str(dest / 'scoring_manifest.jsonl'), '--model-card', str(dest / 'model_card.json'),
                      '--output', str(dest / 'scores'), '--scene-bootstrap']),
                ]
                for stage, receipt, command in steps:
                    if receipt.exists():
                        result = read_json(receipt)
                        assert result['status'] == 'complete' and result['model_id'] == method
                        if stage == 'inference':
                            assert result['protocol_sha256'] == status['protocol_sha256']
                            assert sha(dest / 'scoring_manifest.jsonl') == result['scoring_manifest_sha256']
                            assert sha(dest / 'predictions.jsonl') == result['predictions_manifest_sha256']
                        else:
                            contract = read_json(dest / 'scores/protocol.json')
                            assert sha(dest / 'scores/protocol.json') == result['protocol_sha256']
                            assert sha(dest / 'scores/features.npz') == result['features_sha256']
                            assert sha(dest / 'scoring_manifest.jsonl') == contract['manifest_sha256']
                            assert sha(dest / 'model_card.json') == contract['model_card_sha256']
                        continue
                    free = int(subprocess.check_output([
                        'nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                    assert free >= 32000, f'GPU {gpu} has only {free} MiB free; preserving other jobs'
                    update(method, stage, gpu=gpu, log=str(dest / (stage + '.log')))
                    with (dest / (stage + '.log')).open('a') as stream:
                        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                    assert receipt.exists() and read_json(receipt)['status'] == 'complete'
                update(method, 'core_scored', gpu=gpu)
            except Exception as error:
                update(method, 'failed', gpu=gpu, error=str(error))
                raise

    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, gpu, methods[i::2]) for i, gpu in enumerate(args.gpus)]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    status['stage'] = 'failed' if errors else 'core_scoring_complete_extensions_pending'
    status['errors'] = errors
    status['updated_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(OUT / 'queue.json', status)
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
