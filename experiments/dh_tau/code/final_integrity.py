"""Final, fail-closed CPU/stdlib audit. Run only after both queues complete.

Independent main/controlled selection and main test aggregation; no model import,
GPU, metric recomputation, or modification of experiment artifacts. PNG validation
checks bytes, IHDR and chunk CRCs. It does not reproduce floating-point metrics.
"""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time
import traceback
import zlib

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
METRICS = ['lpips', 'psnr', 'ssim']
ALL_METRICS = METRICS + ['asset_' + k for k in METRICS] + ['input_' + k for k in METRICS]
MANIFEST_HASH = {'val': '81f75f378022523136f8a732bcc5a2c4ff33d2fbeb0d674d77487d948e7e8fe1',
                 'test': '5b3a485617803fc5b1477a177f9c97e7ae4275efb010bafe328cf936a93b33d0'}
COUNTS = {'val': 1705, 'test': 1635}
HASH_CACHE = {}
PNG_CACHE = set()
INVENTORY = {}
STATE = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    path = Path(path)
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in HASH_CACHE:
        with path.open('rb') as stream:
            HASH_CACHE[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    value = HASH_CACHE[key]
    INVENTORY[str(path)] = {'sha256': value, 'bytes': stat.st_size}
    return value


def read(path):
    path = Path(path)
    sha(path)
    return json.loads(path.read_text())


def jsonl(path):
    path = Path(path)
    sha(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(value, compact=False, unicode=False):
    options = {'sort_keys': True, 'allow_nan': False, 'ensure_ascii': not unicode}
    if compact:
        options['separators'] = (',', ':')
    return hashlib.sha256(json.dumps(value, **options).encode()).hexdigest()


def equal(actual, expected, message):
    require(actual == expected, f'{message}: actual={str(actual)[:250]} expected={str(expected)[:250]}')


def close(actual, expected, message):
    if expected is None:
        require(actual in (None, ''), message)
    else:
        require(actual not in (None, '') and math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10),
                f'{message}: {actual} != {expected}')


def rows_csv(path, count=None):
    path = Path(path)
    sha(path)
    with path.open(newline='') as stream:
        result = list(csv.DictReader(stream))
    if count is not None:
        equal(len(result), count, f'CSV coverage {path}')
    return result


def required_files(directory, names):
    for name in names:
        path = directory / name
        require(path.is_file() and path.stat().st_size > 0, f'Missing/empty report: {path}')
        sha(path)


def png(path, expected, size=(1024, 576)):
    path = Path(path)
    equal(sha(path), expected, f'PNG hash {path}')
    key = (str(path), expected, size)
    if key in PNG_CACHE:
        return
    with path.open('rb') as stream:
        equal(stream.read(8), b'\x89PNG\r\n\x1a\n', f'PNG signature {path}')
        found_header = found_data = False
        while True:
            header = stream.read(8)
            require(len(header) == 8, f'Truncated PNG {path}')
            length, kind = struct.unpack('>I4s', header)
            require(length < 100_000_000, f'Implausible PNG chunk {path}')
            value, crc = stream.read(length), stream.read(4)
            require(len(value) == length and len(crc) == 4, f'Truncated PNG chunk {path}')
            equal(zlib.crc32(kind + value) & 0xffffffff, struct.unpack('>I', crc)[0], f'PNG CRC {path}')
            if kind == b'IHDR':
                equal(struct.unpack('>II', value[:8]), size, f'PNG dimensions {path}')
                require(value[8] == 8 and value[9] in (0, 2, 4, 6), f'PNG format {path}')
                found_header = True
            if kind == b'IDAT':
                found_data = True
            if kind == b'IEND':
                require(found_header and found_data and not stream.read(1), f'PNG termination {path}')
                break
    PNG_CACHE.add(key)


def finite_metrics(row, keys=ALL_METRICS):
    for metric in keys:
        value = row.get(metric)
        if metric.startswith('asset_') and value is None:
            continue
        require(isinstance(value, (int, float)) and math.isfinite(value), f'Invalid metric {metric}: {row.get("id")}')


def macro(rows, metrics=METRICS):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene']].append(row)
    require(bool(groups), 'Empty aggregate')
    scene_values = {scene: {key: statistics.fmean(r[key] for r in part if r.get(key) is not None)
                           if any(r.get(key) is not None for r in part) else None for key in metrics}
                    for scene, part in groups.items()}
    return {key: statistics.fmean(v[key] for v in scene_values.values() if v[key] is not None)
            if any(v[key] is not None for v in scene_values.values()) else None for key in metrics}


def main_identity(split, tau):
    return {'protocol_sha256': sha(ROOT / 'audit/protocol.json'), 'manifest_sha256': sha(ROOT / f'audit/{split}.jsonl'),
            'core_sha256': sha(ROOT / 'code/core.py'), 'scan_sha256': sha(ROOT / 'code/scan.py'),
            'tau': tau, 'protocol': 'single_history0'}


def audit_protocol_sources():
    protocol = read(ROOT / 'audit/protocol.json')
    equal(protocol['grid'], GRID, 'Protocol grid')
    equal((protocol['history_frames'], protocol['batch'], protocol['seed']), (0, 1, 42), 'Numerical protocol')
    for path, expected in [(ROOT / 'code/core.py', protocol['metric_source_sha256']),
                           (ROOT / 'code/pix2pix_turbo_harmonizer.py', protocol['wrapper_sha256']),
                           (Path(protocol['model_weights']), protocol['weights_sha256']),
                           (ROOT / 'cache/torch/hub/checkpoints/vgg16-397923af.pth', protocol['vgg_backbone_sha256'])]:
        equal(sha(path), expected, f'Frozen implementation/weights {path}')
    # LPIPS is supplied by the pinned image, not the host conda directory.
    # Inspect its bytes without mounting experiment data or exposing a GPU.
    probe = ('import glob,hashlib,json; '
             'p=glob.glob("/usr/local/lib/python*/dist-packages/lpips/weights/v0.1/vgg.pth"); '
             'assert len(p)==1,p; '
             'print(json.dumps({"path":p[0],"sha256":hashlib.sha256(open(p[0],"rb").read()).hexdigest()}))')
    inspected = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--read-only',
                                '--security-opt=no-new-privileges', '--cap-drop', 'ALL',
                                '--entrypoint', 'python3', protocol['image'], '-B', '-c', probe],
                               text=True, capture_output=True, timeout=60, check=True)
    lpips_blob = json.loads(inspected.stdout)
    equal(lpips_blob['sha256'], protocol['lpips_weights_sha256'], 'Pinned image LPIPS weights')
    smoke = read(ROOT / 'audit/smoke.json')
    equal(smoke['status'], 'passed', 'Smoke status')
    equal(smoke['protocol_sha256'], sha(ROOT / 'audit/protocol.json'), 'Smoke protocol')
    equal(smoke['code_sha256'], sha(ROOT / 'code/smoke.py'), 'Smoke code')
    equal(smoke['frozen_before'], protocol['frozen_parameters_sha256'], 'Smoke frozen state before')
    equal(smoke['frozen_after'], smoke['frozen_before'], 'Smoke frozen state after')
    equal(smoke['repeat_250_max_abs_error'], 0, 'Reentrant tau smoke')
    conditions = {}
    for event in smoke['events']:
        require(event['dit_calls'] == 1, 'Smoke forward count')
        if event['tau'] in conditions:
            for key in ('sigma_actual', 'dit_time_actual'):
                equal(event[key], conditions[event['tau']][key], 'Smoke repeated condition')
        conditions[event['tau']] = event
    equal(set(conditions), set(GRID), 'Smoke tau coverage')
    equivalence = read(ROOT / 'audit/resume_instrumentation_equivalence.json')
    equal(equivalence['status'], 'passed', 'Instrumentation parity')
    equal(equivalence['old_protocol_sha256'], sha(ROOT / 'audit/protocol.json'), 'Instrumentation protocol')
    equal(equivalence['instrumentation_sha256'], sha(ROOT / 'code/instrumented_entry.py'), 'Instrumentation code')
    equal({event['tau'] for event in equivalence['events']}, set(GRID), 'Instrumentation parity grid')
    for event in equivalence['events']:
        equal(event['image_exact'], True, 'Instrumentation exact PNG parity')
        require(all(value == 0 for value in event['metric_delta'].values()), 'Instrumentation metric parity')
        for key in ('sigma_actual', 'dit_time_actual'):
            equal(event[key], conditions[event['tau']][key], 'Instrumentation actual condition parity')
    STATE['conditions'] = conditions
    manifests = {}
    source_checks = 0
    for split, count in COUNTS.items():
        path = ROOT / f'audit/{split}.jsonl'
        equal(sha(path), MANIFEST_HASH[split], f'Fixed {split} manifest')
        records = jsonl(path)
        equal(len(records), count, f'{split} count')
        manifests[split] = {r['exposure_id']: r for r in records}
        equal(len(manifests[split]), count, f'{split} unique IDs')
        for row in records:
            for role in ('input', 'gt', 'target', 'mask'):
                equal(sha(row['paths'][role]), row['files'][role]['sha256'], f'Source {split}/{row["exposure_id"]}/{role}')
                source_checks += 1
    equal(set(manifests['val']) & set(manifests['test']), set(), 'Split exposure leakage')
    equal({r['scene'] for r in manifests['val'].values()} & {r['scene'] for r in manifests['test'].values()}, set(), 'Split scene leakage')
    STATE['manifests'] = manifests
    return {'source_file_checks': source_checks, 'fixed_pair_count': 3340, 'weights_sha256': protocol['weights_sha256'],
            'parameter_state_evidence': 'before/after accepted smoke; weight bytes now rehashed, no model instantiated',
            'lpips_pinned_image_weight_probe': lpips_blob,
            'smoke_actual_conditions': {str(t): {k: conditions[t][k] for k in ('sigma_actual', 'dit_time_actual')} for t in GRID}}


def audit_main_rows():
    manifests = STATE['manifests']
    tables, hashes, paths = {}, {}, {}
    for split, records in manifests.items():
        tables[split], row_hashes = {}, []
        for tau in GRID:
            directory = ROOT / f'runs/single/{split}/tau_{tau}'
            identity = main_identity(split, tau)
            equal(read(directory / 'identity.json'), identity, f'Main identity {split}/{tau}')
            equal({p.stem for p in (directory / 'rows').glob('*.json')}, set(records), f'Main row coverage {split}/{tau}')
            equal({p.stem for p in (directory / 'images').glob('*.png')}, set(records), f'Main PNG coverage {split}/{tau}')
            table = {}
            for sid in sorted(records):
                path = directory / f'rows/{sid}.json'
                row = read(path)
                expected = {'id': sid, 'scene': records[sid]['scene'], 'camera': records[sid]['camera'],
                            'edited': records[sid]['edited'], 'tau': tau, 'protocol': 'single_history0',
                            'render_version': 'production_fd16d868f91f8388', 'identity_sha256': digest(identity), 'dit_calls': 1}
                for key, value in expected.items():
                    equal(row.get(key), value, f'Main metadata {split}/{tau}/{sid}/{key}')
                finite_metrics(row)
                require(all(row['asset_' + k] is None for k in METRICS) if records[sid]['bbox'] is None
                        else all(row['asset_' + k] is not None for k in METRICS), 'Main asset metric support')
                png(directory / f'images/{sid}.png', row['image_sha256'])
                row_hashes.append((tau, sid, sha(path)))
                paths[str(path)] = row
                table[sid] = row
            tables[split][tau] = table
        for sid in records:
            for key in ('input_lpips', 'input_psnr', 'input_ssim'):
                values = [tables[split][tau][sid][key] for tau in GRID]
                require(max(values) - min(values) <= 1e-6, f'Input changed with tau {split}/{sid}/{key}')
            equal(len({json.dumps(tables[split][tau][sid]['roi']) for tau in GRID}), 1, f'ROI changed with tau {split}/{sid}')
        hashes[split] = digest(row_hashes, compact=True, unicode=True)
    equal(len(paths), 23380, 'Primary candidate count')
    STATE.update(tables=tables, row_hashes=hashes, main_paths=paths)
    return {'rows': len(paths), 'per_split_rows': {split: len(records) * 7 for split, records in manifests.items()},
            'row_set_sha256': hashes, 'png_crc_and_dimensions_checked': len(paths)}


def audit_runtime():
    preserved = read(ROOT / 'audit/review_preserved_audit.json')
    equal(preserved['status'], 'passed', 'Prior row evidence status')
    old = {r['row_path']: r for r in preserved['records']}
    equal(len(old), 2355, 'Prior exact exempt count')
    for key, value in preserved['identity'].items():
        current = {'protocol_sha256': sha(ROOT / 'audit/protocol.json'), 'core_sha256': sha(ROOT / 'code/core.py'),
                   'scan_sha256': sha(ROOT / 'code/scan.py'), 'wrapper_sha256': sha(ROOT / 'code/pix2pix_turbo_harmonizer.py'),
                   'weights_sha256': read(ROOT / 'audit/protocol.json')['weights_sha256']}[key]
        equal(value, current, f'Preserved identity {key}')
    starts, predictions, commits, finished, run_logs = {}, {}, defaultdict(list), set(), {}
    logs = sorted((ROOT / 'logs/runtime').glob('*.jsonl'))
    require(bool(logs), 'Missing runtime logs')
    for log in logs:
        for event in jsonl(log):
            run = event['run_id']
            if event['event'] == 'start':
                require(run not in starts, f'Duplicate runtime start {run}')
                starts[run] = event
                run_logs[run] = str(log)
            elif event['event'] == 'prediction':
                key = (run, event['index'])
                require(key not in predictions, f'Duplicate prediction {key}')
                predictions[key] = event
            elif event['event'] == 'row_commit':
                commits[event['record']].append(event)
            elif event['event'] == 'complete':
                finished.add(run)
    old_count, live_count, used_runs, used_predictions = 0, 0, set(), set()
    for path, row in STATE['main_paths'].items():
        if path in old:
            equal(sha(path), old[path]['row_sha256'], f'Preserved row bytes {path}')
            equal(row['image_sha256'], old[path]['expected_image_sha256'], f'Preserved PNG bytes {path}')
            equal(old[path]['has_recorded_sigma_hook'], False, 'Historical hook disclosure')
            old_count += 1
            continue
        matching = [e for e in commits[path] if e['record_sha256'] == sha(path)]
        require(bool(matching), f'No exact live row commit: {path}')
        valid = []
        for event in matching:
            run = event['run_id']
            start = starts[run]
            equal(start['target'], 'code/scan.py', 'Main runtime target')
            for key, file in [('code_sha256', 'code/instrumented_entry.py'), ('target_sha256', 'code/scan.py'),
                              ('core_sha256', 'code/core.py'), ('protocol_sha256', 'audit/protocol.json')]:
                equal(start[key], sha(ROOT / file), f'Runtime start identity {run}/{key}')
            key = (run, event['prediction_index'])
            prediction = predictions[key]
            equal(event['id'], row['id'], 'Runtime ID')
            equal(event['tau'], row['tau'], 'Runtime tau')
            equal(event['image_sha256'], row['image_sha256'], 'Runtime PNG')
            equal(prediction['tau'], row['tau'], 'Prediction tau')
            equal(prediction['dit_calls'], 1, 'Prediction DiT calls')
            equal(prediction['input_shape'], [1, 16, 1, 72, 128], 'Single latent shape')
            reference = STATE['conditions'][row['tau']]
            for field in ('sigma_actual', 'dit_time_actual', 'sigma_dtype', 'dit_time_dtype'):
                equal(prediction[field], reference[field], f'Live condition {path}/{field}')
            for field in ('sigma_actual', 'dit_time_actual'):
                equal(event[field], prediction[field], f'Commit to prediction binding {path}/{field}')
            valid.append(key)
            used_runs.add(run)
        require(not (set(valid) & used_predictions), f'One live prediction used for two primary rows {path}')
        used_predictions.update(valid)
        live_count += 1
    equal(old_count, 2355, 'Preserved count')
    equal(live_count, 21025, 'Live-hook count')
    failures = {}
    for path in sorted((ROOT / 'audit/incidents').glob('*/incident.json')):
        incident = read(path)
        job = incident.get('failed_job')
        if not job:
            continue
        archived_path = path.parent / f'{job}.json'
        archived = read(archived_path)
        require(archived['status'] == 'failed' and archived['returncode'] != 0, 'Archived failure marker status')
        if archived['identity']['args'][0] not in ('code/scan.py', 'code/temporal.py'):
            continue
        eligible = [run for run in starts if Path(run_logs[run]).stem == job
                    and int(run.rsplit('_', 1)[1]) / 1e9 <= archived['finished']]
        require(bool(eligible), f'Archived job has no matching runtime start: {job}')
        failed_run = max(eligible, key=lambda run: int(run.rsplit('_', 1)[1]))
        equal(list(map(str, archived['identity']['args'])), [starts[failed_run]['target'], *starts[failed_run]['args']],
              'Archived failure/runtime argument binding')
        for key, runtime_key in [('script_sha256', 'target_sha256'), ('core_sha256', 'core_sha256'), ('protocol_sha256', 'protocol_sha256')]:
            equal(archived['identity'][key], starts[failed_run][runtime_key], 'Archived failure/runtime identity')
        failures[failed_run] = {'incident_path': str(path), 'incident_sha256': sha(path), 'failed_job': job,
                                'diagnosis': incident.get('diagnosis'), 'failed_job_marker_sha256': sha(archived_path),
                                'stderr_log': str(path.parent / f'{job}.log'), 'stderr_log_sha256': sha(path.parent / f'{job}.log'),
                                'recorded_failure_epoch': archived['finished'],
                                'current_job_status': read(ROOT / f'runs/jobs/{job}.json')['status']}
    STATE['runtime'] = {'starts': starts, 'predictions': predictions, 'commits': commits,
                        'finished': finished, 'used_predictions': used_predictions, 'run_logs': run_logs,
                        'archived_failures': failures}
    return {'preserved_without_per_frame_hooks': old_count, 'new_rows_bound_to_live_sigma_and_DiT_time': live_count,
            'live_producing_runs': len(used_runs), 'completed_live_runs': len(used_runs & finished),
            'interrupted_producing_runs': sorted(used_runs - finished), 'runtime_log_count': len(logs),
            'interrupted_producer_evidence': interrupted_producer_evidence(used_runs),
            'historical_limit': 'Prior 2355 rows have exact retained bytes and seven-tau smoke evidence, not individual live hooks.'}


def interrupted_producer_evidence(run_ids):
    """A failed job may have a valid committed prefix; missing commits never count."""
    runtime = STATE['runtime']
    output = []
    for run in sorted(set(run_ids) - runtime['finished']):
        path = runtime['run_logs'][run]
        failure = runtime['archived_failures'].get(run)
        used = [key for key in runtime['used_predictions'] if key[0] == run]
        output.append({'run_id': run, 'runtime_log': path, 'runtime_log_sha256': sha(path),
                       'status': 'archived_failed_run_with_valid_committed_prefix' if failure else 'no_complete_event_with_valid_committed_prefix',
                       'accepted_unique_committed_predictions': len(used), 'archived_failure': failure,
                       'rule': 'Only exact row_commit hashes linked to audited live predictions count; uncommitted predictions are excluded.'})
    return output


def verify_temporal_live_row(path, row, split):
    """Bind one new formal temporal row to actual sigma/time and one unused DiT.

    Reused rows must take the source/history audit path instead. Engineering
    outputs are outside the formal sequence manifest and are never passed here.
    """
    require(row.get('inference_reused') is None, 'Live temporal audit called on reused row')
    runtime = STATE['runtime']
    path = str(path)
    matching = [event for event in runtime['commits'].get(path, []) if event['record_sha256'] == sha(path)]
    require(bool(matching), f'No exact live temporal row commit: {path}')
    valid, runs = [], set()
    for event in matching:
        run = event['run_id']
        start = runtime['starts'][run]
        equal(start['target'], 'code/temporal.py', 'Temporal runtime target')
        for key, file in [('code_sha256', 'code/instrumented_entry.py'), ('target_sha256', 'code/temporal.py'),
                          ('core_sha256', 'code/core.py'), ('protocol_sha256', 'audit/protocol.json')]:
            equal(start[key], sha(ROOT / file), f'Temporal runtime start identity {run}/{key}')
        args = start['args']
        require('--limit-sequences' not in args and '--limit-frames' not in args, 'Engineering runtime used for formal temporal row')
        for option, expected in [('--split', split), ('--protocol', row['protocol']), ('--tau', str(row['tau']))]:
            require(option in args and args[args.index(option) + 1] == expected, f'Temporal runtime option {option}')
        key = (run, event['prediction_index'])
        prediction = runtime['predictions'][key]
        equal(event['id'], row['id'], 'Temporal runtime ID')
        equal(event['tau'], row['tau'], 'Temporal runtime tau')
        equal(event['image_sha256'], row['image_sha256'], 'Temporal runtime PNG')
        equal(prediction['tau'], row['tau'], 'Temporal prediction tau')
        equal(prediction['dit_calls'], 1, 'Temporal actual DiT calls')
        # The frozen causal video VAE maps 1/5 image frames to 1/2 latent frames.
        equal(prediction['input_shape'], [1, 16, 2 if row['history_frames'] == 4 else 1, 72, 128], 'Temporal latent shape')
        reference = STATE['conditions'][row['tau']]
        for field in ('sigma_actual', 'dit_time_actual', 'sigma_dtype', 'dit_time_dtype'):
            equal(prediction[field], reference[field], f'Temporal live condition {path}/{field}')
        for field in ('sigma_actual', 'dit_time_actual'):
            equal(event[field], prediction[field], f'Temporal commit/prediction binding {path}/{field}')
        valid.append(key)
        runs.add(run)
    equal(len(set(valid)), len(valid), f'Duplicate temporal live commit event {path}')
    require(not (set(valid) & runtime['used_predictions']), f'One live prediction used for multiple output rows {path}')
    runtime['used_predictions'].update(valid)
    return runs


def audit_main_selection_reports():
    selection = read(ROOT / 'audit/selection.json')
    equal(selection['candidate_grid'], GRID, 'Selection grid')
    equal(selection['protocol'], 'single_history0', 'Selection protocol')
    equal(selection['val_rows_sha256'], STATE['row_hashes']['val'], 'Validation lock row hash')
    for split in COUNTS:
        equal(selection[f'{split}_manifest_sha256'], MANIFEST_HASH[split], f'Selection {split} identity')
    equal(selection['quality_groups_sha256'], sha(ROOT / 'audit/quality_groups.json'), 'Selection groups identity')
    curves = {tau: macro(list(STATE['tables']['val'][tau].values())) for tau in GRID}
    best = min(GRID, key=lambda tau: (curves[tau]['lpips'], tau))
    equal(selection['global_tau'], best, 'Independent scene-macro validation selection')
    for tau in GRID:
        for metric in METRICS:
            close(selection['validation_curves'][str(tau)]['scene_equal'][metric], curves[tau][metric], 'Independent validation stored curve')
    equal(selection['script_sha256_at_selection'], sha(ROOT / 'code/analyze.py'), 'Frozen validation analysis code')
    values = sorted(row['input_lpips'] for row in STATE['tables']['val'][250].values())
    cuts = []
    for fraction in (1 / 3, 2 / 3):
        position = (len(values) - 1) * fraction
        lo, hi = math.floor(position), math.ceil(position)
        cuts.append(values[lo] + (values[hi] - values[lo]) * (position - lo))
    diagnostic = selection['gt_quality_diagnostic']
    equal(diagnostic['inference_known'], False, 'GT grouping deployability disclosure')
    equal(selection['reliable_quality_groups'], None, 'Main reliable quality groups unavailable')
    for actual, expected in zip(diagnostic['cuts'], cuts):
        close(actual, expected, 'Independent validation GT-tertile threshold')
    groups = ('low_input_lpips', 'middle_input_lpips', 'high_input_lpips')
    for index, group in enumerate(groups):
        ids_in_group = [sid for sid, row in STATE['tables']['val'][250].items()
                        if sum(row['input_lpips'] > cut for cut in cuts) == index]
        curve = {tau: macro([STATE['tables']['val'][tau][sid] for sid in ids_in_group])['lpips'] for tau in GRID}
        equal(diagnostic['tau_by_group'][group], min(GRID, key=lambda tau: (curve[tau], tau)), 'Independent validation GT-group choice')
    test = STATE['tables']['test']
    ids = sorted(test[250])
    choices = {'default_250': {sid: 250 for sid in ids}, 'global_fixed': {sid: best for sid in ids},
               'frame_oracle': {sid: min(GRID, key=lambda tau: (test[tau][sid]['lpips'], tau)) for sid in ids}}
    policies = {name: macro([test[mapping[sid]][sid] for sid in ids], ALL_METRICS) for name, mapping in choices.items()}
    policies['input'] = {key: policies['default_250']['input_' + key] for key in METRICS}
    table = rows_csv(ROOT / 'reports/test_policies.csv')
    by_policy = {r['policy']: r for r in table}
    equal(set(policies), set(by_policy), 'Exact main realizable/oracle policy set')
    summaries = read(ROOT / 'reports/test_policy_summaries.json')
    for policy, values in policies.items():
        row = by_policy[policy]
        equal(int(row['frames']), 1635, f'Policy frames {policy}')
        equal(int(row['scenes']), 4, f'Policy scenes {policy}')
        for key, value in values.items():
            if key.startswith('input_'):
                continue
            close(row.get(key), value, f'Test CSV independent {policy}/{key}')
            close(summaries[policy]['scene_equal'].get(key), value, f'Test JSON independent {policy}/{key}')
        if policy != 'input':
            gain = policies['default_250']['lpips'] - values['lpips']
            close(row['lpips_gain_vs_default'], gain, f'Gain {policy}')
            close(row['lpips_gain_vs_default_percent'], gain / policies['default_250']['lpips'] * 100, f'Gain percent {policy}')
    report_identity = read(ROOT / 'reports/report_identity.json')
    equal(report_identity['selection_sha256'], sha(ROOT / 'audit/selection.json'), 'Report selection identity')
    equal(report_identity['selection'], selection, 'Report frozen selection')
    equal(report_identity['analyze_sha256'], sha(ROOT / 'code/analyze.py'), 'Analysis code identity')
    all_rows = rows_csv(ROOT / 'reports/all_per_image.csv', 23380)
    equal({(r['split'], int(r['tau']), r['id']) for r in all_rows},
          {(split, tau, sid) for split, tables in STATE['tables'].items() for tau, rows in tables.items() for sid in rows}, 'Main CSV exact IDs')
    for row in all_rows:
        reference = STATE['tables'][row['split']][int(row['tau'])][row['id']]
        for metric in METRICS:
            close(row[metric], reference[metric], f'Main CSV source {row["id"]}/{metric}')
    candidate_table = rows_csv(ROOT / 'reports/candidate_scene_equal.csv', 14)
    for row in candidate_table:
        expected = macro(list(STATE['tables'][row['split']][int(row['tau'])].values()))
        for metric in METRICS:
            close(row[metric], expected[metric], 'Main candidate curve source values')
    scene_candidate_count = sum(len({r['scene'] for r in records.values()}) for records in STATE['manifests'].values()) * len(GRID)
    rows_csv(ROOT / 'reports/candidate_per_scene.csv', scene_candidate_count)
    frame_rows = rows_csv(ROOT / 'reports/test_frame_choices_and_regret.csv', 1635)
    for row in frame_rows:
        equal(int(row['oracle_tau']), choices['frame_oracle'][row['id']], 'Main per-frame oracle choice')
    rows_csv(ROOT / 'reports/test_policy_per_scene.csv', 4)
    required_files(ROOT / 'reports', ['实验结论.md', 'gt_quality_diagnostic_summary.json', 'test_regret_distributions.json'])
    required_files(ROOT / 'reports/figures', ['tau_curves.png', 'tau_curves.pdf', 'scene_curves_and_headroom.png', 'tau_winners_and_offline_quality.png'])
    panels = read(ROOT / 'reports/visuals/selection.json')
    equal(len(panels), 14, 'Main visual coverage')
    for panel in panels:
        require(panel['id'] in test[250], 'Main visual source ID')
        required_files(ROOT / 'reports', [panel['file']])
    STATE['selection'] = selection
    STATE['test_policies'] = policies
    return {'independent_global_tau': best, 'validation_scene_equal_curves': curves, 'independent_test_policies': policies,
            'selection_source_rows_sha256': STATE['row_hashes']['val'], 'test_source_rows_sha256': STATE['row_hashes']['test']}


def temporal_directory(split, protocol, tau, version, sequence):
    return ROOT / 'runs/temporal' / split / protocol / f'tau_{tau}' / sequence['scene'] / sequence['camera'] / version / sequence['sequence_id']


def audit_temporal():
    sequences = read(ROOT / 'audit/sequences.json')
    reuse_verification = read(ROOT / 'audit/temporal_equivalence.json')
    for key, path in [('core_sha256', 'code/core.py'), ('temporal_sha256', 'code/temporal.py'), ('protocol_sha256', 'audit/protocol.json')]:
        equal(reuse_verification['identity'][key], sha(ROOT / path), 'Temporal reuse engineering identity')
    data, identities, total, parity_count = {}, {}, 0, 0
    live_count, reused_count, live_runs = 0, 0, set()
    runtime_coverage = Counter()
    for split in COUNTS:
        data[split] = {}
        for protocol in ('B', 'A'):
            for tau in GRID:
                candidates = []
                for sequence in sequences['splits'][split]:
                    directory = temporal_directory(split, protocol, tau, sequences['dataset_version'], sequence)
                    identity = read(directory / 'identity.json')
                    keys = {'manifest_sha256': MANIFEST_HASH[split], 'sequences_sha256': sha(ROOT / 'audit/sequences.json'),
                            'core_sha256': sha(ROOT / 'code/core.py'), 'temporal_sha256': sha(ROOT / 'code/temporal.py'),
                            'protocol_sha256': sha(ROOT / 'audit/protocol.json'), 'engineering_only': False,
                            'protocol': protocol, 'tau': tau, 'history_tau': 250 if protocol == 'A' else tau,
                            'frames': sequence['frames'], 'sequence': sequence, 'dataset_version': sequences['dataset_version'],
                            'history_offsets': [-1, -2, -3, -4], 'precision': 'BF16', 'batch': 1, 'seed': 42}
                    for key, value in keys.items():
                        equal(identity.get(key), value, f'Temporal identity {directory}/{key}')
                    identity_hash = digest(identity, compact=True)
                    identities[str(directory)] = identity_hash
                    expected_ids = set(sequence['frames'])
                    equal({p.stem for p in (directory / 'rows').glob('*.json')}, expected_ids, 'Temporal row IDs')
                    equal({p.stem for p in (directory / 'images').glob('*.png')}, expected_ids, 'Temporal image IDs')
                    sequence_rows = []
                    for index, sid in enumerate(sequence['frames']):
                        row = read(directory / f'rows/{sid}.json')
                        metadata = STATE['manifests'][split][sid]
                        expected = {'id': sid, 'scene': sequence['scene'], 'camera': sequence['camera'],
                                    'sequence_id': sequence['sequence_id'], 'frame_index': index, 'protocol': protocol,
                                    'tau': tau, 'dit_calls': 1, 'history_frames': 4 if index >= 4 else 0,
                                    'timestamp_us': metadata['timestamp_us'], 'identity_sha256': identity_hash}
                        for key, value in expected.items():
                            equal(row.get(key), value, f'Temporal metadata {directory}/{sid}/{key}')
                        finite_metrics(row)
                        png(directory / f'images/{sid}.png', row['image_sha256'])
                        if index < 4:
                            single = STATE['tables'][split][tau][sid]
                            equal(row['image_sha256'], single['image_sha256'], 'Temporal warmup/single exact PNG parity')
                            for metric in ALL_METRICS:
                                equal(row.get(metric), single.get(metric), f'Temporal warmup/single metric {metric}')
                        history = []
                        if index >= 4:
                            hist_dir = temporal_directory(split, 'B', 250, sequences['dataset_version'], sequence) if protocol == 'A' else directory
                            for offset in [-1, -2, -3, -4]:
                                previous_id = sequence['frames'][index + offset]
                                previous = read(hist_dir / f'rows/{previous_id}.json')
                                timestamp = STATE['manifests'][split][previous_id]['timestamp_us']
                                require(timestamp < metadata['timestamp_us'], 'Non-past temporal history')
                                history.append({'id': previous_id, 'path': str(hist_dir / f'images/{previous_id}.png'),
                                                'image_sha256': previous['image_sha256'], 'timestamp_us': timestamp})
                        equal(row['history'], history, f'Temporal exact history {directory}/{sid}')
                        reused = row.get('inference_reused')
                        if reused:
                            equal(reused['verification'], str(ROOT / 'audit/temporal_equivalence.json'), 'Temporal reuse proof path')
                            kind = 'A250_equals_B250' if protocol == 'A' and tau == 250 else 'no_history_equals_single'
                            equal(reuse_verification[kind]['passed'], True, 'Temporal reuse proof status')
                            source = read(reused['record'])
                            equal(source['identity_sha256'], reused['source_identity_sha256'], 'Temporal reuse identity')
                            equal(source['image_sha256'], row['image_sha256'], 'Temporal reuse image')
                            for key in ALL_METRICS:
                                equal(source.get(key), row.get(key), f'Temporal reused metric {key}')
                            reused_count += 1
                            runtime_coverage[(split, protocol, 'reused_source_and_history')] += 1
                        else:
                            live_runs.update(verify_temporal_live_row(directory / f'rows/{sid}.json', row, split))
                            live_count += 1
                            runtime_coverage[(split, protocol, 'actual_live_hook')] += 1
                        sequence_rows.append(row)
                    complete = read(directory / 'complete.json')
                    equal(complete['identity_sha256'], identity_hash, 'Temporal completion identity')
                    equal(complete['frames'], len(sequence_rows), 'Temporal completion count')
                    equal(complete['history_frames_evaluated'], len(sequence_rows) - 4, 'Temporal full history count')
                    equal(complete['records_sha256'], digest(sequence_rows, compact=True), 'Temporal completion row digest')
                    candidates.extend(sequence_rows)
                data[split][(protocol, tau)] = candidates
                total += len(candidates)
        a = {(r['sequence_id'], r['id']): r for r in data[split][('A', 250)]}
        b = {(r['sequence_id'], r['id']): r for r in data[split][('B', 250)]}
        equal(set(a), set(b), 'Temporal A250/B250 coverage')
        for key in a:
            equal(a[key]['image_sha256'], b[key]['image_sha256'], 'Temporal A250/B250 image parity')
            for metric in ALL_METRICS:
                equal(a[key].get(metric), b[key].get(metric), f'Temporal A250/B250 metric {metric}')
        parity_count += len(a)
    equal(total, 11844, 'Temporal full candidate count')
    equal(live_count + reused_count, total, 'Temporal complete live/reused accounting')
    selection = read(ROOT / 'audit/temporal_selection.json')
    equal(selection['status'], 'locked', 'Temporal validation lock')
    equal(selection['grid'], GRID, 'Temporal selection grid')
    equal(selection['summary_code_sha256'], sha(ROOT / 'code/summarize_temporal.py'), 'Temporal selection code')
    for protocol in ('A', 'B'):
        curve = {tau: macro([r for r in data['val'][(protocol, tau)] if r['frame_index'] >= 4], ALL_METRICS) for tau in GRID}
        best = min(GRID, key=lambda tau: (curve[tau]['lpips'], tau))
        equal(selection['tau_by_protocol'][protocol], best, f'Independent temporal val choice {protocol}')
        for tau in GRID:
            for metric in ALL_METRICS:
                close(selection['validation'][protocol][str(tau)][metric], curve[tau][metric], 'Temporal validation curve')
    report = ROOT / 'reports/temporal'
    summary, complete = read(report / 'summary.json'), read(report / 'complete.json')
    equal(summary['selection'], selection, 'Temporal report selection')
    equal(summary['all_candidates_complete'], True, 'Temporal report complete')
    equal(summary['B_frame_oracle_reported'], False, 'No invalid B frame oracle')
    equal(complete['status'], 'complete', 'Temporal completion')
    equal(complete['code_sha256'], sha(ROOT / 'code/summarize_temporal.py'), 'Temporal summary code')
    equal(complete['summary_sha256'], sha(report / 'summary.json'), 'Temporal report checksum')
    equal(complete['frame_records'], total, 'Temporal report coverage')
    rows_csv(report / 'per_image.csv', total)
    required_files(report, ['curves.csv', 'test_strategies.csv', 'test_strategies_per_scene.csv', 'A250_B250_parity.json',
                            'temporal_tau_curves.pdf', '时序实验报告.md'])
    visual = read(report / 'rollouts_B/provenance.json')
    test_sequences = sequences['splits']['test']
    expected_clips = {scene: min((s for s in test_sequences if s['scene'] == scene),
                                key=lambda s: (s['camera'] != 'CAM_FRONT', s['camera'], s['timestamp_us'][0], s['sequence_id']))
                      for scene in {s['scene'] for s in test_sequences}}
    equal(len(visual['sequences']), len(expected_clips), 'Temporal rollout visual scene coverage')
    for item in visual['sequences']:
        expected = expected_clips[item['scene']]
        equal(item['sequence_id'], expected['sequence_id'], 'Temporal GIF fixed clip choice')
        equal(item['frames'], len(expected['frames']), 'Temporal GIF declared length')
        equal(item['timestamps_us'], expected['timestamp_us'], 'Temporal GIF timestamps')
        required_files(Path(item['gif']).parent, [Path(item['gif']).name])
    STATE['sequences'] = sequences
    return {'rows': total, 'A250_B250_exact_image_and_metric_pairs': parity_count,
            'non_reused_rows_bound_to_live_sigma_and_DiT_time': live_count,
            'reused_rows_verified_by_source_and_history': reused_count,
            'live_producing_runs': len(live_runs), 'completed_live_runs': len(live_runs & STATE['runtime']['finished']),
            'interrupted_producing_runs': sorted(live_runs - STATE['runtime']['finished']),
            'interrupted_producer_evidence': interrupted_producer_evidence(live_runs),
            'runtime_coverage': [{'split': key[0], 'protocol': key[1], 'evidence': key[2], 'rows': count}
                                 for key, count in sorted(runtime_coverage.items())],
            'engineering_hook_scope': 'Only formal complete sequences are audited; historical engineering outputs have no retroactive hook requirement.',
            'full_history_references_per_candidate': {s: sum(len(x['frames']) - 4 for x in sequences['splits'][s]) for s in COUNTS},
            'independent_validation_choices': selection['tau_by_protocol'], 'validator': 'Independent stdlib identity/history/completion/parity validation'}


def audit_controlled():
    # Worker helpers perform only stdlib metadata/hash checks; aggregation below is independent.
    import controlled as worker
    manifest, plan = worker.load_manifest()
    equal(len(manifest), 56, 'Controlled fixed cohort')
    equal(Counter(r['split'] for r in manifest), Counter(val=32, test=24), 'Controlled split coverage')
    equal(len({r['sample_data_token'] for r in manifest}), 56, 'Controlled unique physical views')
    tables, source_hashes = {}, {}
    for split in COUNTS:
        samples = [r for r in manifest if r['split'] == split]
        tables[split] = {version: {tau: {} for tau in GRID} for version in worker.VERSIONS}
        sources = []
        for record in samples:
            worker.verify_sources(record, STATE['manifests'][split])
            for version in (record, record['primary']):
                for role in ('input', 'target', 'gt', 'mask'):
                    equal(sha(version['paths'][role]), version['files'][role]['sha256'], 'Controlled source bytes')
            for tau in GRID:
                nominal, _ = worker.verify_nominal(record, tau)
                low, image = worker.verify_controlled(record, tau)
                equal(read(worker.output_dir(split, tau) / f'rows/{record["id"]}.json'), low, 'Controlled row read identity')
                equal((low['stage_id'], low['render_version'], low['edited']), ('step5000', 'step5000/replay_v1', False), 'Controlled stage metadata')
                png(image, low['image_sha256'])
                tables[split]['production'][tau][record['id']] = nominal
                tables[split]['step5000'][tau][record['id']] = low
                sources.append({'id': record['id'], 'tau': tau, 'nominal_row': digest(nominal), 'step5000_row': digest(low)})
        for tau in GRID:
            directory = worker.output_dir(split, tau)
            expected = {r['id'] for r in samples}
            equal({p.stem for p in (directory / 'rows').glob('*.json')}, expected, 'Controlled exact row coverage')
            equal({p.stem for p in (directory / 'images').glob('*.png')}, expected, 'Controlled exact image coverage')
            equal(read(directory / 'identity.json'), worker.controlled_identity(split, tau), 'Controlled directory identity')
        base = ROOT / 'runs/controlled/step5000' / split
        complete_files = sorted(base.glob('complete_*_8.json'))
        equal(len(complete_files), 8, 'Controlled completed shard count')
        covered = []
        for path in complete_files:
            complete = read(path)
            equal(complete['status'], 'complete', 'Controlled shard status')
            equal((complete['frames'], complete['tau_count']), (len(complete['ids']), 7), 'Controlled shard counts')
            equal(complete['identity'], {str(t): digest(worker.controlled_identity(split, t)) for t in GRID}, 'Controlled shard identities')
            covered.extend(complete['ids'])
        equal(Counter(covered), Counter(r['id'] for r in samples), 'Controlled shard ID partition')
        reused = []
        reuse_files = sorted(base.glob('nominal_reuse_*_8.json'))
        equal(len(reuse_files), 8, 'Controlled nominal reuse shard count')
        for path in reuse_files:
            for item in read(path):
                nominal = tables[split]['production'][item['tau']][item['id']]
                equal(item['identity_sha256'], nominal['identity_sha256'], 'Nominal reuse record identity')
                equal(item['image_sha256'], nominal['image_sha256'], 'Nominal reuse image identity')
                equal(item['image'], str(ROOT / f'runs/single/{split}/tau_{item["tau"]}/images/{item["id"]}.png'), 'Nominal reuse image path')
                reused.append((item['id'], item['tau']))
        equal(Counter(reused), Counter((r['id'], t) for r in samples for t in GRID), 'Nominal reuse exact grid coverage')
        source_hashes[split] = digest(sources)
    selection = read(ROOT / 'audit/controlled_selection.json')
    equal(selection['status'], 'locked', 'Controlled selection locked')
    equal(selection['identity'], worker.selection_provenance(), 'Controlled selection provenance')
    equal(selection['val_source_rows_sha256'], source_hashes['val'], 'Controlled val row lock')
    equal(selection['main_global_tau'], STATE['selection']['global_tau'], 'Controlled main policy unchanged')
    curves = {version: {tau: macro(list(tables['val'][version][tau].values())) for tau in GRID} for version in worker.VERSIONS}
    stagewise = {version: min(GRID, key=lambda tau: (curves[version][tau]['lpips'], tau)) for version in worker.VERSIONS}
    pooled = {tau: statistics.fmean(curves[v][tau]['lpips'] for v in worker.VERSIONS) for tau in GRID}
    equal(selection['tau_by_stage'], stagewise, 'Independent stagewise val selection')
    equal(selection['controlled_global_tau'], min(GRID, key=lambda tau: (pooled[tau], tau)), 'Independent pooled val selection')
    report = ROOT / 'reports/controlled'
    summary, complete = read(report / 'summary.json'), read(report / 'complete.json')
    equal(summary['selection'], selection, 'Controlled report selection')
    for split in COUNTS:
        equal(summary[f'{split}_source_rows_sha256'], source_hashes[split], 'Controlled report source rows')
    equal((summary['val_views'], summary['test_views'], summary['candidate_records']), (32, 24, 784), 'Controlled report count')
    equal(summary['same_exact_training_prefix_verified'], False, 'Controlled causal boundary')
    equal(complete['status'], 'complete', 'Controlled complete')
    equal(complete['code_sha256'], sha(ROOT / 'code/analyze_controlled.py'), 'Controlled report code')
    equal(complete['summary_sha256'], sha(report / 'summary.json'), 'Controlled report hash')
    equal((complete['candidate_records'], complete['actual_low_stage_predictions'], complete['nominal_reused_predictions']),
          (784, 392, 392), 'Controlled inference totals')
    actual = {(r['version'], r['strategy']): r for r in rows_csv(report / 'test_strategies.csv')}
    for version in worker.VERSIONS:
        table = tables['test'][version]
        choices = {'default_250': 250, 'main_global': selection['main_global_tau'], 'controlled_global': selection['controlled_global_tau'],
                   'stagewise': selection['tau_by_stage'][version]}
        for policy in [*choices, 'frame_GT_oracle']:
            chosen = [table[min(GRID, key=lambda t: (table[t][sid]['lpips'], t)) if policy == 'frame_GT_oracle' else choices[policy]][sid]
                      for sid in sorted(table[250])]
            expected = macro(chosen)
            for metric in METRICS:
                close(actual[(version, policy)][metric], expected[metric], f'Controlled test policy {version}/{policy}/{metric}')
    rows_csv(report / 'per_image.csv', 784)
    rows_csv(report / 'paired_preferences.csv', 24)
    rows_csv(report / 'val_paired_preferences.csv', 32)
    rows_csv(report / 'test_strategy_selections.csv', 240)
    required_files(report, ['curves.csv', 'per_scene.csv', 'paired_preferences_per_scene.csv', 'cross_stage_transfer.csv',
                            'matched_tau_curves.pdf', '同内容检查点对照报告.md'])
    return {'matched_views': 56, 'new_predictions': 392, 'reused_primary_predictions': 392, 'row_set_sha256': source_hashes,
            'independent_stagewise_val_tau': stagewise, 'helper_reuse': 'controlled.py source/nominal/low-stage identity and live-condition validators; selection independently recomputed'}


def audit_regions():
    plan = read(ROOT / 'audit/region_diagnostic_plan.json')
    for key, path in {'code_sha256': 'code/region_diagnostics.py', 'mask_audit_sha256': 'audit/review_masks.json',
                      'core_sha256': 'code/core.py', 'protocol_sha256': 'audit/protocol.json', 'test_manifest_sha256': 'audit/test.jsonl'}.items():
        equal(plan[key], sha(ROOT / path), f'Region identity {key}')
    equal(plan['grid'], GRID, 'Region tau grid')
    masks = read(ROOT / 'audit/review_masks.json')
    mask_files = set()
    for split, records in masks['splits'].items():
        equal(set(records), set(STATE['manifests'][split]), 'Audited mask ID coverage')
        for record in records.values():
            sources = [record['visible_pair_mask']]
            sources.extend(value for group in record['groups'] for value in group['masks'].values())
            for source_record in sources:
                equal(sha(source_record['path']), source_record['sha256'], 'Audited mask current bytes')
                mask_files.add(source_record['path'])
    source = ROOT / 'runs/region_diagnostics/rows'
    manifest = STATE['manifests']['test']
    equal({p.stem for p in source.glob('*.json')}, set(manifest), 'Region exact row coverage')
    background, paired, disagreements = 0, 0, 0
    for sid, record in manifest.items():
        row = read(source / f'{sid}.json')
        equal(row['id'], sid, 'Region id')
        equal(row['identity_sha256'], digest(plan), 'Region plan digest')
        equal(row['gt_sha256'], record['files']['gt']['sha256'], 'Region GT')
        equal(row['asset_box'], STATE['tables']['test'][250][sid]['roi'], 'Region fixed asset bbox')
        equal([r['tau'] for r in row['candidates']], GRID, 'Region exact candidate grid')
        for item in row['candidates']:
            tau = item['tau']
            equal(item['id'], sid, 'Region candidate id')
            equal(item['image_sha256'], STATE['tables']['test'][tau][sid]['image_sha256'], 'Region source image')
            equal(item['source_row_sha256'], sha(ROOT / f'runs/single/test/tau_{tau}/rows/{sid}.json'), 'Region source row')
            for region, box in [('asset', row['asset_box']), ('background', row['background_box'])]:
                for metric in METRICS:
                    value = item[region + '_' + metric]
                    require(value is None if box is None else isinstance(value, (int, float)) and math.isfinite(value), 'Region metric support')
        if row['background_box'] is not None:
            x0, y0, x1, y1 = row['background_box']
            require(x1-x0 == 256 and y1-y0 == 192 and 0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 576, 'Region background tile bounds')
            background += 1
        if row['asset_box'] is not None and row['background_box'] is not None:
            paired += 1
            a = min(row['candidates'], key=lambda r: (r['asset_lpips'], r['tau']))['tau']
            b = min(row['candidates'], key=lambda r: (r['background_lpips'], r['tau']))['tau']
            disagreements += a != b
    report = ROOT / 'reports/regions'
    summary = read(report / 'summary.json')
    equal(summary['plan'], plan, 'Region report plan')
    equal((summary['total_frames'], summary['background_covered'], summary['paired_frames']), (1635, background, paired), 'Region report support')
    close(summary['disagreement_fraction'], disagreements / paired if paired else None, 'Region winner disagreement')
    equal(summary['no_extra_diffusion'], True, 'Region inference claim')
    rows_csv(report / 'per_region_candidates.csv', 11445)
    rows_csv(report / 'paired_region_preferences.csv', 1635)
    rows_csv(report / 'per_scene_preferences.csv', 4)
    required_files(report, ['区域诊断.md'])
    required_files(report / 'visuals', ['selection.json'])
    for panel in read(report / 'visuals/selection.json'):
        require(panel['id'] in manifest, 'Region visual source ID')
        required_files(report / 'visuals', [panel['file']])
    return {'frames': 1635, 'candidates': 11445, 'background_covered': background, 'paired_regions': paired,
            'current_mask_files_hashed': len(mask_files),
            'mask_geometry_limit': 'Hashes, plan, source lineage, bbox support and metric availability checked; numerical region metrics and mask morphology not recomputed.'}


def audit_extended_and_flow():
    plan = read(ROOT / 'audit/extended_analysis_plan.json')
    equal(plan['cluster_mapping_sha256'], sha(ROOT / plan['cluster_mapping_file']), 'Extended frozen cluster map')
    for key, path in [('val_manifest_sha256', 'audit/val.jsonl'), ('test_manifest_sha256', 'audit/test.jsonl'), ('protocol_sha256', 'audit/protocol.json')]:
        equal(plan[key], sha(ROOT / path), f'Extended plan {key}')
    blocks = read(ROOT / plan['cluster_mapping_file'])
    for split, manifest in STATE['manifests'].items():
        equal(set(blocks['assignments'][split]), set(manifest), f'Cluster complete IDs {split}')
    report = ROOT / 'reports/extended'
    summary = read(report / 'summary.json')
    for key, value in [('frames', 1635), ('scenes', 4), ('test_rows_sha256', STATE['row_hashes']['test']),
                        ('selection_sha256', sha(ROOT / 'audit/selection.json')), ('plan_sha256', sha(ROOT / 'audit/extended_analysis_plan.json')),
                        ('script_sha256', sha(ROOT / 'code/extended_analysis.py')), ('plan', plan)]:
        equal(summary[key], value, f'Extended summary {key}')
    equal(summary['scene_bootstrap']['replicates'], 256, 'Whole scene bootstrap count')
    equal(summary['conditional_clip_bootstrap']['status'], 'insufficient_within_scene_blocks', 'Conditional CI limitations')
    equal(summary['conditional_clip_bootstrap']['replicates'], 5000, 'Conditional resample audit count')
    for interval in summary['conditional_clip_bootstrap']['intervals'].values():
        equal((interval['lower_95'], interval['upper_95'], interval['status']),
              (None, None, 'insufficient_within_scene_blocks'), 'Conditional unsupported bounds suppressed')
    test, selection = STATE['tables']['test'], STATE['selection']
    groups = ('low_input_lpips', 'middle_input_lpips', 'high_input_lpips')
    selected = {key: [] for key in ('default_250', 'global_fixed', 'gt_group_fixed', 'frame_oracle')}
    for sid, row in test[250].items():
        group = groups[sum(row['input_lpips'] > cut for cut in selection['gt_quality_diagnostic']['cuts'])]
        choices = {'default_250': 250, 'global_fixed': selection['global_tau'],
                   'gt_group_fixed': selection['gt_quality_diagnostic']['tau_by_group'][group],
                   'frame_oracle': min(GRID, key=lambda tau: (test[tau][sid]['lpips'], tau))}
        for policy, tau in choices.items():
            selected[policy].append(test[tau][sid])
    def derived(scores):
        output = {name + '_lpips': value for name, value in scores.items()}
        for name, before, after in [('global_gain_vs_default', 'default_250', 'global_fixed'),
                                    ('group_gain_vs_global', 'global_fixed', 'gt_group_fixed'),
                                    ('oracle_gain_vs_global', 'global_fixed', 'frame_oracle'),
                                    ('oracle_gain_vs_group', 'gt_group_fixed', 'frame_oracle')]:
            output[name] = scores[before] - scores[after]
            output[name + '_percent'] = output[name] / scores[before] * 100 if scores[before] else None
        denominator = output['oracle_gain_vs_global']
        output['r_group'] = output['group_gain_vs_global'] / denominator if denominator > plan['near_zero_absolute_lpips'] else None
        return output
    point = derived({policy: macro(rows)['lpips'] for policy, rows in selected.items()})
    for key, value in point.items():
        close(summary['point_estimates'][key], value, f'Independent extended point {key}')
    scenes = sorted({r['scene'] for r in test[250].values()})
    scores_by_scene = {scene: {policy: statistics.fmean(r['lpips'] for r in rows if r['scene'] == scene)
                              for policy, rows in selected.items()} for scene in scenes}
    resamples = [derived({policy: statistics.fmean(scores_by_scene[scene][policy] for scene in sample) for policy in selected})
                 for sample in itertools.product(scenes, repeat=len(scenes))]
    for key, value in point.items():
        interval = summary['scene_bootstrap']['intervals'][key]
        values = [r[key] for r in resamples]
        numbers = sorted(v for v in values if v is not None)
        expected = []
        for fraction in (.025, .975):
            if value is None or len(numbers) != len(values):
                expected.append(None)
            else:
                position = (len(numbers) - 1) * fraction
                lo, hi = math.floor(position), math.ceil(position)
                expected.append(numbers[lo] + (numbers[hi] - numbers[lo]) * (position - lo))
        close(interval['lower_95'], expected[0], f'Independent scene bootstrap lower {key}')
        close(interval['upper_95'], expected[1], f'Independent scene bootstrap upper {key}')
    rows_csv(report / 'per_frame.csv', 1635)
    rows_csv(report / 'per_scene.csv', 4)
    rows_csv(report / 'scene_bootstrap_replicates.csv', 256)
    rows_csv(report / 'conditional_clip_replicates.csv', 5000)
    required_files(report, ['补充分析.md', 'spearman_by_stratum.csv', 'edit_state_scene_equal.csv', 'edit_state_per_scene.csv'])
    required_files(report, ['extended_diagnostics.png', 'extended_diagnostics.pdf', 'within_stratum_correlations.png', 'within_stratum_correlations.pdf'])
    flow = read(ROOT / 'cache/temporal_flow/index.json')
    equal(flow['code_sha256'], sha(ROOT / 'code/temporal_diagnostics.py'), 'Flow implementation identity')
    equal(flow['sequences_sha256'], sha(ROOT / 'audit/sequences.json'), 'Flow sequences identity')
    expected = set()
    for split in COUNTS:
        for seq in STATE['sequences']['splits'][split]:
            for before, after in zip(seq['frames'][:-1], seq['frames'][1:]):
                expected.add((split, before, after))
    actual = set()
    for pair in flow['pairs']:
        identity = pair['identity']
        split, before, after = identity['split'], identity['previous_id'], identity['current_id']
        actual.add((split, before, after))
        equal(pair['npz_sha256'], sha(pair['npz']), 'Flow cache bytes')
        for prefix, sid in [('previous', before), ('current', after)]:
            equal(identity[prefix + '_gt_sha256'], STATE['manifests'][split][sid]['files']['gt']['sha256'], 'Flow GT identity')
    equal(actual, expected, 'Flow unique pair coverage')
    for split in COUNTS:
        sequences = STATE['sequences']['splits'][split]
        out = ROOT / 'reports/temporal_diagnostics' / split
        complete = read(out / 'complete.json')
        for key, value in [('status', 'complete'), ('split', split), ('diagnostic_only', True), ('used_for_tau_selection', False),
                            ('code_sha256', sha(ROOT / 'code/temporal_diagnostics.py')), ('sequence_sha256', sha(ROOT / 'audit/sequences.json')),
                            ('flow_index_sha256', sha(ROOT / 'cache/temporal_flow/index.json')), ('review_masks_sha256', sha(ROOT / 'audit/review_masks.json')),
                            ('sequence_count', len(sequences)), ('pair_reference_count', sum(len(s['frames']) - 1 for s in sequences))]:
            equal(complete[key], value, f'Temporal diagnostic metadata {split}/{key}')
        rows_csv(out / 'B_per_frame.csv', sum(len(s['frames']) for s in sequences) * 7)
        rows_csv(out / 'warping_per_pair.csv', sum(len(s['frames']) - 1 for s in sequences) * 8 * 3)
        required_files(out, ['B_per_clip.csv', 'frame_index_profiles.csv', 'warping_scene_equal.csv', 'mask_coverage.csv', 'temporal_diagnostics.pdf', '时序诊断说明.md'])
    return {'extended_primary_scene_resamples': 256, 'flow_unique_pairs': len(actual), 'flow_npz_hashes_verified': len(flow['pairs']),
            'limit': 'Report coverage/provenance verified; classical flow and diagnostic metric arithmetic not recomputed.'}


def audit_queue_jobs():
    equal(read(ROOT / 'runs/queue.json')['stage'], 'complete', 'Main queue not complete')
    require(read(ROOT / 'runs/supplements.json')['stage'] in ('complete_pending_final_review', 'complete'), 'Supplement queue not complete')
    jobs = list((ROOT / 'runs/jobs').glob('*.json'))
    require(bool(jobs), 'Missing job inventory')
    complete = 0
    for path in jobs:
        job = read(path)
        equal(job['status'], 'complete', f'Job not complete {path}')
        equal(job['returncode'], 0, f'Job returncode {path}')
        identity = job['identity']
        equal(identity['script_sha256'], sha(ROOT / identity['args'][0]), f'Job script identity {path}')
        equal(identity['core_sha256'], sha(ROOT / 'code/core.py'), 'Job core identity')
        equal(identity['protocol_sha256'], sha(ROOT / 'audit/protocol.json'), 'Job protocol identity')
        complete += 1
    prefill = read(ROOT / 'audit/prefill_scheduling_audit.json')
    equal(prefill['status'], 'passed', 'Controlled validation prefill scheduling audit')
    equal(prefill['prefill_code_sha256'], sha(ROOT / 'code/prefill_controlled_val.py'), 'Prefill scheduler source')
    equal(prefill['prefill_status_sha256'], sha(prefill['prefill_status_path']), 'Prefill completion marker')
    equal(prefill['prefill']['status'], 'finished', 'Prefill completion')
    equal(prefill['prefill']['queued_shards_remaining'], 0, 'Prefill covered all shards')
    equal(prefill['prefill']['errors'], [], 'Prefill errors')
    equal(prefill['main_queue_at_check']['stage'], 'single_test', 'Prefill finished before temporal stage')
    equal(prefill['main_tail_job_at_check']['status'], 'running', 'Main scan still running after prefill completion')
    equal(prefill['active_controlled_python_processes'], [], 'No prefill process remaining at observation')
    equal(set(prefill['completed_controlled_validation_jobs']), {str(i) for i in range(8)}, 'Prefill validation shard coverage')
    for evidence in prefill['completed_controlled_validation_jobs'].values():
        equal(sha(evidence['path']), evidence['sha256'], 'Prefill completion reused unchanged')
    return {'complete_job_markers': complete,
            'controlled_validation_prefill': {'scheduling_audit_sha256': sha(ROOT / 'audit/prefill_scheduling_audit.json'),
                                              'finished_before_main_test_tail': True, 'main_worker_identity_unchanged': True},
            'process_cleanup': 'Parent separately verifies no active experiment workers; this CPU audit checks completion markers and immutable outputs.'}


def save_result(result):
    path = ROOT / 'audit/final_integrity.json'
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    started = time.monotonic()
    result = {'schema_version': 1, 'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'validator_sha256': sha(__file__), 'checks': {}, 'errors': [],
              'scope': 'Frozen files, full candidate coverage, row/PNG identity, runtime hooks, independent validation selection and main test policy arithmetic; not fresh model inference.'}
    # Fail early when unfinished, so a premature invocation never reads held-out scores.
    stages = [('queue_completion', audit_queue_jobs), ('protocol_and_sources', audit_protocol_sources),
              ('main_rows', audit_main_rows), ('main_runtime_hooks', audit_runtime), ('main_selection_and_reports', audit_main_selection_reports),
              ('temporal', audit_temporal), ('controlled', audit_controlled), ('regions', audit_regions),
              ('extended_and_temporal_diagnostics', audit_extended_and_flow)]
    save_result(result)
    for name, operation in stages:
        print(json.dumps({'audit_stage': name, 'status': 'checking'}), flush=True)
        try:
            details = operation()
            result['checks'][name] = {'status': 'passed', **details}
        except Exception as error:
            result['checks'][name] = {'status': 'failed', 'error': str(error)}
            result['errors'].append({'stage': name, 'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
            # Later stages depend on frozen coverage. Preserve evidence and fail closed.
            break
        save_result(result)
    result['status'] = 'failed' if result['errors'] else 'passed'
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    result['elapsed_seconds'] = time.monotonic() - started
    result['verified_artifacts'] = len(INVENTORY)
    inventory_path = ROOT / 'audit/final_integrity_inventory.jsonl'
    temporary = inventory_path.with_name(f'.{inventory_path.name}.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        for path, metadata in sorted(INVENTORY.items()):
            stream.write(json.dumps({'path': path, **metadata}, sort_keys=True) + '\n')
    temporary.replace(inventory_path)
    result['inventory'] = {'path': str(inventory_path), 'sha256': sha(inventory_path)}
    save_result(result)
    print(json.dumps({'status': result['status'], 'report': str(ROOT / 'audit/final_integrity.json'), 'elapsed_seconds': result['elapsed_seconds']}), flush=True)
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
