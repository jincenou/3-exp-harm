"""Strict paired scene-expert analysis; never manufactures missing model results.

Primary quality aggregation first averages variants of one physical exposure,
then averages exposures within a scene, and finally gives scenes equal weight.
Bootstrap units are acquisition logs. Derived selections do not claim measured
selector latency or a separate model forward.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
METRICS = ('lpips', 'psnr', 'ssim', 'asset_lpips', 'asset_psnr', 'asset_ssim')
# Locked before complete validation analysis. Identical BF16 forwards should
# agree exactly; these absolute tolerances only allow small numeric variation.
# A failure requires investigation, never a result-dependent tolerance change.
LIVE_DERIVED_ATOL = {metric: 1e-4 if metric.endswith('psnr') else 1e-5 for metric in METRICS}
SOURCE_FIELDS = ('scene', 'log', 'camera', 'exposure_key', 'edited', 'source_version', 'condition_label')
RUN_FIELDS = ('manifest_sha256', 'config_sha256', 'checkpoint_sha256', 'bank_sha256',
              'router_sha256', 'assignments_sha256', 'mode', 'expert', 'label', 'split',
              'shards', 'limit', 'evaluator_sha256')


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_hash(identity):
    canonical = {key: value for key, value in identity.items() if key != 'shard'}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def grouped_mean(rows, metric, key):
    grouped = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if finite(value):
            grouped[row[key]].append(value)
    return {name: float(np.mean(values)) for name, values in grouped.items()}


def exposure_rows(rows, metric):
    values = grouped_mean(rows, metric, 'exposure_key')
    metadata = {}
    for row in rows:
        key = row['exposure_key']
        previous = metadata.get(key)
        if previous and (previous['scene'], previous['log']) != (row['scene'], row['log']):
            raise ValueError('A physical exposure spans different scenes or logs')
        metadata[key] = row
    return [dict(metadata[key], **{metric: value}) for key, value in values.items()]


def metric_summary(rows, metric):
    eligible = [r for r in rows if finite(r.get(metric))]
    exposures = exposure_rows(eligible, metric)
    scene_means = grouped_mean(exposures, metric, 'scene')
    log_means = grouped_mean(exposures, metric, 'log')
    return {'pairs': len(eligible), 'exposures': len(exposures), 'scenes': len(scene_means), 'logs': len(log_means),
            'pair_mean': float(np.mean([r[metric] for r in eligible])) if eligible else None,
            'exposure_mean': float(np.mean([r[metric] for r in exposures])) if exposures else None,
            'scene_equal': float(np.mean(list(scene_means.values()))) if scene_means else None,
            'log_equal': float(np.mean(list(log_means.values()))) if log_means else None}


def summarize(rows):
    timing = [r['seconds'] for r in rows if finite(r.get('seconds'))]
    memory = [r['peak_gpu_bytes'] for r in rows if finite(r.get('peak_gpu_bytes'))]
    return {'metrics': {name: metric_summary(rows, name) for name in METRICS},
            'timing': {'measured_pairs': len(timing),
                       'median_seconds': float(np.median(timing)) if timing else None,
                       'p95_seconds': float(np.percentile(timing, 95)) if timing else None,
                       'peak_gpu_bytes': int(max(memory)) if memory else None}}


def load_assignments(path, rows):
    if path is None:
        return {}, None
    assignments = read_rows(path)
    mapping = {r['pair_id']: r for r in assignments}
    if len(mapping) != len(assignments):
        raise ValueError('Duplicate condition assignments')
    expected = {r['pair_id']: r for r in rows}
    if not set(expected).issubset(mapping):
        raise ValueError('Condition assignments do not cover the complete evaluation set')
    for key, row in expected.items():
        group = mapping[key]['group']
        if not isinstance(group, int) or isinstance(group, bool) or group < 0:
            raise ValueError('Invalid group ID')
        for field in ('scene', 'log'):
            if field in mapping[key] and mapping[key][field] != row[field]:
                raise ValueError('Assignment metadata differs from frozen manifest')
    return {key: mapping[key]['group'] for key in expected}, sha(path)


def audit_method(directory, label, split, rows, manifest_sha, assignment_map, assignment_sha,
                 expected_evaluator_sha=None, expected_config_sha=None):
    directory = Path(directory)
    shard_paths = sorted(directory.glob('shard_*'))
    if not shard_paths:
        raise ValueError(f'No evaluation shards for {label}')
    expected = {r['pair_id']: r for r in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate frozen pair IDs')
    records, identities, receipts, source_hashes = {}, [], [], {}
    shard_numbers = set()
    for shard_path in shard_paths:
        identity_path, status_path = shard_path / 'identity.json', shard_path / 'status.json'
        identity = json.loads(identity_path.read_text())
        status = json.loads(status_path.read_text())
        if identity['label'] != label or identity['split'] != split or identity['limit']:
            raise ValueError('Evaluation identity/scope mismatch')
        if identity['manifest_sha256'] != manifest_sha:
            raise ValueError('Evaluated manifest differs from the frozen set')
        if expected_config_sha and identity['config_sha256'] != expected_config_sha:
            raise ValueError('Evaluation configuration differs from the current frozen config')
        if expected_evaluator_sha and identity['evaluator_sha256'] != expected_evaluator_sha:
            raise ValueError('Evaluation implementation differs from the audited evaluator')
        if expected_evaluator_sha:
            expected_implementations = {name: sha(ROOT / 'code' / name) for name in
                ('model.py', 'adapters.py', 'routing.py', 'features.py', 'pix2pix_turbo_harmonizer.py')}
            if identity.get('implementation_sha256') != expected_implementations:
                raise ValueError('Evaluation support implementation differs from its recorded identity')
        if identity['assignments_sha256'] != assignment_sha:
            raise ValueError('Evaluation assignments differ from analysis assignments')
        if status['status'] != 'complete' or status['max_dit_calls'] != 1:
            raise ValueError('Evaluation shard has not successfully completed')
        shard, count = identity['shard'], identity['shards']
        if not isinstance(shard, int) or not isinstance(count, int) or not 0 <= shard < count or shard in shard_numbers:
            raise ValueError('Invalid or duplicate shard number')
        shard_numbers.add(shard)
        if shard_path.name != f'shard_{shard:02d}':
            raise ValueError('Shard directory and identity disagree')
        selected = rows[shard::count]
        selected_ids = {r['pair_id'] for r in selected}
        observed_paths = sorted((shard_path / 'records').glob('*.json'))
        if {p.stem for p in observed_paths} != selected_ids:
            raise ValueError(f'Incomplete or extra ID coverage in {label}/{shard_path.name}')
        if status['done'] != len(selected) or status['total'] != len(selected):
            raise ValueError('Completed shard counts differ from the manifest')
        digest = run_hash(identity)
        for path in observed_paths:
            record = json.loads(path.read_text())
            pair_id = record['pair_id']
            if pair_id != path.stem or pair_id in records or pair_id not in selected_ids:
                raise ValueError('Duplicate or misplaced evaluation record')
            if record['run_identity_sha256'] != digest or record['dit_calls'] != 1:
                raise ValueError('Evaluation record provenance/one-step identity mismatch')
            if identity.get('image_protocol_sha256'):
                if sha(identity['image_protocol_path']) != identity['image_protocol_sha256']:
                    raise ValueError('Exported image protocol changed')
                if set(record.get('images', {})) != {'prediction', 'input', 'gt'}:
                    raise ValueError('Complete-test PNG evidence is missing')
                for kind, item in record['images'].items():
                    variant = label if kind == 'prediction' else kind
                    expected_path = ROOT / 'visuals' / split / variant / (pair_id + '.png')
                    if item['path'] != str(expected_path) or sha(expected_path) != item['sha256']:
                        raise ValueError('Complete-test PNG path/hash differs from its record')
                    source_hashes[str(expected_path)] = item['sha256']
            row = expected[pair_id]
            if any(record.get(key) != row.get(key) for key in SOURCE_FIELDS):
                raise ValueError('Evaluation metadata differs from the data manifest')
            if record['group'] != assignment_map.get(pair_id):
                raise ValueError('Evaluation condition group changed')
            if not all(finite(record.get(key)) for key in ('lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim', 'seconds', 'peak_gpu_bytes')):
                raise ValueError('Missing or nonfinite full-frame metrics or timing')
            if record['seconds'] <= 0 or record['peak_gpu_bytes'] <= 0:
                raise ValueError('Invalid measured time or memory')
            roi = record['roi']
            if record['asset_visible'] != (roi is not None):
                raise ValueError('ROI validity flag disagrees with the crop')
            if roi is None:
                if any(record.get(key) is not None for key in METRICS[3:]):
                    raise ValueError('Empty asset ROI must have unavailable metrics')
            else:
                if len(roi) != 4 or not all(isinstance(x, int) for x in roi):
                    raise ValueError('Invalid asset bounding box')
                if not (0 <= roi[0] < roi[2] <= 1024 and 0 <= roi[1] < roi[3] <= 576):
                    raise ValueError('Asset crop exceeds evaluation image dimensions')
                if not all(finite(record.get(key)) for key in METRICS[3:]):
                    raise ValueError('Valid ROI lacks finite measurements')
            for prefix in ('', 'input_', 'asset_'):
                if record.get(prefix + 'lpips') is not None and record[prefix + 'lpips'] < -1e-6:
                    raise ValueError('Negative LPIPS')
                if record.get(prefix + 'ssim') is not None and not -1.000001 <= record[prefix + 'ssim'] <= 1.000001:
                    raise ValueError('Invalid SSIM range')
            if identity['mode'] in ('routed', 'permuted'):
                if not identity['bank_sha256'] or pair_id not in assignment_map:
                    raise ValueError('Live selection lacks a frozen expert bank or group assignment')
                k = len(identity['bank_sha256'])
                selected_expert = assignment_map[pair_id]
                if identity['mode'] == 'permuted':
                    selected_expert = (selected_expert + 1) % k
                if record['selected_expert'] != selected_expert:
                    raise ValueError('Live expert choice differs from the frozen condition rule')
            source_hashes[str(path)] = sha(path)
            records[pair_id] = record
        for key in ('checkpoint', 'router', 'assignments', 'config', 'manifest', 'freeze'):
            path = identity.get(key + '_path')
            expected_sha = identity.get(key + '_sha256')
            if path and expected_sha and sha(path) != expected_sha:
                raise ValueError(f'Changed evaluation source: {key}')
        if identity.get('bank_paths'):
            if [sha(p) for p in identity['bank_paths']] != identity['bank_sha256']:
                raise ValueError('Changed expert-bank checkpoint')
        source_hashes[str(identity_path)] = sha(identity_path)
        source_hashes[str(status_path)] = sha(status_path)
        identities.append(identity)
        receipts.append(status)
    first = identities[0]
    if shard_numbers != set(range(first['shards'])):
        raise ValueError('Evaluation shard family is incomplete')
    if any(run_hash(identity) != run_hash(first) for identity in identities):
        raise ValueError('Evaluation shard family mixes different methods or provenance')
    if set(records) != set(expected):
        raise ValueError('Full evaluation ID coverage failed')
    return [records[r['pair_id']] for r in rows], {'status': 'passed', 'identity': first,
        'pairs': len(records), 'shards': len(identities), 'source_sha256': source_hashes,
        'timing_notes': sorted({receipt.get('timing', '') for receipt in receipts})}


def paired_rows(method, baseline):
    reference = {r['pair_id']: r for r in baseline}
    if len(reference) != len(baseline) or set(reference) != {r['pair_id'] for r in method}:
        raise ValueError('Paired comparison has incomplete IDs')
    output = []
    for row in method:
        base = reference[row['pair_id']]
        if row['roi'] != base['roi']:
            raise ValueError('Methods measured different asset ROI locations')
        delta = {key: row.get(key) for key in ('pair_id', 'scene', 'log', 'camera', 'exposure_key', 'group', 'edited', 'condition_label', 'asset_visible')}
        for metric in METRICS:
            a, b = row.get(metric), base.get(metric)
            if (a is None) != (b is None):
                raise ValueError('Methods have different valid-metric support')
            delta[metric] = a - b if a is not None else None
        output.append(delta)
    return output


def paired_bootstrap(delta, metric, repeats=5000, seed=42):
    exposures = exposure_rows(delta, metric)
    scenes = grouped_mean(exposures, metric, 'scene')
    scene_to_log = {r['scene']: r['log'] for r in exposures}
    log_to_scenes = defaultdict(list)
    for scene, value in scenes.items():
        log_to_scenes[scene_to_log[scene]].append(value)
    logs = sorted(log_to_scenes)
    if len(logs) < 2:
        return {'logs': len(logs), 'scene_equal_ci95': None, 'log_equal_ci95': None,
                'scope': 'Insufficient independent logs for a resampling interval'}
    sums = np.array([sum(log_to_scenes[log]) for log in logs])
    counts = np.array([len(log_to_scenes[log]) for log in logs])
    log_means = grouped_mean(exposures, metric, 'log')
    values = np.array([log_means[log] for log in logs])
    indices = np.random.default_rng(seed).integers(0, len(logs), size=(repeats, len(logs)))
    scene_samples = sums[indices].sum(1) / counts[indices].sum(1)
    log_samples = values[indices].mean(1)
    return {'logs': len(logs), 'repeats': repeats, 'seed': seed,
            'scene_equal_ci95': np.quantile(scene_samples, [0.025, 0.975]).tolist(),
            'log_equal_ci95': np.quantile(log_samples, [0.025, 0.975]).tolist(),
            'scope': 'Descriptive paired acquisition-log bootstrap; few logs limit population inference'}


def strata_rows(label, rows):
    output = []
    for field in ('scene', 'log', 'group', 'condition_label', 'edited', 'asset_visible'):
        values = sorted({r.get(field) for r in rows}, key=lambda value: str(value))
        for value in values:
            subset = [r for r in rows if r.get(field) == value]
            for metric in METRICS:
                output.append(dict(method=label, stratum=field, value=value, metric=metric,
                                   **metric_summary(subset, metric)))
    return output


def derived_select(experts, groups, kind, index=None):
    names = list(experts)
    by_name = {name: {r['pair_id']: r for r in rows} for name, rows in experts.items()}
    first = experts[names[0]]
    result = []
    for original in first:
        pair_id = original['pair_id']
        chosen = groups[pair_id] if index is None else index
        if kind == 'permuted':
            chosen = (chosen + 1) % len(names)
        if not 0 <= chosen < len(names):
            raise ValueError('Group index exceeds the evaluated bank')
        row = dict(by_name[names[chosen]][pair_id], selected_expert=chosen,
                   seconds=None, peak_gpu_bytes=None, dit_calls=None,
                   provenance=f'Derived {kind} selection from measured full expert matrix; no new inference or selector timing')
        result.append(row)
    return result


def verify_live_selection(methods, audits, output):
    """Hard-check live routing against the independently evaluated expert matrix."""
    maximum, violations = {}, []
    for label, audit in audits.items():
        mode = audit['identity']['mode']
        if mode not in ('routed', 'permuted'):
            continue
        derived = 'derived_centroid' if mode == 'routed' else 'derived_permuted'
        if derived not in methods:
            raise ValueError('Live routing verification requires the full expert matrix')
        delta = paired_rows(methods[label], methods[derived])
        maximum[label] = {metric: max((abs(row[metric]) for row in delta if row[metric] is not None), default=None)
                          for metric in METRICS}
        for row in delta:
            for metric in METRICS:
                value = row[metric]
                if value is not None and abs(value) > LIVE_DERIVED_ATOL[metric]:
                    violations.append(dict(method=label, reference=derived, pair_id=row['pair_id'],
                                           metric=metric, difference=value, atol=LIVE_DERIVED_ATOL[metric]))
    receipt = {'status': 'failed' if violations else 'passed', 'expected_difference': 0,
               'absolute_tolerance': LIVE_DERIVED_ATOL, 'max_metric_difference': maximum,
               'violations': violations,
               'scope': 'Numerical agreement of measured live selection and independently measured experts; not a quality claim'}
    save_json(output / 'live_consistency.json', receipt)
    if violations:
        failure = {'status': 'failed', 'reason': 'Live and derived selection exceed fixed numeric tolerance',
                   'details': 'live_consistency.json', 'analysis_code_sha256': sha(__file__)}
        # Never leave an earlier passed summary visible after a failed rerun.
        for filename in ('summary.json', 'audit.json'):
            path = output / filename
            if path.exists():
                path.replace(output / (filename + '.before_consistency_failure'))
            save_json(path, failure)
        raise ValueError(failure['reason'])
    return maximum


def pairwise_evidence(name, reference, records, reference_records, repeats):
    """Use the same exposure/scene aggregation for direct routing comparisons."""
    delta = paired_rows(records, reference_records)
    reference_by_id = {row['pair_id']: row for row in reference_records}
    subsets = [('all', 'all', delta)]
    for field in ('log', 'group'):
        for value in sorted({row[field] for row in delta}, key=str):
            subsets.append((field, value, [row for row in delta if row[field] == value]))
    evidence = []
    for field, value, subset in subsets:
        reference_subset = [reference_by_id[row['pair_id']] for row in subset]
        for metric in METRICS:
            summary = metric_summary(subset, metric)
            intervals = paired_bootstrap(subset, metric, repeats=repeats)
            base = metric_summary(reference_subset, metric)['scene_equal']
            relative = -100 * summary['scene_equal'] / base if metric.endswith('lpips') and base and summary['scene_equal'] is not None else None
            evidence.append(dict(method=name, reference=reference, stratum=field, value=value,
                metric=metric, relative_lpips_gain_percent=relative, **summary,
                scene_equal_ci95=json.dumps(intervals['scene_equal_ci95']),
                log_equal_ci95=json.dumps(intervals['log_equal_ci95']), bootstrap_logs=intervals['logs']))
    return delta, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/base.json')
    parser.add_argument('--evaluator', type=Path, default=ROOT / 'code/evaluate.py',
                        help='Exact evaluated implementation; old validation remains the default')
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--baseline', default='G_continue')
    parser.add_argument('--expert-labels', nargs='*', default=[])
    parser.add_argument('--assignments', type=Path)
    parser.add_argument('--val-selection', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--bootstrap', type=int, default=5000)
    args = parser.parse_args()
    if len(set(args.labels)) != len(args.labels) or args.baseline not in args.labels:
        raise ValueError('Unique labels including the common baseline are required')
    if not set(args.expert_labels).issubset(args.labels) or len(set(args.expert_labels)) != len(args.expert_labels):
        raise ValueError('Expert labels must be unique and fully evaluated')
    if args.baseline in args.expert_labels:
        raise ValueError('The unified reference cannot also be a specialist')
    if set(args.labels).intersection({'input', 'derived_centroid', 'derived_permuted', 'derived_fixed_best'}):
        raise ValueError('Measured labels cannot use reserved derived-result names')
    if args.expert_labels and (not args.assignments or len(args.expert_labels) < 2):
        raise ValueError('Expert analysis needs all group assignments and at least two specialists')
    if not 100 <= args.bootstrap <= 100000:
        raise ValueError('Bootstrap count outside the declared analysis range')
    rows = read_rows(args.manifest)
    receipt_path = ROOT / 'audit/data_receipt.json'
    data_receipt = json.loads(receipt_path.read_text())
    manifest_sha = sha(args.manifest)
    if data_receipt['status'] != 'passed' or data_receipt['manifests'][args.split]['sha256'] != manifest_sha:
        raise ValueError('Analysis requires the complete frozen data manifest')
    groups, assignment_sha = load_assignments(args.assignments, rows)
    if args.expert_labels and any(group >= len(args.expert_labels) for group in groups.values()):
        raise ValueError('Assignment groups exceed expert count')
    output = args.out or ROOT / 'reports/analysis' / args.split / 'final'
    methods, audits = {}, {}
    for label in args.labels:
        methods[label], audits[label] = audit_method(ROOT / 'runs/evaluation' / args.split / label,
            label, args.split, rows, manifest_sha, groups, assignment_sha,
            expected_evaluator_sha=sha(args.evaluator), expected_config_sha=sha(args.config))
    reference_input = {r['pair_id']: r for r in methods[args.labels[0]]}
    for label, records in methods.items():
        for row in records:
            base = reference_input[row['pair_id']]
            if row['roi'] != base['roi']:
                raise ValueError('Different crop support across methods')
            if any(abs(row['input_' + metric] - base['input_' + metric]) > 1e-5 for metric in METRICS[:3]):
                raise ValueError('Input metrics differ across methods beyond numeric tolerance')
    selection = None
    if args.expert_labels:
        experts = {name: methods[name] for name in args.expert_labels}
        if args.split == 'val':
            scores = {name: metric_summary(records, 'lpips')['scene_equal'] for name, records in experts.items()}
            best = min(scores, key=lambda name: (scores[name], name))
            selection = {'scope': 'Validation-only best fixed expert, scene-equal exposure-averaged LPIPS',
                'best_expert': best, 'expert_order': args.expert_labels,
                'validation_manifest_sha256': manifest_sha, 'assignments_sha256': assignment_sha,
                'scores': scores,
                'checkpoint_sha256': {name: audits[name]['identity']['checkpoint_sha256'] for name in experts}}
            save_json(output / 'best_expert.json', selection)
        else:
            if args.val_selection is None:
                raise ValueError('Test cannot select the best expert; provide frozen validation selection')
            selection = json.loads(args.val_selection.read_text())
            if selection['expert_order'] != args.expert_labels:
                raise ValueError('Expert order differs from validation selection')
            if selection['validation_manifest_sha256'] != data_receipt['manifests']['val']['sha256']:
                raise ValueError('Fixed expert was selected on a different validation set')
            if any(selection['checkpoint_sha256'][name] != audits[name]['identity']['checkpoint_sha256'] for name in experts):
                raise ValueError('Test experts differ from the validation-selected weights')
        methods['derived_centroid'] = derived_select(experts, groups, 'centroid')
        methods['derived_permuted'] = derived_select(experts, groups, 'permuted')
        methods['derived_fixed_best'] = derived_select(experts, groups, 'fixed_best', args.expert_labels.index(selection['best_expert']))
    consistency = verify_live_selection(methods, audits, output)
    # Input quality is supported directly by measurements in every actual run.
    inputs = []
    for row in methods[args.labels[0]]:
        item = dict(row, seconds=None, peak_gpu_bytes=None, dit_calls=None,
                    provenance='Unrepaired input metrics, cross-checked across all measured methods')
        item.update({metric: row['input_' + metric] for metric in METRICS[:3]})
        item.update({metric: None for metric in METRICS[3:]})
        inputs.append(item)
    summaries = {name: summarize(records) for name, records in methods.items()}
    summaries['input'] = summarize(inputs)
    aggregate_rows, stratum_rows = [], []
    for name, records in methods.items():
        for metric, values in summaries[name]['metrics'].items():
            aggregate_rows.append(dict(method=name, metric=metric, **values))
        stratum_rows.extend(strata_rows(name, records))
        save_csv(output / 'per_image' / (name + '.csv'), records)
    for metric, values in summaries['input']['metrics'].items():
        aggregate_rows.append(dict(method='input', metric=metric, **values))
    stratum_rows.extend(strata_rows('input', inputs))
    save_csv(output / 'per_image/input.csv', inputs)
    save_csv(output / 'aggregate.csv', aggregate_rows)
    save_csv(output / 'strata.csv', stratum_rows)
    differences, paired_summary, paired_strata = {}, [], []
    baseline = methods[args.baseline]
    for name, records in methods.items():
        if name == args.baseline:
            continue
        delta = paired_rows(records, baseline)
        differences[name] = delta
        save_csv(output / 'paired' / (name + '.csv'), delta)
        paired_strata.extend(strata_rows(name + '-minus-' + args.baseline, delta))
        for metric in METRICS:
            values = metric_summary(delta, metric)
            intervals = paired_bootstrap(delta, metric, repeats=args.bootstrap)
            base_value = summaries[args.baseline]['metrics'][metric]['scene_equal']
            relative = -100 * values['scene_equal'] / base_value if metric.endswith('lpips') and base_value and values['scene_equal'] is not None else None
            paired_summary.append(dict(method=name, reference=args.baseline, metric=metric,
                relative_lpips_gain_percent=relative, **values,
                scene_equal_ci95=json.dumps(intervals['scene_equal_ci95']),
                log_equal_ci95=json.dumps(intervals['log_equal_ci95']), bootstrap_logs=intervals['logs']))
    save_csv(output / 'paired_summary.csv', paired_summary)
    save_csv(output / 'paired_strata.csv', paired_strata)
    matrix = []
    if args.expert_labels:
        for name in args.expert_labels:
            for group in sorted(set(groups.values())):
                subset = [r for r in methods[name] if r['group'] == group]
                deltas = [r for r in differences[name] if r['group'] == group]
                for metric in METRICS:
                    matrix.append(dict(expert=name, group=group, metric=metric,
                        **metric_summary(subset, metric),
                        delta_to_uniform=metric_summary(deltas, metric)['scene_equal']))
        save_csv(output / 'expert_group_matrix.csv', matrix)
    routing_evidence = []
    for label in args.labels:
        if audits[label]['identity']['mode'] != 'routed':
            continue
        references = ['derived_fixed_best']
        references += [name for name in args.labels if audits[name]['identity']['mode'] == 'mean']
        permuted = [name for name in args.labels if audits[name]['identity']['mode'] == 'permuted']
        references += permuted or ['derived_permuted']
        for reference in references:
            delta, evidence = pairwise_evidence(label, reference, methods[label], methods[reference], args.bootstrap)
            routing_evidence.extend(evidence)
            save_csv(output / 'routing_paired' / (label + '-minus-' + reference + '.csv'), delta)
    routing_summary = [row for row in routing_evidence if row['stratum'] == 'all']
    save_csv(output / 'routing_pairwise_summary.csv', routing_summary)
    save_csv(output / 'routing_pairwise_strata.csv', [row for row in routing_evidence if row['stratum'] != 'all'])
    result = {'status': 'passed', 'split': args.split, 'baseline': args.baseline,
              'measured_methods': args.labels, 'derived_methods': [name for name in methods if name not in args.labels],
              'aggregation': 'Average retained variants within physical exposure, then equal scenes; pair, exposure and log means also reported.',
              'roi': 'Visible-asset union bounding-box crop with padding, not a pure asset mask or background semantic region.',
              'difference_sign': 'method-reference: negative LPIPS is better; positive PSNR/SSIM is better.',
              'bootstrap': {'unit': 'capture log', 'repeats': args.bootstrap, 'seed': 42, 'scope': 'Descriptive for the observed logs, not a large-population guarantee'},
              'timing': 'Only actual evaluations have measured latency; derived choices do not include a live selector and have no timing result.',
              'summary': summaries, 'fixed_best_expert': selection, 'live_vs_derived_max_metric_difference': consistency,
              'live_derived_absolute_tolerance': LIVE_DERIVED_ATOL,
              'routing_pairwise_comparisons': routing_summary,
              'input_asset_metrics': 'Not measured by this evaluator; unavailable rather than borrowed from repaired output.',
              'data_receipt_sha256': sha(receipt_path), 'manifest_sha256': manifest_sha,
              'assignments_sha256': assignment_sha, 'analysis_code_sha256': sha(__file__),
              'evaluator_path': str(args.evaluator.resolve()), 'evaluator_sha256': sha(args.evaluator)}
    save_json(output / 'summary.json', result)
    save_json(output / 'audit.json', {'status': 'passed', 'methods': audits,
                                    'analysis_sha256': sha(__file__), 'manifest_sha256': manifest_sha,
                                    'source_data_receipt_sha256': sha(receipt_path),
                                    'evaluator_path': str(args.evaluator.resolve()), 'evaluator_sha256': sha(args.evaluator)})
    lines = [f'**{args.split} 场景专家实测结果**', '',
             f'完整覆盖{len(rows):,}对；主指标先平均同曝光变体，再对场景等权。参照为{args.baseline}。', '',
             '|方法|整图LPIPS↓|PSNR↑|SSIM↑|资产框LPIPS↓|中位耗时/s|', '|---|---:|---:|---:|---:|---:|']
    def format_value(value):
        return 'N/A' if value is None else f'{value:.6f}'
    for name, values in summaries.items():
        metrics = values['metrics']
        cells = [format_value(metrics[m]['scene_equal']) for m in ('lpips', 'psnr', 'ssim', 'asset_lpips')]
        lines.append('|' + '|'.join([name] + cells + [format_value(values['timing']['median_seconds'])]) + '|')
    lines.extend(['', 'derived_开头的结果由各专家的实际输出指标按固定规则选取，不是新的模型推理，不能用于声称路由耗时。正式输入选择效果应读取实际routed分支。', '',
        '资产指标测量可见资产并集的带边距矩形裁剪，包含框内其他像素；空框记N/A。逐场景、采集log、条件组及编辑状态见strata.csv，专家交叉表现见expert_group_matrix.csv。', '',
        '配对差值见paired_summary.csv和paired_strata.csv。路由对固定最佳、固定平均和置换选择的直接配对比较见routing_pairwise_summary.csv；逐log/条件组证据见routing_pairwise_strata.csv。误差区间按采集log重采样，单个log不虚构区间，少量log只支持描述性解释。没有使用测试结果选择固定最佳专家。', '',
        '实跑路由与独立专家结果的数值一致性由live_consistency.json硬验收；超过预先锁定的容忍即分析失败，不据结果放宽阈值。'])
    (output / '结果.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'status': 'passed', 'split': args.split, 'pairs': len(rows),
                      'measured_methods': args.labels, 'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
