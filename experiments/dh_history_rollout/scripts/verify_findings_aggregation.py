#!/usr/bin/env python3
"""Independently reconstruct reported aggregates from committed raw JSONL.

Uses raw per-frame values, never report_metrics or summarize_findings helpers.
No model, inference result, metric definition, or report source is modified.
"""
import argparse
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

METRICS = ['lpips', 'psnr', 'ssim', 'twe_l1', 'residual_change_l1',
           'gt_warp_residual_l1', 'valid_fraction_of_frame', 'lpips_spatial']
MAIN = ['input', 'A0', 'A1', 'A2', 'A3']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def value(data, metric):
    number = data.get(metric)
    if not isinstance(number, (int, float)) or not math.isfinite(number):
        return None
    if not data.get('available', False) and not (
            metric == 'valid_fraction_of_frame' and data.get('region_pixels', 0) > 0):
        return None
    return number

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--findings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.report/'summary.json').read_text())
    assert summary['complete_metric_and_diagnostic_coverage']
    raw = {kind: [] for kind in ['quality', 'temporal']}
    source_checks = []
    for source in summary['source_files']:
        path = Path(source['path'])
        kind = next((kind for kind in raw if kind in path.parts), None)
        if not kind:
            continue
        digest = sha(path)
        assert digest == source['sha256'], path
        raw[kind].extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        source_checks.append({'path': str(path), 'sha256': digest})
    pool = defaultdict(lambda: defaultdict(list))
    for rows in raw.values():
        for row in rows:
            if row['method'] not in MAIN:
                continue
            phases = ['all', row['phase']] + (['history'] if row['phase'] != 'startup' else [])
            for region, data in row['metrics'].items():
                for metric in METRICS:
                    number = value(data, metric)
                    if number is None:
                        continue
                    for phase in phases:
                        pool[(row['research_split'], str(row['reconstruction_step']), row['edit_mode'],
                              row['method'], region, phase, metric)][row['log_token']].append(number)
    absolute = list(csv.DictReader((args.findings/'absolute_log_equal.csv').open()))
    assert len(absolute) == len(pool)
    maximum = 0.0
    for row in absolute:
        key = tuple(row[k] for k in ['split', 'step', 'edit', 'method', 'region', 'phase', 'metric'])
        logs = pool[key]
        expected = mean(mean(numbers) for numbers in logs.values())
        difference = abs(float(row['mean'])-expected)
        maximum = max(maximum, difference)
        assert difference < 1e-12, (key, difference)
        assert int(row['independent_logs']) == len(logs), key
        assert int(row['frames']) == sum(map(len, logs.values())), key
    bykey = defaultdict(dict)
    for row in raw['quality']:
        bykey[(row['sequence_id'], row['reconstruction_step'], row['edit_mode'], row['frame_index'])][row['method']] = row
    pairs = defaultdict(list)
    for methods in bykey.values():
        if 'A3' not in methods:
            continue
        a = methods['A3']
        if a['phase'] == 'startup':
            continue
        for method in ['A0', 'A1', 'A2', 'restart']:
            if method not in methods:
                continue
            b = methods[method]
            if method == 'restart' and b['feedback_count'] <= 0:
                continue
            for region in a['metrics'].keys() & b['metrics'].keys():
                key = (a['research_split'], a['scene'], a['log_token'], str(a['reconstruction_step']),
                       a['edit_mode'], 'A3_minus_'+method, region)
                data = {'phase': a['phase']}
                for metric in ['lpips', 'psnr', 'ssim', 'lpips_spatial']:
                    left, right = value(a['metrics'][region], metric), value(b['metrics'][region], metric)
                    data[metric] = left-right if left is not None and right is not None else None
                pairs[key].append(data)
    paired = list(csv.DictReader((args.findings/'paired_by_scene.csv').open()))
    assert len(paired) == len(pairs)
    for row in paired:
        key = tuple(row[k] for k in ['split', 'scene', 'log', 'step', 'edit', 'comparison', 'region'])
        for metric in ['lpips', 'psnr', 'ssim', 'lpips_spatial']:
            for phase in ['history', 'early', 'middle', 'late']:
                numbers = [p[metric] for p in pairs[key] if p[metric] is not None
                           and (phase == 'history' or p['phase'] == phase)]
                expected = mean(numbers) if numbers else None
                observed = float(row[metric+'_'+phase]) if row[metric+'_'+phase] else None
                assert ((expected is None and observed is None) or
                        (expected is not None and observed is not None and abs(expected-observed) < 1e-12)), (key, metric, phase)
                assert len(numbers) == int(row[metric+'_'+phase+'_frames']), (key, metric, phase)
    result = {'status': 'passed', 'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'audit_script_sha256': sha(Path(__file__)), 'report_summary_sha256': sha(args.report/'summary.json'),
        'absolute_rows_checked': len(absolute), 'paired_scene_rows_checked': len(paired),
        'maximum_absolute_mean_difference': maximum, 'metric_source_files': source_checks,
        'independence_unit': 'acquisition log; valid raw frame values pooled within log, then equal log weights',
        'paired_scope': 'identical physical exposures; exclude A3 startup and restart own four-frame startup',
        'files': {n: sha(args.findings/n) for n in ['absolute_log_equal.csv', 'paired_by_scene.csv', 'perturb_by_scene.csv']}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'absolute_rows_checked', 'paired_scene_rows_checked', 'maximum_absolute_mean_difference']}))

if __name__ == '__main__':
    main()
