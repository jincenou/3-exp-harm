#!/usr/bin/env python3
"""Export only complete, authoritative FID reports into the independent v2 page."""
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPORT = ROOT / 'reports/fid'
AUDIT = ROOT / 'audit/fid'
GRID = [50, 100, 175, 250, 350, 500, 750]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def number(value, optional=False):
    if value is None or value == '':
        if optional:
            return None
        raise ValueError('Missing required numeric field')
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f'Nonfinite value: {value}')
    return out


def main():
    files = [REPORT/'curves.csv', REPORT/'test_policies.csv', REPORT/'summary.json',
             REPORT/'paired_quality_tradeoffs.csv', AUDIT/'selection.json', AUDIT/'protocol.json']
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'Complete source result required: {path}')
    protocol = json.loads((AUDIT/'protocol.json').read_text())
    selection = json.loads((AUDIT/'selection.json').read_text())
    summary = json.loads((REPORT/'summary.json').read_text())
    assert summary['status'] == 'complete' and selection['status'] == 'locked'
    assert selection['fid_protocol_sha256'] == sha(AUDIT/'protocol.json')
    assert protocol['grid'] == GRID and protocol['feature_dim'] == 2048
    assert protocol['sample_counts'] == {'val': 1705, 'test': 1635}
    assert selection['selection_metric'] == 'val_pooled_fid'
    selected = int(selection['selected_tau'])
    assert selected in GRID
    if 'candidate_grid' in selection:
        assert selection['candidate_grid'] == GRID
    curves = []
    for row in read_csv(REPORT/'curves.csv'):
        if row.get('tau', '') == '':
            continue
        split, tau = row['split'], int(row['tau'])
        assert split in {'val', 'test'} and tau in GRID
        assert row['aggregation'] == 'pooled'
        assert int(row['n']) == protocol['sample_counts'][split]
        assert int(row['dimensions']) == 2048
        curves.append({'split': split, 'tau': tau, 'fid': number(row['fid'])})
    assert len(curves) == 14 and len({(r['split'], r['tau']) for r in curves}) == 14
    assert {(r['split'], r['tau']) for r in curves} == {(s, t) for s in ('val', 'test') for t in GRID}
    curves.sort(key=lambda r: (('val', 'test').index(r['split']), r['tau']))
    expected = min((r for r in curves if r['split'] == 'val'), key=lambda r: (r['fid'], r['tau']))['tau']
    assert selected == expected, 'FID selection differs from authoritative complete validation curve'
    policies = []
    for row in read_csv(REPORT/'test_policies.csv'):
        assert row['aggregation'] == 'pooled' and int(row['n']) == 1635
        tau = None if row.get('tau') in (None, '', 'per_frame', 'per-frame') else int(row['tau'])
        policies.append({'key': row['policy'], 'label': row['label'], 'tau': tau,
                         'fid': number(row['fid']), **{k: number(row[k], optional=True) for k in ('lpips', 'psnr', 'ssim')}})
    assert {r['key'] for r in policies} == {'input', 'default_250', 'lpips_global', 'lpips_group', 'lpips_frame_oracle', 'fid_val_fixed'}
    assert len(policies) == 6
    indexed = {r['key']: r for r in policies}
    assert indexed['fid_val_fixed']['tau'] == selected
    assert abs(indexed['default_250']['fid'] - next(r['fid'] for r in curves if r['split'] == 'test' and r['tau'] == 250)) < 1e-8
    assert abs(indexed['fid_val_fixed']['fid'] - next(r['fid'] for r in curves if r['split'] == 'test' and r['tau'] == selected)) < 1e-8
    base_js = (HERE/'page/data_index.js').read_text()
    match = re.fullmatch(r'\s*window\.__VIZ_DATA__\s*=\s*(\{.*\})\s*;?\s*', base_js, re.S)
    assert match, 'Unexpected original data_index format'
    base = json.loads(match.group(1))
    aliases = {'input': 'input', 'default_250': 'default_250', 'lpips_global': 'global_fixed',
               'lpips_group': 'gt_group_fixed', 'lpips_frame_oracle': 'frame_oracle'}
    originals = {r['key']: r for r in base['summary']['policies']}
    for new, old in aliases.items():
        for metric in ('lpips','psnr','ssim'):
            assert abs(indexed[new][metric] - originals[old][metric]) < 1e-8, f'Original metric changed: {new}/{metric}'
            indexed[new][metric] = originals[old][metric]
    selected_row = next(r for r in base['summary']['curves'] if r['split'] == 'test' and int(r['tau']) == selected)
    for metric in ('lpips','psnr','ssim'):
        assert abs(indexed['fid_val_fixed'][metric] - selected_row[metric]) < 1e-8
        indexed['fid_val_fixed'][metric] = selected_row[metric]
    tradeoffs = []
    for row in read_csv(REPORT/'paired_quality_tradeoffs.csv'):
        tradeoffs.append({k: v if k == 'group' else int(v) if k in ('frames','scenes') else number(v) for k,v in row.items()})
    assert {r['group'] for r in tradeoffs} == {'all','False','True'}
    assert next(r for r in tradeoffs if r['group'] == 'all')['frames'] == 1635
    payload = {'status': 'complete', 'generatedAt': datetime.now(timezone.utc).isoformat(),
               'protocolLabel': f"{protocol['feature_library']} {protocol['feature_library_version']} · Inception {protocol['feature_dim']}D",
               'featureDims': protocol['feature_dim'], 'scope': 'pooled', 'coverage': protocol['sample_counts'],
               'selection': {'tau': selected, 'criterion': 'val_pooled_fid', 'locked': True},
               'curves': curves, 'policies': policies, 'tradeoffs': tradeoffs,
               'caveats': ['不同 split 的样本与参考分布不同，不能直接比较绝对 FID 判断泛化。',
                           '相同样本数不能消除有限样本偏差；四场景与相邻帧的依赖限制统计外推。'],
               'sourceFiles': [{'path': str(path.relative_to(ROOT)), 'sha256': sha(path)} for path in files]}
    # Atomically expose only a fully verified payload; do not touch v1 or original metadata.
    target = HERE/'page/data_fid.js'
    temporary = HERE/'page/.data_fid.js.tmp'
    temporary.write_text('window.__VIZ_DATA__.fid = ' + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',',':')) + ';\n')
    temporary.replace(target)
    receipt = {'schema':1, 'createdAt':payload['generatedAt'], 'curves':len(curves), 'policies':len(policies),
               'selectionTau':selected, 'mainDataIndexSHA256':sha(HERE/'page/data_index.js'),
               'dataFidSHA256':sha(target), 'sources':payload['sourceFiles'],
               'scope':'Only new v2 FID sidecar; original main metrics validated unchanged',
               'summaryKeys':sorted(summary)}
    (HERE/'fid_export_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
