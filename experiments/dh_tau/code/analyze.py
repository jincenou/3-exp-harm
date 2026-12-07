"""Freeze validation selection; audit complete tau scans and produce analysis.

Selection has no dependencies beyond Python's standard library. Reports require
the existing matplotlib/Pillow environment. No model training is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = (50, 100, 175, 250, 350, 500, 750)
METRICS = ('lpips', 'psnr', 'ssim', 'asset_lpips', 'asset_psnr', 'asset_ssim')
INPUT_METRICS = ('input_lpips', 'input_psnr', 'input_ssim')
POLICY_LABELS = {
    'default_250': '默认固定 250',
    'global_fixed': '验证集最佳全局固定',
    'group_fixed': '验证集最佳可靠分组固定',
    'frame_oracle': '逐帧 GT 事后选择上限',
    'input': '未经修复的输入',
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    def reject_constant(value):
        raise ValueError(f'Nonfinite JSON token in {path}: {value}')
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    left, right = math.floor(index), math.ceil(index)
    return values[left] + (values[right] - values[left]) * (index - left)


def distribution(values):
    return {'count': len(values), 'mean_frame_weighted': mean(values),
            'min': min(values) if values else None,
            **{f'p{int(p * 100):02d}': quantile(values, p) for p in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)},
            'max': max(values) if values else None}


def manifest(root, split):
    path = root / 'audit' / f'{split}.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    mapping = {row['exposure_id']: row for row in rows}
    assert len(mapping) == len(rows), f'Duplicate exposure IDs in {path}'
    return mapping


def aggregate(rows, metrics=METRICS):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene']].append(row)
    per_scene = [dict(scene=scene, count=len(part),
                      **{metric: mean([row.get(metric) for row in part]) for metric in metrics})
                 for scene, part in sorted(groups.items())]
    return {'frames': len(rows), 'scenes': len(groups),
            'scene_equal': {metric: mean([row[metric] for row in per_scene]) for metric in metrics},
            'per_scene': per_scene}


def load_split(root, split, verify_images=True):
    metadata = manifest(root, split)
    expected_ids = set(metadata)
    result = {}
    coverage = []
    row_hashes = []
    for tau in GRID:
        directory = root / 'runs' / 'single' / split / f'tau_{tau}'
        execution_identity = read_json(directory / 'identity.json')
        expected_identity_hash = hashlib.sha256(json.dumps(execution_identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        assert execution_identity['manifest_sha256'] == sha(root / 'audit' / f'{split}.jsonl')
        assert execution_identity['protocol_sha256'] == sha(root / 'audit' / 'protocol.json')
        assert execution_identity['core_sha256'] == sha(root / 'code' / 'core.py')
        assert execution_identity['scan_sha256'] == sha(root / 'code' / 'scan.py')
        assert execution_identity['tau'] == tau and execution_identity['protocol'] == 'single_history0'
        paths = {path.stem: path for path in (directory / 'rows').glob('*.json')}
        missing = sorted(expected_ids - paths.keys())
        extra = sorted(paths.keys() - expected_ids)
        coverage.append({'split': split, 'tau': tau, 'expected': len(expected_ids),
                         'available': len(paths), 'missing': missing, 'extra': extra})
        if missing or extra:
            save_json(root / 'reports' / f'coverage_{split}.json', coverage)
            raise RuntimeError(f'{split} tau={tau}: {len(missing)} missing, {len(extra)} unexpected rows')
        part = {}
        identities = set()
        for key in sorted(expected_ids):
            row = read_json(paths[key])
            meta = metadata[key]
            assert row['id'] == key and row['tau'] == tau, paths[key]
            assert row['scene'] == meta['scene'] and row['camera'] == meta['camera'], paths[key]
            assert row['protocol'] == 'single_history0', paths[key]
            assert row['dit_calls'] == 1, paths[key]
            assert isinstance(row['identity_sha256'], str) and len(row['identity_sha256']) == 64
            assert row['identity_sha256'] == expected_identity_hash, paths[key]
            identities.add(row['identity_sha256'])
            for metric in METRICS + INPUT_METRICS:
                value = row.get(metric)
                if metric.startswith('asset_') and meta['bbox'] is None:
                    assert value is None, (key, metric, value)
                else:
                    assert isinstance(value, (int, float)) and math.isfinite(value), (key, metric, value)
            for metric in ('lpips', 'asset_lpips', 'input_lpips'):
                assert row.get(metric) is None or row[metric] >= -1e-8, (key, metric)
            for metric in ('ssim', 'asset_ssim', 'input_ssim'):
                assert row.get(metric) is None or -1.00001 <= row[metric] <= 1.00001, (key, metric)
            image_path = directory / 'images' / f'{key}.png'
            assert image_path.is_file(), image_path
            assert isinstance(row['image_sha256'], str) and len(row['image_sha256']) == 64
            if verify_images:
                assert sha(image_path) == row['image_sha256'], f'Image hash mismatch: {image_path}'
            part[key] = row
            row_hashes.append((tau, key, sha(paths[key])))
        assert len(identities) == 1, f'Mixed execution identities: {split} tau={tau}'
        result[tau] = part
        coverage[-1].update(identity_sha256=next(iter(identities)), complete=True,
                            image_hashes_verified=verify_images)
    for key in expected_ids:
        for metric in INPUT_METRICS:
            values = [result[tau][key][metric] for tau in GRID]
            assert max(values) - min(values) <= 1e-6, (key, metric, values)
    save_json(root / 'reports' / f'coverage_{split}.json', coverage)
    return metadata, result, digest(row_hashes), coverage


def quality_info(root):
    path = root / 'audit' / 'quality_groups.json'
    if not path.is_file():
        raise FileNotFoundError('Finish source-backed quality-group audit before selecting tau')
    info = read_json(path)
    return info, sha(path)


def choose_global(table):
    summary = {tau: aggregate(list(table[tau].values())) for tau in GRID}
    chosen = min(GRID, key=lambda tau: (summary[tau]['scene_equal']['lpips'], tau))
    return chosen, summary


def group_assignment(value, cuts):
    return ('low_input_lpips', 'middle_input_lpips', 'high_input_lpips')[sum(value > cut for cut in cuts)]


def fit_groups(table, assignments):
    groups = sorted(set(assignments.values()))
    scores, choices, coverage = {}, {}, {}
    for group in groups:
        ids = [key for key, label in assignments.items() if label == group]
        coverage[group] = {'frames': len(ids),
                           'scenes': sorted({table[250][key]['scene'] for key in ids})}
        scores[group] = {str(tau): aggregate([table[tau][key] for key in ids])['scene_equal']['lpips']
                         for tau in GRID}
        choices[group] = min(GRID, key=lambda tau: (scores[group][str(tau)], tau))
    return {'tau_by_group': choices, 'validation_curve': scores, 'validation_coverage': coverage}


def select(root):
    metadata, table, rows_hash, coverage = load_split(root, 'val')
    quality, quality_hash = quality_info(root)
    chosen, summaries = choose_global(table)
    cuts = [quantile([row['input_lpips'] for row in table[250].values()], p) for p in (1 / 3, 2 / 3)]
    assignments = {key: group_assignment(row['input_lpips'], cuts) for key, row in table[250].items()}
    offline = fit_groups(table, assignments)
    offline.update(cuts=cuts, rule='val frame-weighted input-to-GT LPIPS tertiles; group tau selected by scene-equal LPIPS',
                   inference_known=False, interpretation='GT-dependent offline diagnostic; not deployable')
    reliable = None
    if quality.get('inference_known') is True and quality.get('status') in ('available', 'verified'):
        valid_assignments = quality.get('assignments', {}).get('val', {})
        assert set(valid_assignments) <= set(metadata), 'Unknown validation group IDs'
        reliable = fit_groups(table, valid_assignments)
        reliable['validation_unassigned_frames'] = len(metadata) - len(valid_assignments)
    payload = {
        'schema': 1, 'candidate_grid': list(GRID), 'global_tau': chosen,
        'selection_metric': 'full-frame unclipped VGG LPIPS; mean of scene means; lower is better',
        'tie_break': 'smallest tau on exact metric tie',
        'protocol': 'single_history0', 'val_rows_sha256': rows_hash,
        'val_manifest_sha256': sha(root / 'audit' / 'val.jsonl'),
        'test_manifest_sha256': sha(root / 'audit' / 'test.jsonl'),
        'quality_groups_sha256': quality_hash,
        'validation_curves': {str(tau): value for tau, value in summaries.items()},
        'reliable_quality_groups': reliable, 'gt_quality_diagnostic': offline,
        'grid_refinement': 'none; the preregistered seven-point grid is retained',
        'script_sha256_at_selection': sha(__file__),
    }
    path = root / 'audit' / 'selection.json'
    if path.exists():
        old = read_json(path)
        for key, value in payload.items():
            if key != 'script_sha256_at_selection':
                assert old[key] == value, f'Locked selection mismatch: {key}'
        print(json.dumps({'selection': 'verified_existing', 'global_tau': chosen}, ensure_ascii=False), flush=True)
        return old
    for tau in GRID:
        assert not list((root / 'runs' / 'single' / 'test' / f'tau_{tau}' / 'rows').glob('*.json')), \
            'Refuse initial selection after main test outputs exist'
    payload['locked_at_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(path, payload)
    print(json.dumps({'selection': 'locked', 'global_tau': chosen,
                      'val_frames': len(metadata), 'path': str(path)}, ensure_ascii=False), flush=True)
    return payload


def policy_rows(table, tau_by_id):
    return [dict(table[tau][key], selected_tau=tau) for key, tau in sorted(tau_by_id.items())]


def gains(reference, proposed):
    absolute = reference - proposed
    return absolute, absolute / reference * 100 if reference != 0 else None


def group_report(table, assignments, fitted, global_tau, label):
    rows = []
    cross = []
    selected = {}
    groups = sorted(set(assignments.values()))
    for group in groups:
        ids = [key for key, value in assignments.items() if value == group]
        chosen = fitted['tau_by_group'].get(group)
        curve = {tau: aggregate([table[tau][key] for key in ids]) for tau in GRID}
        oracle = policy_rows(table, {key: min(GRID, key=lambda tau: (table[tau][key]['lpips'], tau)) for key in ids})
        for tau in GRID:
            rows.append(dict(diagnostic=label, group=group, tau=tau,
                             selected_on_val=(chosen == tau), **{k: v for k, v in curve[tau].items() if k != 'per_scene'},
                             **curve[tau]['scene_equal']))
        if chosen is None:
            continue
        selected.update({key: chosen for key in ids})
        oracle_score = aggregate(oracle)['scene_equal']['lpips']
        for source_group, source_tau in fitted['tau_by_group'].items():
            cross.append(dict(diagnostic=label, target_group=group, source_group=source_group,
                              own_tau=chosen, used_tau=source_tau, frames=len(ids),
                              scenes=curve[source_tau]['scenes'],
                              lpips=curve[source_tau]['scene_equal']['lpips'],
                              excess_lpips_vs_own=curve[source_tau]['scene_equal']['lpips'] - curve[chosen]['scene_equal']['lpips'],
                              own_lpips=curve[chosen]['scene_equal']['lpips'], oracle_lpips=oracle_score,
                              global_lpips=curve[global_tau]['scene_equal']['lpips']))
    return rows, cross, selected


def make_plots(root, curves, policies, frames, diagnostic_curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = root / 'reports' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, metric in zip(axes, ('lpips', 'psnr', 'ssim')):
        for split in ('val', 'test'):
            ax.plot(GRID, [curves[split][tau]['scene_equal'][metric] for tau in GRID], marker='o', label=split)
        ax.axvline(250, color='grey', linewidth=1, linestyle=':')
        ax.set(xlabel='tau', ylabel=metric.upper())
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Full-frame metrics: equal weight per scene')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(out / f'tau_curves.{suffix}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for scene in sorted({row['scene'] for row in frames}):
        part = [row for row in frames if row['scene'] == scene]
        axes[0].plot(GRID, [mean([row[f'lpips_tau_{tau}'] for row in part]) for tau in GRID], marker='o', label=scene)
    axes[0].set(xlabel='tau', ylabel='Test LPIPS', title='Scene-level response')
    axes[0].legend(fontsize=7)
    values = sorted(row['oracle_gain_vs_global'] for row in frames)
    axes[1].plot(values, [(i + 1) / len(values) for i in range(len(values))])
    axes[1].set(xlabel='Global fixed LPIPS minus oracle LPIPS', ylabel='Fraction of frames', title='GT oracle headroom (frame distribution)')
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'scene_curves_and_headroom.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    counts = Counter(row['oracle_tau'] for row in frames)
    axes[0].bar([str(tau) for tau in GRID], [counts[tau] for tau in GRID])
    axes[0].set(xlabel='GT-selected tau (exact tie: smaller tau)', ylabel='Frame count')
    for group in sorted({row['group'] for row in diagnostic_curves}):
        part = [row for row in diagnostic_curves if row['group'] == group]
        axes[1].plot([row['tau'] for row in part], [row['lpips'] for row in part], marker='o', label=group)
    axes[1].set(xlabel='tau', ylabel='Test LPIPS', title='GT-dependent input-quality diagnostic')
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'tau_winners_and_offline_quality.png', dpi=180)
    plt.close(fig)


def make_visuals(root, metadata, frames, global_tau):
    from PIL import Image, ImageDraw
    output = root / 'reports' / 'visuals'
    output.mkdir(parents=True, exist_ok=True)
    by_id = {row['id']: row for row in frames}
    selected = []
    for scene in sorted({row['scene'] for row in frames}):
        ids = sorted([row['id'] for row in frames if row['scene'] == scene], key=lambda x: hashlib.sha256(x.encode()).hexdigest())
        selected.append((ids[0], 'fixed_hash_sample_' + scene))
    diagnostics = (
        ('most_favorable_global_change', sorted(frames, key=lambda row: (-row['global_gain_vs_default'], row['id']))[:2]),
        ('least_favorable_global_change', sorted(frames, key=lambda row: (row['global_gain_vs_default'], row['id']))[:2]),
        ('largest_candidate_degradation', sorted(frames, key=lambda row: (-max(row[f'lpips_tau_{tau}'] - row['default_lpips'] for tau in GRID), row['id']))[:2]),
        ('nearly_flat', sorted(frames, key=lambda row: (row['candidate_lpips_range'], row['id']))[:2]),
        ('largest_oracle_headroom', sorted(frames, key=lambda row: (-row['oracle_gain_vs_global'], row['id']))[:2]),
    )
    for reason, rows in diagnostics:
        selected.extend((row['id'], reason) for row in rows)
    records = []
    for key, reason in selected:
        row, meta = by_id[key], metadata[key]
        sources = [('input', Path(meta['paths']['input']))]
        sources.extend((f'tau={tau} LPIPS={row[f"lpips_tau_{tau}"]:.4f}',
                        root / 'runs' / 'single' / 'test' / f'tau_{tau}' / 'images' / f'{key}.png') for tau in GRID)
        sources.append(('GT', Path(meta['paths']['gt'])))
        width, height = 384, 216
        canvas = Image.new('RGB', (width * len(sources), height + 56), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 4), f'{reason} | {meta["scene"]} | {meta["camera"]} | {key} | global={global_tau}, oracle={row["oracle_tau"]}', fill='black')
        for i, (label, path) in enumerate(sources):
            with Image.open(path) as image:
                image = image.convert('RGB').resize((1024, 576), Image.Resampling.LANCZOS).resize((width, height), Image.Resampling.LANCZOS)
                canvas.paste(image, (width * i, 56))
            draw.text((width * i + 5, 34), label, fill='black')
        filename = f'{reason}_{key}.png'
        canvas.save(output / filename)
        records.append(dict(id=key, scene=meta['scene'], camera=meta['camera'], reason=reason,
                            file=f'visuals/{filename}', global_gain_vs_default=row['global_gain_vs_default'],
                            oracle_gain_vs_global=row['oracle_gain_vs_global'],
                            candidate_lpips_range=row['candidate_lpips_range'],
                            fixed_selection='smallest SHA256(id) in scene' if reason.startswith('fixed') else None))
    save_json(output / 'selection.json', records)
    return records


def report(root):
    selection = read_json(root / 'audit' / 'selection.json')
    assert selection['candidate_grid'] == list(GRID)
    quality, quality_hash = quality_info(root)
    assert quality_hash == selection['quality_groups_sha256'], 'Quality groups changed after selection'
    curves, tables, metadata = {}, {}, {}
    for split in ('val', 'test'):
        metadata[split], tables[split], rows_hash, _ = load_split(root, split, verify_images=(split == 'test'))
        assert sha(root / 'audit' / f'{split}.jsonl') == selection[f'{split}_manifest_sha256']
        if split == 'val':
            assert rows_hash == selection['val_rows_sha256'], 'Validation results changed after lock'
        _, curves[split] = choose_global(tables[split])
    global_tau = selection['global_tau']
    table = tables['test']
    ids = sorted(metadata['test'])
    oracle_choices = {key: min(GRID, key=lambda tau: (table[tau][key]['lpips'], tau)) for key in ids}
    policies = {
        'default_250': policy_rows(table, {key: 250 for key in ids}),
        'global_fixed': policy_rows(table, {key: global_tau for key in ids}),
        'frame_oracle': policy_rows(table, oracle_choices),
    }
    policy_summaries = {label: aggregate(rows) for label, rows in policies.items()}
    input_rows = [{'id': key, 'scene': row['scene'], **{metric: row['input_' + metric] for metric in ('lpips', 'psnr', 'ssim')}}
                  for key, row in table[250].items()]
    policy_summaries['input'] = aggregate(input_rows, ('lpips', 'psnr', 'ssim'))
    cuts = selection['gt_quality_diagnostic']['cuts']
    offline_assignments = {key: group_assignment(table[250][key]['input_lpips'], cuts) for key in ids}
    offline_curves, offline_cross, offline_choices = group_report(table, offline_assignments,
        selection['gt_quality_diagnostic'], global_tau, 'GT_input_LPIPS_tertiles')
    offline_summary = aggregate(policy_rows(table, offline_choices))
    offline_scene_rows = []
    for group in sorted(set(offline_assignments.values())):
        members = [key for key, label in offline_assignments.items() if label == group]
        group_tau = selection['gt_quality_diagnostic']['tau_by_group'][group]
        for tau in GRID:
            offline_scene_rows.extend(dict(group=group, tau=tau, selected_tau=group_tau, **row)
                for row in aggregate([table[tau][key] for key in members])['per_scene'])
    reliable_curves, reliable_cross, reliable_choices = [], [], {}
    reliable_partial = None
    if selection['reliable_quality_groups'] is not None:
        reliable_assignments = quality.get('assignments', {}).get('test', {})
        assert set(reliable_assignments) <= set(ids)
        reliable_curves, reliable_cross, reliable_choices = group_report(table, reliable_assignments,
            selection['reliable_quality_groups'], global_tau, 'source_backed_quality_groups')
        if set(reliable_choices) == set(ids):
            policies['group_fixed'] = policy_rows(table, reliable_choices)
            policy_summaries['group_fixed'] = aggregate(policies['group_fixed'])
        else:
            reliable_partial = {'covered_frames': len(reliable_choices), 'total_frames': len(ids),
                                'summary_on_covered_only': aggregate(policy_rows(table, reliable_choices)),
                                'not_in_main_table': 'Missing validation group choice or test group assignment; no silent fallback'}
    frames = []
    for key in ids:
        base, glob, oracle = table[250][key], table[global_tau][key], table[oracle_choices[key]][key]
        best = oracle['lpips']
        losses = sorted(table[tau][key]['lpips'] for tau in GRID)
        asset_tau = None
        if base['asset_lpips'] is not None:
            asset_tau = min(GRID, key=lambda tau: (table[tau][key]['asset_lpips'], tau))
        row = dict(id=key, scene=base['scene'], camera=base['camera'],
                   global_tau=global_tau, oracle_tau=oracle_choices[key], asset_oracle_tau=asset_tau,
                   input_lpips=base['input_lpips'], offline_gt_quality_group=offline_assignments[key],
                   default_lpips=base['lpips'], global_lpips=glob['lpips'], oracle_lpips=best,
                   global_gain_vs_default=base['lpips'] - glob['lpips'],
                   oracle_gain_vs_global=glob['lpips'] - best,
                   candidate_lpips_range=losses[-1] - losses[0], winner_margin=losses[1] - losses[0],
                   default_regret=base['lpips'] - best, global_regret=glob['lpips'] - best,
                   acceptable_tau_within_0_001=[tau for tau in GRID if table[tau][key]['lpips'] <= best + .001],
                   acceptable_tau_within_0_005=[tau for tau in GRID if table[tau][key]['lpips'] <= best + .005],
                   asset_fullframe_winner_disagree=(asset_tau != oracle_choices[key]) if asset_tau is not None else None,
                   asset_regret_at_fullframe_tau=(oracle['asset_lpips'] - table[asset_tau][key]['asset_lpips']) if asset_tau is not None else None,
                   fullframe_regret_at_asset_tau=(table[asset_tau][key]['lpips'] - best) if asset_tau is not None else None,
                   **{f'lpips_tau_{tau}': table[tau][key]['lpips'] for tau in GRID})
        frames.append(row)
    candidate_summary_rows, candidate_scene_rows, all_image_rows = [], [], []
    for split in ('val', 'test'):
        for tau in GRID:
            aggregate_value = curves[split][tau]
            candidate_summary_rows.append(dict(split=split, tau=tau, frames=aggregate_value['frames'],
                                               scenes=aggregate_value['scenes'], **aggregate_value['scene_equal']))
            candidate_scene_rows.extend(dict(split=split, tau=tau, **row) for row in aggregate_value['per_scene'])
            all_image_rows.extend(dict(split=split, **row) for row in tables[split][tau].values())
    policy_table = []
    reference_score = policy_summaries['default_250']['scene_equal']['lpips']
    for name in ('input', 'default_250', 'global_fixed', 'group_fixed', 'frame_oracle'):
        if name not in policy_summaries:
            continue
        value = policy_summaries[name]
        delta, percent = gains(reference_score, value['scene_equal']['lpips'])
        policy_table.append(dict(policy=name, label=POLICY_LABELS[name], frames=value['frames'], scenes=value['scenes'],
                                 lpips_gain_vs_default=delta, lpips_gain_vs_default_percent=percent,
                                 **value['scene_equal']))
    paired_scene_rows = []
    for scene in sorted({row['scene'] for row in frames}):
        row = {'scene': scene, 'frames': sum(r['scene'] == scene for r in frames)}
        for name in policies:
            scene_value = next(r for r in policy_summaries[name]['per_scene'] if r['scene'] == scene)
            for metric in ('lpips', 'psnr', 'ssim'):
                row[f'{name}_{metric}'] = scene_value[metric]
        for newer, older in [('global_fixed', 'default_250'), ('frame_oracle', 'global_fixed')]:
            delta, percent = gains(row[f'{older}_lpips'], row[f'{newer}_lpips'])
            row[f'{newer}_gain_vs_{older}'] = delta
            row[f'{newer}_gain_vs_{older}_percent'] = percent
        paired_scene_rows.append(row)
    winner_rows = []
    for scene in sorted({row['scene'] for row in frames}) + ['ALL_FRAMES']:
        part = frames if scene == 'ALL_FRAMES' else [row for row in frames if row['scene'] == scene]
        for tau in GRID:
            winner_rows.append(dict(scene=scene, tau=tau, frames=len(part), count=sum(row['oracle_tau'] == tau for row in part),
                                    fraction=mean([row['oracle_tau'] == tau for row in part]),
                                    competitive_within_0_001=sum(tau in row['acceptable_tau_within_0_001'] for row in part),
                                    competitive_within_0_005=sum(tau in row['acceptable_tau_within_0_005'] for row in part)))
    region = [row for row in frames if row['asset_oracle_tau'] is not None]
    stats = {
        'global_gain_vs_default': distribution([row['global_gain_vs_default'] for row in frames]),
        'oracle_gain_vs_global': distribution([row['oracle_gain_vs_global'] for row in frames]),
        'candidate_lpips_range': distribution([row['candidate_lpips_range'] for row in frames]),
        'winner_margin': distribution([row['winner_margin'] for row in frames]),
        'fraction_global_worse_than_default': mean([row['global_gain_vs_default'] < 0 for row in frames]),
        'fraction_oracle_gain_over_0_001': mean([row['oracle_gain_vs_global'] > .001 for row in frames]),
        'fraction_oracle_gain_over_0_005': mean([row['oracle_gain_vs_global'] > .005 for row in frames]),
        'fraction_oracle_gain_over_0_01': mean([row['oracle_gain_vs_global'] > .01 for row in frames]),
        'asset_bbox_diagnostic': {'frames': len(region),
            'winner_disagreement_fraction': mean([row['asset_fullframe_winner_disagree'] for row in region]),
            'asset_regret_at_fullframe_tau': distribution([row['asset_regret_at_fullframe_tau'] for row in region]),
            'fullframe_regret_at_asset_tau': distribution([row['fullframe_regret_at_asset_tau'] for row in region]),
            'interpretation': 'Padded union bounding box contains background; neither per-instance mask nor verified background/artifact label. No region compositing.'},
        'distribution_weighting': 'Frame-weighted descriptive distributions only; no independent-frame significance claim',
    }
    out = root / 'reports'
    save_csv(out / 'all_per_image.csv', all_image_rows)
    save_csv(out / 'candidate_scene_equal.csv', candidate_summary_rows)
    save_csv(out / 'candidate_per_scene.csv', candidate_scene_rows)
    save_csv(out / 'test_policies.csv', policy_table)
    save_csv(out / 'test_policy_per_scene.csv', paired_scene_rows)
    save_csv(out / 'test_frame_choices_and_regret.csv', frames)
    save_csv(out / 'test_tau_winner_frequencies.csv', winner_rows)
    save_csv(out / 'gt_quality_diagnostic_curves.csv', offline_curves)
    save_csv(out / 'gt_quality_per_scene.csv', offline_scene_rows)
    save_csv(out / 'gt_quality_cross_group_transfer.csv', offline_cross)
    if reliable_curves:
        save_csv(out / 'reliable_quality_group_curves.csv', reliable_curves)
        save_csv(out / 'reliable_quality_cross_group_transfer.csv', reliable_cross)
    save_json(out / 'test_policy_summaries.json', policy_summaries)
    save_json(out / 'test_regret_distributions.json', stats)
    save_json(out / 'gt_quality_diagnostic_summary.json', dict(selection=selection['gt_quality_diagnostic'],
        test_group_fixed=offline_summary, inference_known=False,
        interpretation='Requires GT to assign group; offline diagnostic excluded from realizable strategy table'))
    save_json(out / 'report_identity.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        analyze_sha256=sha(__file__), selection_sha256=sha(root / 'audit' / 'selection.json'),
        selection=selection, protocol='single_history0',
        reliable_quality_partial=reliable_partial,
        source='SplatAD reconstruction, object removal and generated asset reinsertion; fixed production_fd16d868f91f8388',
        target='same-exposure nuScenes GT from paths.gt; not unedited reconstruction paths.target',
        aggregation='scene-equal after per-scene averaging; only four independent test scenes',
        frame_oracle='GT-dependent LPIPS choice among this grid only; PSNR/SSIM from that same chosen image'))
    make_plots(root, curves, policy_summaries, frames, offline_curves)
    visuals = make_visuals(root, metadata['test'], frames, global_tau)
    write_chinese_report(root, selection, policy_summaries, paired_scene_rows, stats, offline_summary, quality, visuals)
    print(json.dumps({'report': str(out / '实验结论.md'), 'global_tau': global_tau,
                      'policies': {k: v['scene_equal'] for k, v in policy_summaries.items()}}, ensure_ascii=False), flush=True)


def write_chinese_report(root, selection, summaries, scenes, stats, offline_summary, quality, visuals):
    score = {key: value['scene_equal']['lpips'] for key, value in summaries.items()}
    global_gain, global_percent = gains(score['default_250'], score['global_fixed'])
    oracle_gain, oracle_percent = gains(score['global_fixed'], score['frame_oracle'])
    improved_scenes = sum(row['global_fixed_gain_vs_default_250'] > 0 for row in scenes)
    chosen = selection['global_tau']
    text = [
        '# 冻结 DiffusionHarmonizer 的时间步扫描结论', '',
        f'验证集按场景等权 LPIPS 选出全局固定 τ={chosen}。独立测试集上，相比默认 250 的 LPIPS 改善为 {global_gain:.6f}（{global_percent:.2f}%）；'
        f'逐帧使用 GT 事后选取候选值，相比该全局固定值还有 {oracle_gain:.6f}（{oracle_percent:.2f}%）的余量。', '',
        '上述逐帧余量需要 GT，尚未证明可由输入图像预测出来。实验只扫描冻结原版主干，每个候选一次 DiT；没有训练判断分支或多专家。', '',
        '## 核心测试表', '',
        '| 策略 | LPIPS ↓ | PSNR ↑ | SSIM ↑ | 性质 |',
        '|---|---:|---:|---:|---|',
    ]
    nature = {'input': '未经模型', 'default_250': '预设常数', 'global_fixed': f'val 锁定 τ={chosen}',
              'group_fixed': '有来源依据且推理可知的组', 'frame_oracle': 'GT 事后选择上限'}
    for name in ('input', 'default_250', 'global_fixed', 'group_fixed', 'frame_oracle'):
        if name in summaries:
            value = summaries[name]['scene_equal']
            text.append(f'| {POLICY_LABELS[name]} | {value["lpips"]:.6f} | {value["psnr"]:.4f} | {value["ssim"]:.6f} | {nature[name]} |')
    text += ['', '所有主表行使用同一批完整测试帧。LPIPS 为未截断 VGG LPIPS，先求场景均值再让场景等权；'
             '逐帧 GT 上限行的 PSNR/SSIM 使用 LPIPS 最优值对应的同一输出，没有分别挑选各指标最优结果。', '',
             '## 三个问题的证据', '',
             '**1. 不同退化质量是否需要不同时间条件？**']
    if selection['reliable_quality_groups'] is None:
        text += ['主验证/测试清单没有同时覆盖、可追溯且推理时可知的质量等级，主表不报告可部署分组固定策略。'
                 '旧新版数据的资产和构造也可能变化，不能把它们直接当作质量等级。质量阶段的局部匹配证据见质量审计。']
    text += [f'辅助诊断以验证集 input→GT LPIPS 的三分位数分组，阈值为 {selection["gt_quality_diagnostic"]["cuts"]}，'
             f'各组 τ 也只由验证集选择：{selection["gt_quality_diagnostic"]["tau_by_group"]}。'
             f'将此规则应用到测试集得到场景等权 LPIPS={offline_summary["scene_equal"]["lpips"]:.6f}。'
             '分组本身依赖 GT，仅用于检查离线退化评分和时间响应是否有关联；不能据此宣称已实现输入自适应。'
             '分组曲线、覆盖与跨组换用时间步的损失单独保存。', '',
             '**2. 同一数据集内部是否存在逐帧差异？**',
             f'全局固定值的逐帧 GT oracle 余量中位数为 {stats["oracle_gain_vs_global"]["p50"]:.6f}，'
             f'90 分位数为 {stats["oracle_gain_vs_global"]["p90"]:.6f}；'
             f'余量超过 0.001 / 0.005 / 0.01 LPIPS 的帧比例分别为 '
             f'{100 * stats["fraction_oracle_gain_over_0_001"]:.2f}% / '
             f'{100 * stats["fraction_oracle_gain_over_0_005"]:.2f}% / '
             f'{100 * stats["fraction_oracle_gain_over_0_01"]:.2f}%。'
             f'最佳与次佳候选差的中位数为 {stats["winner_margin"]["p50"]:.6f}。'
             '这些差值与最佳 τ 频次一起判断；最佳值不同但差值很小时，不能单靠频次证明复杂分支有必要。', '',
             '**3. 动态时间步有多大潜在收益？**',
             f'在当前七点网格、单帧协议下，全局固定→逐帧 GT 上限的主指标差为 {oracle_gain:.6f}（{oracle_percent:.2f}%）。'
             f'全局固定相对默认在 {improved_scenes}/{len(scenes)} 个测试场景上改善。'
             '下面逐场景原始差值用于判断跨场景一致性；相邻帧不作为独立样本做显著性声明。', '',
             '| 场景 | 帧数 | 默认 LPIPS | 全局 LPIPS | GT 上限 LPIPS | 全局相对默认改善 | 上限相对全局改善 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in scenes:
        text.append(f'| {row["scene"]} | {row["frames"]} | {row["default_250_lpips"]:.6f} | {row["global_fixed_lpips"]:.6f} | '
                    f'{row["frame_oracle_lpips"]:.6f} | {row["global_fixed_gain_vs_default_250"]:.6f} '
                    f'({row["global_fixed_gain_vs_default_250_percent"]:.2f}%) | '
                    f'{row["frame_oracle_gain_vs_global_fixed"]:.6f} ({row["frame_oracle_gain_vs_global_fixed_percent"]:.2f}%) |')
    text += ['', '## 区域与视觉诊断', '',
             'asset 指标是可见资产联合 bbox 加 padding 的上下文裁剪，含有背景。它不能代表逐实例 mask、已标注伪影或正确背景。'
             '全图与该裁剪各自偏好的时间步及其损失记录在逐帧表，未拼接区域最优输出。',
             f'本表中有 {stats["asset_bbox_diagnostic"]["frames"]} 帧可定位 bbox；'
             f'全图与裁剪的最优 τ 不同的帧比例为 {100 * (stats["asset_bbox_diagnostic"]["winner_disagreement_fraction"] or 0):.2f}%。'
             '这个比例需结合两种选择的实际 LPIPS 损失，不能直接当作多专家有效性的证据。', '',
             '固定样例在每场景按 exposure ID 的 SHA256 选择，与成绩无关。其他诊断展示全局变化的两端、候选时间步相对 250 的最大损失、曲线近似不变和逐帧余量最大样例；'
             '每张图包含输入、全部候选、GT，同一位置对照。选例数字与路径见 [visuals/selection.json](visuals/selection.json)。', '',
             '## 解释边界与交付', '',
             '单帧结果保留 history=0、1024×576 LANCZOS、BF16、seed=42，GT 为同曝光 nuScenes 实拍。'
             'τ 同时改变缩放、输出混合和时间嵌入；没有额外添加随机噪声。时序 A/B 应单独读取其结果，不能合并本表或将不同滚动轨迹的逐帧最优拼成可实现视频。', '',
             '当前上限只约束候选网格与本推理协议。是否值得引入轻量判断分支，应同时考虑主指标余量、逐场景一致性、视觉身份/结构/接地质量和输入可预测性；'
             '此实验没有测得一个实际自适应网络的增益，也不扩大结论到更多场景。', '',
             '- [全部候选场景等权指标](candidate_scene_equal.csv)',
             '- [逐场景候选曲线数据](candidate_per_scene.csv)',
             '- [主策略表](test_policies.csv)',
             '- [逐帧选择与余量](test_frame_choices_and_regret.csv)',
             '- [原始逐样本指标](all_per_image.csv)',
             '- [τ–指标曲线](figures/tau_curves.png)',
             '- [场景曲线与上限余量分布](figures/scene_curves_and_headroom.png)',
             '- [GT 质量诊断与跨组换用](gt_quality_cross_group_transfer.csv)',
             '- [协议和选择身份](report_identity.json)', '']
    (root / 'reports' / '实验结论.md').write_text('\n'.join(text))


def self_test():
    # Unequal scene sizes: equal-scene selection must differ from frame mean.
    table = {}
    for tau in GRID:
        table[tau] = {str(i): {'id': str(i), 'scene': 'large' if i < 9 else 'small',
                              'lpips': (.1 if i < 9 else .9) if tau == 50 else (.3 if i < 9 else .4)}
                      for i in range(10)}
    chosen, _ = choose_global(table)
    assert chosen == 100
    assert min(GRID, key=lambda tau: mean([r['lpips'] for r in table[tau].values()])) == 50
    choices = {key: min(GRID, key=lambda tau: (table[tau][key]['lpips'], tau)) for key in table[50]}
    assert choices['0'] == 50 and choices['9'] == 100
    assert abs(aggregate(policy_rows(table, choices))['scene_equal']['lpips'] - .25) < 1e-12
    assert group_assignment(.1, [.1, .2]) == 'low_input_lpips'
    assert group_assignment(.3, [.1, .2]) == 'high_input_lpips'
    assert quantile([0, 10], .5) == 5
    print('Analysis self-test passed: scene weighting, tie rule, GT choice, threshold boundaries.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--select', action='store_true')
    action.add_argument('--report', action='store_true')
    action.add_argument('--self-test', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.select:
        select(args.root)
    else:
        report(args.root)
