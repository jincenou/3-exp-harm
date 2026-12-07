"""Separate, CPU-only FID statistics and validation-locked selection.

No image generation, model loading, or changes to the existing LPIPS experiment.
Pooled results call torch_fidelity 0.4.0's standard metric directly. Small-scene
results use the algebraically equivalent cross-Gram nuclear norm, checked against
the standard function on actual features. Statistical finite-sample bias remains.
"""
from __future__ import annotations

import os
THREADS = int(os.environ.get('FID_ANALYSIS_THREADS', '4'))
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = str(THREADS)

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch_fidelity
import torch_fidelity.metric_fid as standard

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = (50, 100, 175, 250, 350, 500, 750)
VARIANTS = ('gt', 'input') + tuple(f'tau_{t}' for t in GRID)
ATOL = 1e-3
torch.set_num_threads(THREADS)
try:
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=THREADS)
except ImportError:
    _THREAD_LIMIT = None


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.csv')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})
    tmp.replace(path)


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def manifest(split):
    rows = [json.loads(line) for line in (ROOT / 'audit' / f'{split}.jsonl').read_text().splitlines() if line.strip()]
    ensure(len({r['exposure_id'] for r in rows}) == len(rows), f'Duplicate manifest ID: {split}')
    return rows


def implementation_identity():
    ensure(torch_fidelity.__version__ == '0.4.0', 'FID library must be torch_fidelity 0.4.0')
    return dict(analysis_sha256=sha(__file__), standard_metric_file=str(Path(standard.__file__).resolve()),
                standard_metric_sha256=sha(standard.__file__), torch_fidelity_version=torch_fidelity.__version__,
                numpy_version=np.__version__, torch_version=torch.__version__, threads=THREADS,
                mean_covariance_dtype='float64', covariance_ddof=1, numerical_atol=ATOL,
                epsilon_added=0.0, negative_fid_policy='retain raw; clamp only [-1e-3,0) to zero; fail below -1e-3',
                pooled_method='torch_fidelity.metric_fid.fid_statistics_to_metric',
                per_scene_method='cross_Gram_SVD_nuclear_norm_equivalent')


def statistics(features):
    x = np.asarray(features, dtype=np.float64)
    ensure(x.ndim == 2 and len(x) >= 2 and np.isfinite(x).all(), 'Invalid feature matrix')
    mu = x.mean(axis=0, dtype=np.float64); centered = x - mu
    covariance = centered.T @ centered / (len(x) - 1)
    return {'mu': mu, 'sigma': covariance}


def finish_metric(raw, diagnostics):
    ensure(np.isfinite(raw), f'Nonfinite FID: {raw}')
    ensure(raw >= -ATOL, f'FID below numerical tolerance: {raw}')
    return dict(fid=float(max(0.0, raw)), raw_fid=float(raw), negative_fid_clamped=bool(raw < 0),
                epsilon_added=0.0, **diagnostics)


def standard_fid(a, b):
    """Call the unchanged official function, observing its one eigvals operation."""
    observed = {}
    original = np.linalg.eigvals
    def record_eigenvalues(matrix):
        values = original(matrix)
        scale = max(1.0, float(np.max(np.abs(values))))
        tolerance = 1e-8 * scale
        observed.update(eigenvalue_count=int(len(values)), eigenvalue_max_abs=float(np.max(np.abs(values))),
                        eigenvalue_min_real=float(values.real.min()),
                        negative_real_eigenvalues=int(np.sum(values.real < 0)),
                        materially_negative_real_eigenvalues=int(np.sum(values.real < -tolerance)),
                        eigenvalue_max_abs_imag=float(np.max(np.abs(values.imag))),
                        material_eigen_tolerance=tolerance)
        return values
    started = time.perf_counter()
    # The wrapper returns the exact original eigenvalues; no regularization,
    # replacement, thresholding, or second decomposition changes library math.
    np.linalg.eigvals = record_eigenvalues
    try:
        raw = standard.fid_statistics_to_metric(a, b, verbose=False)[standard.KEY_METRIC_FID]
    finally:
        np.linalg.eigvals = original
    ensure(observed.get('eigenvalue_count') == len(a['mu']), 'Standard eigenvalue observation failed')
    ensure(observed['materially_negative_real_eigenvalues'] == 0, f'Material negative eigenvalues: {observed}')
    return finish_metric(raw, dict(method='torch_fidelity_standard_0.4.0',
        spectral_handling='real(sqrt(eigvals(C1@C2).astype(complex128))) exactly as installed library',
        covariance_trace_a=float(np.trace(a['sigma'])), covariance_trace_b=float(np.trace(b['sigma'])),
        covariance_max_abs_a=float(np.max(np.abs(a['sigma']))), covariance_max_abs_b=float(np.max(np.abs(b['sigma']))),
        seconds=time.perf_counter() - started, **observed))


def gram_fid(features_a, features_b):
    """tr sqrt(Ca Cb) = nuclear_norm(A B.T), A/B unbiased centered factors."""
    a = np.asarray(features_a, dtype=np.float64); b = np.asarray(features_b, dtype=np.float64)
    ensure(a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1] and min(len(a), len(b)) >= 2,
           'Invalid cross-Gram shapes')
    started = time.perf_counter()
    ma, mb = a.mean(0), b.mean(0)
    ac = (a - ma) / np.sqrt(len(a) - 1); bc = (b - mb) / np.sqrt(len(b) - 1)
    cross = ac @ bc.T
    singular = np.linalg.svd(cross, compute_uv=False)
    trace_a, trace_b = float(np.sum(ac * ac)), float(np.sum(bc * bc))
    raw = float(np.sum((ma - mb) ** 2) + trace_a + trace_b - 2 * singular.sum())
    return finish_metric(raw, dict(method='cross_Gram_SVD_nuclear_norm_equivalent',
        spectral_handling='nonnegative singular values; no covariance eigenvalue clipping or ridge',
        covariance_trace_a=trace_a, covariance_trace_b=trace_b,
        gram_shape=list(cross.shape), singular_value_min=float(singular.min()),
        singular_value_max=float(singular.max()), negative_real_eigenvalues=None,
        seconds=time.perf_counter() - started))


def close_metric(left, right, label):
    error = abs(left['raw_fid'] - right['raw_fid'])
    ensure(error <= ATOL, f'{label}: error {error} exceeds {ATOL}')
    return dict(label=label, absolute_error=error, atol=ATOL, left_raw=left['raw_fid'], right_raw=right['raw_fid'])


def load_features(split):
    protocol_path = ROOT / 'audit/fid/protocol.json'; protocol = read(protocol_path)
    rows = manifest(split); ids = [r['exposure_id'] for r in rows]; scenes = [r['scene'] for r in rows]
    ensure(len(rows) == protocol['sample_counts'][split], f'Unexpected {split} sample count')
    ensure(sha(ROOT / 'audit' / f'{split}.jsonl') == protocol['manifests'][split], 'Manifest changed')
    features, lineage = {}, {}
    for variant in VARIANTS:
        path = ROOT / 'runs/fid/features' / split / f'{variant}.npz'
        sidecar = path.with_suffix('.json'); meta = read(sidecar)
        ensure(meta['status'] == 'complete' and meta['scope'] == 'formal', f'Incomplete/nonformal {sidecar}')
        ensure(meta['schema_version'] == 1 and meta['samples'] == len(ids), f'Bad schema/count {sidecar}')
        ensure(meta['feature_shape'] == [len(ids), 2048] and meta['feature_dtype'] == 'float32' and meta['finite'] is True,
               f'Invalid feature declaration {sidecar}')
        ensure(digest(meta['identity']) == meta['identity_sha256'], f'Identity digest mismatch {sidecar}')
        identity = meta['identity']
        ensure(identity['split'] == split and identity['variant'] == variant, f'Identity scope mismatch {sidecar}')
        ensure(identity['protocol_sha256'] == sha(protocol_path), f'Protocol mismatch {sidecar}')
        ensure(identity['manifest_sha256'] == protocol['manifests'][split], f'Manifest identity mismatch {sidecar}')
        ensure(identity['weights_sha256'] == protocol['weights_sha256'], f'Weight identity mismatch {sidecar}')
        ensure(identity['main_protocol_sha256'] == protocol['main_protocol_sha256'] and
               identity['extractor_code_sha256'] == sha(ROOT / 'code/fid_extract.py') and
               identity['runner_sha256'] == sha(ROOT / 'fid_run.sh'), f'Extractor/source protocol changed {sidecar}')
        ensure(identity['feature_extractor'] == protocol['feature_extractor'] and
               identity['feature_library_version'] == '0.4.0' and identity['feature_dim'] == 2048 and
               identity['tf32'] is False and identity['autocast'] is False, f'Feature implementation mismatch {sidecar}')
        ensure(identity['source_lineage_sha256'] == digest(meta['sources']), f'Lineage digest mismatch {sidecar}')
        if split == 'test':
            ensure(identity['fid_selection_sha256'] == sha(ROOT / 'audit/fid/selection.json'), f'Test cache uses another FID lock {sidecar}')
        npz_sha = sha(path); ensure(npz_sha == meta['npz_sha256'], f'Corrupt features {path}')
        with np.load(path, allow_pickle=False) as content:
            ensure(set(content.files) == {'ids', 'scenes', 'features'}, f'Unexpected npz keys {path}')
            ensure(content['ids'].tolist() == ids and content['scenes'].tolist() == scenes, f'ID/scene/order mismatch {path}')
            array = content['features'].copy()
        ensure(array.dtype == np.float32 and array.shape == (len(ids), 2048) and np.isfinite(array).all(), f'Bad values {path}')
        ensure(len(meta['sources']) == len(rows), f'Wrong lineage count {sidecar}')
        for source, row in zip(meta['sources'], rows):
            ensure(source['id'] == row['exposure_id'] and source['scene'] == row['scene'] and source['camera'] == row['camera']
                   and source['sample_data_token'] == row['sample_data_token'], f'Wrong source lineage {sidecar}')
            ensure(Path(source['image_path']).is_file(), f'Missing source {source["image_path"]}')
            if variant in ('gt', 'input'):
                ensure(source['image_sha256'] == row['files'][variant]['sha256'], f'Wrong original image hash {sidecar}')
            else:
                record = read(source['row_path'])
                ensure(sha(source['row_path']) == source['row_sha256'], f'Output row changed {source["row_path"]}')
                ensure(record['id'] == source['id'] and record['tau'] == int(variant[4:]) and
                       record['image_sha256'] == source['image_sha256'], f'Output lineage mismatch {sidecar}')
        features[variant] = array
        lineage[variant] = dict(npz_sha256=npz_sha, sidecar_sha256=sha(sidecar), identity_sha256=meta['identity_sha256'])
    return rows, features, dict(split=split, fid_protocol_sha256=sha(protocol_path), manifest_sha256=protocol['manifests'][split],
                               feature_files=lineage, implementation=implementation_identity())


def calculate_split(split, rows, features, identity):
    cache = ROOT / 'runs/fid/analysis_cache' / f'{split}.json'
    key = digest(identity)
    if cache.exists():
        saved = read(cache); ensure(saved['identity_sha256'] == key, f'Stale analysis cache {cache}')
        return saved
    gt = features['gt']; gt_stats = statistics(gt)
    curves, per_scene = [], []
    scene_indices = {s: np.asarray([i for i, r in enumerate(rows) if r['scene'] == s]) for s in sorted({r['scene'] for r in rows})}
    for variant in VARIANTS[1:]:
        print(json.dumps(dict(event='fid_statistics', split=split, variant=variant)), flush=True)
        result = standard_fid(statistics(features[variant]), gt_stats)
        curves.append(dict(split=split, variant=variant, tau=int(variant[4:]) if variant.startswith('tau_') else None,
                           n=len(rows), dimensions=2048, aggregation='pooled', **result))
        for scene, ix in scene_indices.items():
            result = gram_fid(features[variant][ix], gt[ix])
            per_scene.append(dict(split=split, scene=scene, variant=variant,
                                  tau=int(variant[4:]) if variant.startswith('tau_') else None,
                                  n=len(ix), dimensions=2048, aggregation='per_scene_auxiliary', **result))
    validation = validate_actual(split, rows, features, curves, per_scene, gt_stats)
    result = dict(status='complete', identity=identity, identity_sha256=key,
                  curves=curves, per_scene=per_scene, numerical_validation=validation)
    save(cache, result)
    return result


def validate_actual(split, rows, features, curves, per_scene, gt_stats):
    gt, source = features['gt'], features['input']
    own = statistics(source)
    reference = standard.fid_features_to_statistics(torch.from_numpy(source.astype(np.float64)))
    mean_error = float(np.max(np.abs(own['mu'] - reference['mu'])))
    covariance_error = float(np.max(np.abs(own['sigma'] - reference['sigma'])))
    ensure(mean_error <= 1e-10 and covariance_error <= 1e-10, 'Independent covariance disagrees with standard')
    self_result = standard_fid(gt_stats, gt_stats)
    ensure(abs(self_result['raw_fid']) <= ATOL, f'{split} same-feature FID != approximately zero')
    baseline = next(r for r in curves if r['variant'] == 'input')
    standard_cov_result = standard_fid(reference, gt_stats)
    permutation = standard_fid(statistics(source[::-1]), statistics(gt[::-1]))
    gram = gram_fid(source, gt)
    checks = [close_metric(baseline, standard_cov_result, 'independent covariance vs standard np.cov'),
              close_metric(baseline, permutation, 'full-set permutation invariance'),
              close_metric(baseline, gram, 'full-set cross-Gram vs official pooled metric')]
    smallest = min(Counter(r['scene'] for r in rows).items(), key=lambda x: (x[1], x[0]))[0]
    ix = np.asarray([i for i, row in enumerate(rows) if row['scene'] == smallest])
    scene_standard = standard_fid(statistics(source[ix]), statistics(gt[ix]))
    scene_gram = next(r for r in per_scene if r['scene'] == smallest and r['variant'] == 'input')
    checks.append(close_metric(scene_standard, scene_gram, f'smallest scene {smallest} cross-Gram vs official'))
    return dict(status='passed', split=split, tolerance_fid_units=ATOL, self_images_raw_fid=self_result['raw_fid'],
                self_images_diagnostics=self_result, independent_mean_max_error=mean_error,
                independent_covariance_max_error=covariance_error, comparisons=checks,
                smallest_scene_standard_diagnostics=scene_standard,
                self_test_scope='same actual GT feature matrix; image decode determinism belongs to extraction audit',
                statistical_bias_removed=False)


def lock_selection(value):
    path = ROOT / 'audit/fid/selection.json'
    candidates = [r for r in value['curves'] if r['tau'] is not None]
    chosen = min(candidates, key=lambda r: (r['fid'], r['tau']))
    payload = dict(schema_version=1, status='locked', selected_tau=chosen['tau'], candidate_grid=list(GRID),
                   selection_metric='val_pooled_fid', tie_break='smaller tau on exact FID tie',
                   validation_identity_sha256=value['identity_sha256'],
                   protocol_sha256=value['identity']['fid_protocol_sha256'],
                   fid_protocol_sha256=value['identity']['fid_protocol_sha256'],
                   validation_curves=[dict(tau=r['tau'], fid=r['fid'], raw_fid=r['raw_fid'], n=r['n']) for r in candidates],
                   original_lpips_selection_sha256=sha(ROOT / 'audit/selection.json'),
                   original_lpips_global_tau=read(ROOT / 'audit/selection.json')['global_tau'],
                   numerical_validation_status=value['numerical_validation']['status'])
    if path.exists():
        existing = read(path)
        ensure({k: existing[k] for k in payload} == payload, 'Existing FID selection disagrees; refusing overwrite')
        return existing
    ensure(not (ROOT / 'runs/fid/analysis_cache/test.json').exists() and not (ROOT / 'reports/fid/summary.json').exists(),
           'Refusing initial validation selection after test FID analysis exists')
    payload['locked_at_utc'] = datetime.now(timezone.utc).isoformat()
    save(path, payload)
    return payload


def read_choices(rows):
    path = ROOT / 'reports/test_frame_choices_and_regret.csv'
    with path.open(newline='') as stream: choices = list(csv.DictReader(stream))
    mapping = {r['id']: r for r in choices}
    ensure(len(mapping) == len(rows) and set(mapping) == {r['exposure_id'] for r in rows}, 'Original LPIPS choice coverage mismatch')
    return mapping


def test_policies(rows, features, selection, split_result):
    lpips_selection = read(ROOT / 'audit/selection.json'); choices = read_choices(rows)
    ids = [r['exposure_id'] for r in rows]
    tau_maps = {
        'default_250': [250] * len(rows),
        'lpips_global': [lpips_selection['global_tau']] * len(rows),
        'lpips_group': [lpips_selection['gt_quality_diagnostic']['tau_by_group'][choices[k]['offline_gt_quality_group']] for k in ids],
        'lpips_frame_oracle': [int(choices[k]['oracle_tau']) for k in ids],
        'fid_val_fixed': [selection['selected_tau']] * len(rows),
    }
    labels = dict(input='未经修复的输入', default_250='默认固定250', lpips_global='原LPIPS验证全局固定',
                  lpips_group='GT质量分组诊断（LPIPS选τ）', lpips_frame_oracle='LPIPS逐帧GT选择策略的FID（非FID上限）',
                  fid_val_fixed='FID验证集选择的全局固定τ')
    table = {tau: {key: read(ROOT / 'runs/single/test' / f'tau_{tau}/rows/{key}.json') for key in ids} for tau in GRID}
    gt_stats = statistics(features['gt'])
    results, per_scene = [], []
    lookup = {r['variant']: r for r in split_result['curves']}
    for name in ('input', *tau_maps):
        if name == 'input':
            taus = None; matrix = features['input']; metric = lookup['input']
        else:
            taus = tau_maps[name]
            if len(set(taus)) == 1:
                matrix = features[f'tau_{taus[0]}']; metric = lookup[f'tau_{taus[0]}']
            else:
                matrix = np.stack([features[f'tau_{tau}'][i] for i, tau in enumerate(taus)])
                metric = standard_fid(statistics(matrix), gt_stats)
        source_rows = [table[250][key] if taus is None else table[taus[i]][key] for i, key in enumerate(ids)]
        metrics = {}
        for m in ('lpips', 'psnr', 'ssim'):
            field = 'input_' + m if name == 'input' else m
            metrics[m] = float(np.mean([np.mean([r[field] for r in source_rows if r['scene'] == scene])
                                       for scene in sorted({r['scene'] for r in rows})]))
        results.append(dict(policy=name, label=labels[name], tau=None if taus is None else taus[0] if len(set(taus)) == 1 else 'per_frame',
                            n=len(rows), dimensions=2048, aggregation='pooled', fid=metric['fid'], raw_fid=metric['raw_fid'],
                            lpips_aggregation='scene_equal', **metrics,
                            selection_source='input' if name == 'input' else 'val_pooled_fid' if name == 'fid_val_fixed' else
                                'test_GT_LPIPS_posthoc' if name == 'lpips_frame_oracle' else 'val_LPIPS_locked',
                            inference_known=name not in ('lpips_group', 'lpips_frame_oracle'),
                            selected_taus=dict(Counter(map(str, taus))) if taus is not None else {},
                            selection_ids_and_taus_sha256=digest(list(zip(ids, taus))) if taus is not None else None))
        for scene in sorted({r['scene'] for r in rows}):
            ix = np.asarray([i for i, row in enumerate(rows) if row['scene'] == scene])
            if name == 'input' or len(set(taus)) == 1:
                variant = 'input' if name == 'input' else f'tau_{taus[0]}'
                value = next(r for r in split_result['per_scene'] if r['scene'] == scene and r['variant'] == variant)
            else:
                value = gram_fid(matrix[ix], features['gt'][ix])
            per_scene.append(dict(split='test', scene=scene, variant='policy:' + name, tau=results[-1]['tau'],
                                  n=len(ix), dimensions=2048, aggregation='per_scene_auxiliary',
                                  fid=value['fid'], raw_fid=value['raw_fid'], method=value['method']))
    return results, per_scene


def write_report(val, test, selection, policies, policy_scenes):
    destination = ROOT / 'reports/fid'; destination.mkdir(parents=True, exist_ok=True)
    curves = val['curves'] + test['curves']; scenes = val['per_scene'] + test['per_scene'] + policy_scenes
    save_csv(destination / 'curves.csv', curves); save_csv(destination / 'per_scene.csv', scenes)
    save_csv(destination / 'test_policies.csv', policies)
    limitations = read(ROOT / 'audit/fid/protocol.json')['limitations']
    summary = dict(schema_version=1, status='complete', selection=selection, curves=curves, per_scene=scenes,
                   test_policies=policies, numerical_validation={'val': val['numerical_validation'], 'test': test['numerical_validation']},
                   identity={'val': val['identity'], 'test': test['identity'],
                             'fid_selection_sha256': sha(ROOT / 'audit/fid/selection.json'),
                             'lpips_selection_sha256': sha(ROOT / 'audit/selection.json'),
                             'lpips_choices_sha256': sha(ROOT / 'reports/test_frame_choices_and_regret.csv')},
                   fid_aggregation='pooled samples, not scene-macro', paired_metrics_aggregation='scene_equal',
                   scope='single_history0; existing saved PNG outputs; no extra Diffusion forward',
                   limitations=limitations,
                   note='LPIPS-frame selection is a GT-informed existing policy; its FID is not a FID oracle or upper bound')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, split in zip(axes, ('val', 'test')):
        values = [r for r in curves if r['split'] == split and r['tau'] is not None]
        baseline = next(r for r in curves if r['split'] == split and r['variant'] == 'input')
        ax.plot([r['tau'] for r in values], [r['fid'] for r in values], 'o-', color='#247b89', label='Fixed tau')
        ax.axhline(baseline['fid'], color='#b7772e', linestyle='--', label='Unrepaired input')
        ax.axvline(selection['selected_tau'], color='#555555', linestyle=':', label='Val-selected fixed tau')
        ax.set(xlabel='Time condition tau', title=f'{split}: pooled n={baseline["n"]}', xticks=list(GRID))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('FID (lower is better)'); axes[1].legend(fontsize=8)
    fig.suptitle('Frozen DiffusionHarmonizer: FID within each fixed split')
    fig.tight_layout(); fig.savefig(destination / 'tau_fid_curves.png', dpi=180); fig.savefig(destination / 'tau_fid_curves.pdf'); plt.close(fig)
    lines = ['# FID补充实验', '',
             f'验证集 pooled FID 在预定七候选中选择 τ={selection["selected_tau"]}，随后锁定并评价测试集。原 LPIPS 全局、GT 质量分组和逐帧选择均未重新拟合。', '',
             'FID 主结果合并同一 split 的全部配对样本：val 1705、test 1635；对应唯一物理曝光 1699/1623。保留冻结清单中的重复曝光权重。FID 与配对指标回答不同问题；下表 FID 为 pooled，LPIPS/PSNR/SSIM 沿用原实验场景等权。', '',
             '|策略|τ|FID↓|LPIPS↓|PSNR↑|SSIM↑|', '|---|---:|---:|---:|---:|---:|']
    lines += [f'|{r["label"]}|{r["tau"] if r["tau"] is not None else "—"}|{r["fid"]:.6f}|{r["lpips"]:.6f}|{r["psnr"]:.4f}|{r["ssim"]:.6f}|' for r in policies]
    lines += ['', 'LPIPS逐帧GT选择所得集合的FID不是FID上限，也不是可部署自适应策略。FID不可逐帧分解；逐场景FID在 per_scene.csv 中仅作辅助，不取平均替代 pooled FID。val 的 scene-0395 仅34帧，逐场景小样本数值尤其不宜作稳定排序。', '',
              '使用固定 torch_fidelity 0.4.0 Inception 2048维特征；均值、无偏样本协方差以float64计算。pooled调用标准函数；逐场景使用等价交叉Gram SVD，并与实际特征的标准函数结果交叉核验。n<2048协方差秩亏，未添加ε；raw FID、微负值、特征值虚部及数值对账保留在summary.json，数值容差预设为1e-3 FID单位。数值检查不会消除有限样本偏差。', '',
              'FID基于已有保存PNG；输入与GT沿用RGB/LANCZOS 1024×576，再走统一Inception预处理。没有新扩散前向或训练。', '',
              '数值核验：val/test实际GT自比较近零、全量排列不变、独立协方差与标准库一致、pooled及最小场景交叉Gram与标准函数一致。具体误差见summary.json。']
    (destination / 'FID补充报告.md').write_text('\n'.join(lines) + '\n')
    summary['artifacts'] = {p.name: sha(p) for p in destination.iterdir() if p.name != 'summary.json' and p.is_file()}
    save(destination / 'summary.json', summary)


def self_test():
    rng = np.random.default_rng(9051); records = []
    for n, m, d in ((37, 41, 8), (7, 7, 32), (20, 12, 48)):
        a, b = rng.normal(size=(n, d)), rng.normal(size=(m, d)) + .15
        x, y = standard_fid(statistics(a), statistics(b)), gram_fid(a, b)
        records.append(close_metric(x, y, f'synthetic n={n},m={m},d={d}'))
        same = standard_fid(statistics(a), statistics(a)); ensure(abs(same['raw_fid']) <= ATOL, 'Synthetic self FID')
    mu = np.zeros(3); c1 = np.diag([1., 4., 9.]); c2 = np.diag([4., 9., 16.])
    diagonal = standard_fid(dict(mu=mu, sigma=c1), dict(mu=np.ones(3), sigma=c2))
    ensure(abs(diagonal['raw_fid'] - 6.) < 1e-12, 'Analytical diagonal Gaussian fixture')
    result = dict(status='passed', implementation=implementation_identity(), comparisons=records,
                  analytic_diagonal_expected=6.0, analytic_diagonal_actual=diagonal['raw_fid'])
    save(ROOT / 'audit/fid/statistics_self_test.json', result); print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(); action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--select-val', action='store_true'); action.add_argument('--report', action='store_true')
    action.add_argument('--self-test', action='store_true'); args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.report:
        ensure((ROOT / 'audit/fid/selection.json').exists(), 'Lock FID validation selection before test analysis')
    val_rows, val_features, val_identity = load_features('val')
    val = calculate_split('val', val_rows, val_features, val_identity)
    selection = lock_selection(val)
    if args.select_val:
        print(json.dumps(dict(status='locked', selected_tau=selection['selected_tau'])), flush=True); return
    del val_features
    test_rows, test_features, test_identity = load_features('test')
    test = calculate_split('test', test_rows, test_features, test_identity)
    policies, policy_scenes = test_policies(test_rows, test_features, selection, test)
    write_report(val, test, selection, policies, policy_scenes)
    print(json.dumps(dict(status='complete', selected_tau=selection['selected_tau'], output=str(ROOT / 'reports/fid'))), flush=True)


if __name__ == '__main__':
    main()
