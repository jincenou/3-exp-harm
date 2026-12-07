"""Read-only task survey; writes its receipt only. No inference or metric parity."""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path('/mnt/ojc/workplace2')
TASK = ROOT / 'unified_harmonization_eval'
TEAM = ROOT / 'STORM-SplatAD-DiffusionHarmonizer'
OUT = TASK / 'audit/team_tau_task_survey_20261204.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summary(rows):
    return dict(records=len(rows), unique_keys=len({r['key'] for r in rows}),
                exposures=len({r['exposure_token'] for r in rows}),
                scenes=len({r['scene'] for r in rows}),
                logs=len({r['log_token'] for r in rows}),
                cameras=len({r['camera'] for r in rows}))


def main():
    start = time.monotonic()
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  status='research_only_no_inference_no_metric_parity',
                  script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
                  scope='Manifest census, static imports, image sample and environment inspection. '
                        'Does not rehash all source images or large model weights.',
                  manifests={}, source_files={}, team_scripts={}, model_files={})
    protocol = json.loads((ROOT / 'dh_scene_tau/audit/protocol.json').read_text())
    all_rows = {}
    for cohort, filename in [('A', 'A_all'), ('B', 'B_visible'), ('next50', 'next50_all')]:
        path = ROOT / 'dh_quality_shift/manifests' / (filename + '.jsonl')
        rows = [json.loads(line) for line in path.open()]
        all_rows[cohort] = rows
        item = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path), **summary(rows))
        item['matches_frozen_protocol'] = item['sha256'] == protocol['sources'][cohort]['sha256']
        item['splits'] = {s: summary([r for r in rows if r['split'] == s])
                          for s in sorted({r['split'] for r in rows})}
        item['top_level_fields'] = sorted(set().union(*(r.keys() for r in rows)))
        item['version_fields'] = sorted(set().union(*(v.keys() for r in rows for v in r['versions'].values())))
        item['versions'] = dict(Counter(q for r in rows for q in r['versions']))
        item['input_roles'] = dict(Counter(v.get('input_role', r['provenance'].get('input_role', 'unspecified'))
                                           for r in rows for v in r['versions'].values()))
        item['edited_flags'] = dict(Counter(str(r['edited']) for r in rows))
        item['version_gt_hash_disagreement'] = sum(len({v['gt_sha256'] for v in r['versions'].values()}) > 1 for r in rows)
        roles = defaultdict(set)
        for r in rows:
            roles[r['log_token']].add(r['split'])
        item['logs_with_multiple_splits'] = {k: sorted(v) for k, v in roles.items() if len(v) > 1}
        item['six_step_logical_predictions'] = sum(len(r['versions']) for r in rows) * 6
        result['manifests'][cohort] = item
    amap = {r['key']: r for r in all_rows['A']}
    issues = []
    for b in all_rows['B']:
        a = amap.get(b['a_key'])
        if a is None:
            issues.append([b['key'], 'missing_A'])
            continue
        for k in ['exposure_token', 'camera', 'timestamp_us', 'scene', 'log_token', 'split']:
            if a[k] != b[k]:
                issues.append([b['key'], k])
        for q in b['versions']:
            if a['versions'][q]['gt_sha256'] != b['versions'][q]['gt_sha256']:
                issues.append([b['key'], q + '_gt_sha256'])
    result['A_on_B'] = dict(records=len(all_rows['B']), unique_a_keys=len({r['a_key'] for r in all_rows['B']}),
                            binding_issues=issues, note='Metadata identities only; source file contents not fully rehashed.')
    main_logs = {r['log_token'] for r in all_rows['A']}
    next_rows = all_rows['next50']
    result['next50_overlap'] = {
        'overlapping': summary([r for r in next_rows if r['log_token'] in main_logs]),
        'nonoverlapping': summary([r for r in next_rows if r['log_token'] not in main_logs]),
        'old_visible_flag_count': sum(bool(r['visible_by_version']['production']) for r in next_rows),
        'threshold128_eligibility': 'not measured in this survey'}
    scene_meta = json.loads((ROOT / 'dh_scene_tau/audit/unique_scene_metadata.json').read_text())
    tags = {r['scene']: r['tags'] for r in scene_meta}
    result['scene_types'] = {c: {t: summary([r for r in rows if t in tags.get(r['scene'], [])])
                                   for t in protocol['tag_rules']} for c, rows in all_rows.items()}
    try:
        from PIL import Image
        samples = []
        for cohort, rows in all_rows.items():
            for idx in sorted({0, len(rows) // 2, len(rows) - 1}):
                r = rows[idx]
                for q, v in r['versions'].items():
                    for role in ['input', 'gt', 'mask']:
                        p = Path(v[role])
                        with Image.open(p) as im:
                            samples.append(dict(cohort=cohort, row_index=idx, key=r['key'], version=q,
                                                role=role, path=str(p), size=list(im.size), mode=im.mode,
                                                format=im.format, bytes=p.stat().st_size,
                                                sha_matches=sha(p) == v[role + '_sha256']))
        result['source_image_samples'] = samples
    except Exception as exc:
        result['source_image_sample_error'] = repr(exc)
    available = {p.stem for p in (TEAM / '评测参考').rglob('*.py')}
    for p in sorted((TEAM / '评测参考').rglob('*.py')):
        imports = []
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                imports.append(dict(line=node.lineno, module=node.module, names=[n.name for n in node.names]))
            elif isinstance(node, ast.Import):
                imports.extend(dict(line=node.lineno, module=n.name) for n in node.names)
        result['team_scripts'][str(p.relative_to(ROOT))] = dict(bytes=p.stat().st_size, sha256=sha(p), imports=imports)
    required = ['harmonizer_runtime', 'fid_inception', 'sweep', 'cohort', 'shared', 'core', 'summarize', 'fid_core']
    result['missing_team_modules_in_archive'] = [n + '.py' for n in required if n not in available]
    for rel in ['diffusion_harmonizer/models/diffusion_harmonizer.pkl',
                'dh_tau/cache/fid/weights-inception-2015-12-05-6726825d.pth',
                'diffusion_harmonizer/official/src/utils/dino_struct.py',
                'diffusion_harmonizer/official/src/pix2pix_turbo_harmonizer.py']:
        p = ROOT / rel
        item = dict(path=str(p), exists=p.exists(), is_symlink=p.is_symlink(), resolved=str(p.resolve()))
        if p.exists():
            item['bytes'] = p.stat().st_size
            if p.suffix == '.py':
                item['sha256'] = sha(p)
        result['model_files'][rel] = item
    for p in [ROOT / 'dh_scene_tau/audit/protocol.json', ROOT / 'dh_quality_shift/audit/statistical_plan.json',
              ROOT / 'dh_quality_shift/audit/scene_split_main.json', ROOT / 'dh_scene_tau/audit/unique_scene_metadata.json',
              TASK / '新对话交接_时间步实验按组员协议重评_20261204.md',
              TASK / '三条实验统一与新基线评测任务_20261204.md',
              TASK / 'audit/team_mask128_feasibility_20261204.json',
              TASK / 'audit/team_archive_full_extraction_20261204.json']:
        result['source_files'][str(p.relative_to(ROOT))] = dict(sha256=sha(p), bytes=p.stat().st_size)
    usage = shutil.disk_usage(ROOT)
    result['filesystem'] = dict(path=str(ROOT), total=usage.total, free=usage.free, used=usage.used)
    try:
        cp = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
                             '--format=csv,noheader'], text=True, capture_output=True, timeout=10)
        result['gpu_probe'] = dict(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr,
                                   meaning='Current session visibility only, not host hardware diagnosis.')
    except Exception as exc:
        result['gpu_probe'] = dict(error=repr(exc))
    env = Path('/mnt/ojc/miniconda3/envs/dh_moe')
    selected = {'torch', 'torchvision', 'numpy', 'scipy', 'pillow', 'torch-fidelity', 'timm', 'diffusers', 'transformers', 'einops'}
    installed = {}
    for site in env.glob('lib/python*/site-packages'):
        for dist in metadata.distributions(path=[str(site)]):
            name = dist.metadata.get('Name', '')
            if name.lower() in selected:
                installed[name] = dist.version
    result['old_environment_metadata'] = dict(path=str(env), exists=env.exists(), versions=installed,
                                             note='Metadata only; no import or CUDA runtime compatibility test.')
    version_records = sum(sum(m['versions'].values()) for m in result['manifests'].values())
    result['capacity_estimates'] = dict(
        version_records=version_records, logical_predictions=version_records * 6,
        whole_feature_bytes_float32=version_records * 8 * 2048 * 4,
        raw_prediction_rgb_bytes=version_records * 6 * 512 * 288 * 3,
        scene_second_moment_bytes_per_34_scenes_float64=34 * 2048 * 2048 * 8,
        primary_bootstrap_fid_evaluations=5 * 7 * 1000,
        note='Uncompressed array estimates. Excludes extra ROI features, temporary files and metadata; '
             'RGB bytes are not a PNG size estimate. No throughput measured.')
    result['elapsed_seconds'] = round(time.monotonic() - start, 3)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ['status', 'A_on_B', 'next50_overlap', 'capacity_estimates', 'elapsed_seconds']}, ensure_ascii=False, indent=2))
    print('receipt:', OUT)


if __name__ == '__main__':
    main()
