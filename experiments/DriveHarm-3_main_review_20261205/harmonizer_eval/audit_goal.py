"""Read-only evidence checks for the complete eight-stage objective.

Numerical checks already performed by the phase-specific verifiers are reused
only after checking their source/artifact hash chains. This does not manufacture
scientific or document review: those separate signed-by-content receipts must
exist and bind the final reports before the whole goal can pass.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import subprocess
from .common import ROOT, Path, read_json, lines, save_json, sha

OUT = ROOT / 'runs/unification_audit_20261205'
TAU = ROOT / 'runs/tau_512x288_20261205'
ENV = ROOT / 'runs/scene_type_512x288_20261205/versions/environment_conditions_v1'
LONG = ROOT / 'runs/shared_long_512x288_20261205'
MOE = ROOT / 'runs/shared_moe_512x288_20261205'
EXT = ROOT / 'runs/shared_extensions_512x288_20261205'
DATA = ROOT / 'data/driveharm_unified/current'


def hashes(mapping, base=ROOT):
    def check(item):
        name, expected = item
        assert sha(base / name) == expected, name
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, mapping.items()))


def protocol(path):
    note = read_json(path)
    for key in ('source_sha256', 'runtime_sources', 'code_sha256'):
        if isinstance(note.get(key), dict):
            hashes(note[key])
    return note


def source_and_weights():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == 'e5f6d382c844636f3b4d1cb601c3edfdc0790085'
    registry = read_json(OUT / 'code_registry.json')
    hashes(registry['sources'])
    weights = read_json(OUT / 'weight_registry.json')['weights']
    hashes({p: v['sha256'] for p, v in weights.items()})
    for p, v in weights.items():
        assert Path(p).stat().st_size == v['bytes']
    core = protocol(TAU / 'protocol.json')
    assert core['train_updates'] == core['history'] == 0
    assert core['size_wh'] == [512, 288] and core['timesteps'] == [150, 200, 250, 300, 350, 400]
    assert core['denoiser_calls_per_image_timestep'] == core['dit_calls_per_image_timestep'] == 1
    return {'weights': len(weights), 'code_files': len(registry['sources']), 'no_new_training': True}


def dataset():
    release = read_json(DATA / 'RELEASE.json')
    receipt = read_json(DATA / 'NAMESPACE_VERIFICATION.json')
    assert release['status'] == 'ready' and receipt['status'] == 'passed'
    assert DATA.resolve().name == 'merged_20261205_v2'
    assert sha(DATA / 'RELEASE.json') == receipt['release_sha256']
    assert sha(ROOT / 'harmonizer_eval/verify_merged.py') == receipt['verifier_sha256']
    hashes(release['metadata_sha256'], DATA)
    rows = lines(DATA / 'metadata/exposures.jsonl')
    excluded = lines(DATA / 'metadata/excluded_records.jsonl')
    groups = lines(DATA / 'metadata/groups.jsonl')
    by_id = {r['id']: r for r in rows}
    assert len(rows) == len(by_id) == 19831
    assert len({r['sample_data_token'] for r in rows}) == 19752
    assert len(excluded) == 42 and not set(by_id).intersection(r['exposure_id'] for r in excluded)
    assert len(groups) == 3575 and all(len(g['instance_tokens']) >= 2 for g in groups)
    role = defaultdict(set)
    for r in rows:
        role[r['log_token']].add(r['split'])
        assert r['supervision'] == 'gt' and r['target_role'] == 'unedited reconstruction'
        if r['has_5k']:
            assert r['versions']['production']['files']['gt']['sha256'] == r['versions']['5k']['files']['gt']['sha256']
    assert len(role) == 25 and all(len(v) == 1 for v in role.values())
    assert role['bc41a49366734ebf978d6a71981537dc'] == {'train'}
    all_split_ids = []
    for split, expected in [('train', 14677), ('val', 2404), ('test', 2750)]:
        members = lines(DATA / 'splits' / (split + '.jsonl'))
        assert len(members) == expected
        assert all(r == by_id[r['id']] and r['split'] == split for r in members)
        all_split_ids.extend(r['id'] for r in members)
    assert len(all_split_ids) == len(set(all_split_ids)) == len(rows)
    common = lines(DATA / 'splits/common_test.jsonl')
    assert len(common) == 2750
    for r in common:
        assert r['common_test_eligible'] and r['split'] == 'test'
        assert not any(r['model_training_log_seen'].values())
        assert not any(r['model_development_log_seen'].values())
    assert not lines(DATA / 'splits/trained3000_unseen_val.jsonl')
    return {'records': len(rows), 'physical_exposures': 19752, 'logs': len(role),
            'prior_full_media_hash_verification': receipt['verified_unique_media_inodes'],
            'prior_full_ancillary_hash_verification': receipt['verified_ancillary_paths'],
            'current_check_scope': 'All frozen metadata and member semantics; full media hashing retained in namespace receipt'}


def metrics():
    core = read_json(ROOT / 'runs/shared_scoring_engineering_20261205/parity.json')
    assert core['status'] == 'passed' and core['records'] == 44 and core['all_rgb_hashes_equal']
    assert core['max_absolute_error']['features'] < 1e-5
    assert core['max_absolute_error']['dino'] < 1e-7
    ext = protocol(EXT / 'preflight.json')
    assert ext['status'] == 'passed'
    assert all(c['manual_max_abs'] == c['repeat_abs'] == c['identity_value'] == 0 for c in ext['lpips']['checks'])
    assert ext['fvd']['manual_resize_max_abs'] == ext['fvd']['repeat_max_abs'] == 0
    protocol(EXT / 'protocol.json')
    return {'core_parity_records': 44, 'lpips_forward_parity': True, 'fvd_preprocessing_parity': True,
            'classmate_original_test_absolute_scores_reproduced': False}


def timestep():
    cfg = protocol(TAU / 'protocol.json')
    assert sha(TAU / 'manifests/records.jsonl') == cfg['records_sha256']
    for source in cfg['source_manifests'].values():
        assert sha(source['path']) == source['sha256']
    complete = read_json(TAU / 'audit/main_experiment_completion.json')
    paths = {'coverage_and_runtime_identity': 'audit/final_integrity.json',
             'validation_selection_lock': 'audit/selection_lock.json',
             'report_and_all_artifacts': 'reports/artifact_manifest.json',
             'visual_review': 'audit/report_review.json'}
    hashes({paths[k]: h for k, h in complete['requirements'].items()}, TAU)
    assert complete['status'] == 'complete' and complete['actual_dit_calls'] == 292200
    hashes(read_json(TAU / 'reports/artifact_manifest.json'), TAU)
    chunk_files = {}
    for phase in ('val', 'rest'):
        for receipt in (TAU / 'features' / phase).glob('*.json'):
            d = read_json(receipt)
            assert d['protocol_sha256'] == sha(TAU / 'protocol.json')
            chunk_files[str(receipt.with_suffix('.npz'))] = d['sha256']
    assert len(chunk_files) == 3056
    hashes(chunk_files)
    count = 0
    for p in (TAU / 'bootstrap').glob('*.json'):
        d = read_json(p)
        assert d['repeats'] == 1000 and d['protocol_sha256'] == sha(TAU / 'protocol.json')
        assert sha(p.with_suffix('.npz')) == d['sha256']
        count += 1
    assert count == 12
    return {'records': 48700, 'dit_calls': 292200, 'rechecked_feature_chunks': len(chunk_files), 'bootstrap_groups': count}


def environment():
    cfg = protocol(ENV / 'protocol.json')
    hashes(cfg['artifact_sha256'], ENV)
    complete = read_json(ENV / 'audit/completion.json')
    assert complete['status'] == 'complete'
    for key, p in [('protocol_sha256', 'protocol.json'), ('selection_sha256', 'analysis/selection_lock.json'),
                   ('numerical_audit_sha256', 'audit/result_integrity.json'), ('visual_review_sha256', 'audit/visual_review.json'),
                   ('report_sha256', 'reports/环境分类实验结果报告.md')]:
        assert sha(ENV / p) == complete[key]
    numeric = read_json(ENV / 'audit/result_integrity.json')
    hashes(numeric['sources'], ENV)
    hashes(numeric['artifacts'], ENV)
    for name, b in numeric['bootstrap'].items():
        assert sha(ENV / 'analysis/bootstrap' / (name + '.json')) == b['receipt_sha256']
        assert sha(ENV / 'analysis/bootstrap' / (name + '.npz')) == b['arrays_sha256']
    roles = read_json(ENV / 'log_splits.json')
    assert len(roles) == len({r['log_token'] for r in roles}) == 25
    assert dict(Counter(r['split'] for r in roles)) == {'development': 6, 'val': 9, 'test': 9, 'descriptive': 1}
    assert {r['class_id'] for r in roles} == {'day_ordinary', 'day_rain_wet', 'night'}
    assert all(r['split'] == 'descriptive' for r in roles if r['class_id'] == 'night')
    deletion = read_json(ROOT / 'runs/scene_type_512x288_20261205/road_experiment_deletion_receipt.json')
    assert deletion['status'] == 'deleted_as_user_requested' and not Path(deletion['path']).exists()
    return {'classes': 3, 'logs': 25, 'bootstrap_groups': len(numeric['bootstrap']), 'night_descriptive_only': True}


def comparison(root):
    cfg = protocol(root / 'protocol.json')
    assert sha(root / 'records.jsonl') == cfg['records_sha256']
    receipt = read_json(root / 'reports/integrity.json')
    assert receipt['status'] == 'passed' and receipt['scope'] == 'core_and_extensions'
    assert receipt['code_sha256'] == sha(ROOT / 'harmonizer_eval/shared_comparison.py')
    hashes(receipt['sources'])
    hashes(receipt['reports'], root / 'reports')
    assert receipt['history_chains_verified'] and receipt['paired_bootstrap_draws_verified']
    assert receipt['predictions_per_method'] == receipt['actual_dit_events_per_method'] == 2780
    assert receipt['scoring_records_per_method'] == 2732
    for method in receipt['methods']:
        dest = (MOE if method.startswith('moe_') else LONG) / 'methods' / method
        ext = dest / 'extensions' if method.startswith('moe_') else EXT / 'methods' / method
        score = read_json(dest / 'scores/summary.json')
        assert sha(dest / 'scores/features.npz') == score['features_sha256']
        hashes(read_json(ext / 'summary.json')['artifact_sha256'], ext)
    review = read_json(root / 'reports/scientific_review.json')
    assert review['status'] == 'passed'
    hashes(review['reviewed_sources'], root / 'reports')
    return {'methods': receipt['methods'], 'scoring_records_per_method': 2732, 'all_metrics_and_scientific_review': True}


def trained_identity():
    identity = read_json(OUT / 'trained3000_identity.json')
    hashes(identity['identity_evidence'])
    assert identity['strict_two_stage_verified'] is False and len(identity['missing']) == 3
    assert identity['actual_training']['state'] == 'complete' and identity['actual_training']['step'] == 3000
    assert sha(identity['initial_checkpoint_verified']['path']) == identity['initial_checkpoint_verified']['sha256']
    survey = read_json(OUT / 'server_survey.json')
    scene_map = {r['name']: r['log_token'] for r in read_json('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')}
    cfg = read_json(LONG / 'protocol.json')
    for name in ('moe/train', 'moe/val', 'scene/train', 'scene/val', 'trained3000/schedule'):
        source = survey['datasets'][name]
        assert sha(source['path']) == source['sha256']
        logs = {scene_map[r['scene']] for r in lines(source['path'])}
        assert logs == set(source['logs']) and not logs.intersection(cfg['logs'])
    return {'verified_identity': 'existing mixed finetune 3000', 'strict_two_stage_missing_explicit': True,
            'common_logs_excluded_from_five_training_development_sources': 3}


def handoff():
    review = read_json(OUT / 'handoff_review.json')
    assert review['status'] == 'passed'
    hashes(review['artifacts'])
    assert review['all_eight_stages_covered'] and review['all_commands_and_links_reviewed']
    assert review['unresolved_required_work'] == []
    return {'review_receipt': str(OUT / 'handoff_review.json')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    checks = [('1_sources_weights', source_and_weights), ('2_merged_dataset', dataset),
              ('3_common_metrics', metrics), ('4_six_timesteps', timestep),
              ('5_environment', environment), ('6_long_comparison', lambda: comparison(LONG)),
              ('6_moe_comparison', lambda: comparison(MOE)), ('7_weight_identity_qualification', trained_identity),
              ('8_final_handoff', handoff)]
    results = {}
    for name, fn in checks:
        try:
            detail = fn()
            results[name] = {'status': 'passed', 'details': detail}
        except Exception as error:
            results[name] = {'status': 'incomplete_or_failed', 'error': repr(error)}
        print('GOAL_EVIDENCE_CHECK', name, results[name]['status'], flush=True)
    passed = all(r['status'] == 'passed' for r in results.values())
    save_json(OUT / 'whole_goal_audit.json', {'status': 'passed' if passed else 'incomplete',
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'code_sha256': sha(__file__),
        'scope': 'Eight-stage objective; see requirement-level coverage in 全目标验收清单_20261205.md',
        'checks': results})
    if not passed and not args.allow_incomplete:
        raise RuntimeError('Whole-goal evidence is incomplete; inspect whole_goal_audit.json')


if __name__ == '__main__':
    main()
