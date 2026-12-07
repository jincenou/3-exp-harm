"""Freeze a validation-decided core family and run resumable formal-test stages.

No training or model selection occurs here. ``prepare`` reads only metadata,
receipts and weight/code bytes. Test pixels are first opened by the explicitly
requested ``assign`` stage, after every validation decision gate has passed.
"""
import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

from jobs import ROOT, acquire_lock, execute, save_json

LABELS = ('B0', 'G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted')
EXPERTS = ('E0', 'E1')
IMPLEMENTATION = ('model.py', 'adapters.py', 'routing.py', 'features.py',
                  'pix2pix_turbo_harmonizer.py')
METHOD_KEYS = ('config_sha256', 'checkpoint_sha256', 'bank_sha256',
               'router_sha256', 'assignments_sha256', 'mode', 'expert',
               'evaluator_sha256', 'implementation_sha256')
TEST_METHOD_KEYS = METHOD_KEYS + ('image_protocol_sha256',)
VAL_ARTIFACTS = ('audit.json', 'summary.json', 'best_expert.json',
                 'paired_summary.csv', 'paired_strata.csv',
                 'routing_pairwise_summary.csv', 'routing_pairwise_strata.csv',
                 'live_consistency.json', 'expert_group_matrix.csv')
STAGES = ('prepare', 'assign', 'evaluate', 'analyze', 'distribution', 'fvd', 'benchmark')
EXPORT_FIELDS = ('test_evaluator_path', 'test_evaluator_sha256', 'validation_evaluator_path',
    'validation_evaluator_sha256', 'image_protocol_path', 'image_protocol_sha256',
    'distribution_protocol_path', 'distribution_protocol_sha256', 'core_equivalence_path',
    'core_equivalence_sha256', 'fvd_protocol_path', 'fvd_protocol_sha256', 'fvd_ready_path', 'fvd_ready_sha256')


def verify_test_export(root, evidence, val_rows):
    """Bind the real old/new forward check and predeclared metric protocols."""
    protocol_path = root / 'configs/distribution.json'
    protocol_sha = evidence.bind(protocol_path)
    protocol = read_json(protocol_path)
    if protocol['image_export']['shape_hwc'] != [576, 1024, 3] or protocol['variants'] != [*LABELS, 'input', 'gt']:
        raise ValueError('Image-export protocol changes the frozen method family/resolution')
    evidence.bind(protocol['weights_path'], protocol['weights_sha256'])
    old_sha = evidence.sha(root / 'code/evaluate.py')
    new_sha = evidence.bind(root / 'code/evaluate_test.py')
    equivalence_path = root / 'audit/distribution_engineering/core_equivalence.json'
    evidence.bind(equivalence_path)
    equivalence = read_json(equivalence_path)
    expected = dict(status='passed', old_evaluator_sha256=old_sha, new_evaluator_sha256=new_sha,
        image_protocol_sha256=protocol_sha, metric_max_abs_difference=0.0,
        all_prediction_png_equal=True, all_image_hashes_verified=True, test_pixels_accessed=False)
    if any(equivalence.get(key) != value for key, value in expected.items()):
        raise ValueError('New test evaluator lacks real unchanged-core equivalence evidence')
    checks = equivalence['checks']
    val_ids = {row['pair_id'] for row in val_rows}
    witnesses = {(item['pair_id'], item['mode']) for item in checks}
    unique_ids = {item['pair_id'] for item in checks}
    if (len(checks) != equivalence['comparisons'] or len(witnesses) != len(checks)
            or len(unique_ids) != equivalence['samples'] or len(unique_ids) < 8
            or not unique_ids.issubset(val_ids)
            or witnesses != {(pair_id, mode) for pair_id in unique_ids for mode in ('U', 'routed')}
            or any(item['metric_max_abs_difference'] != 0 or item['prediction_png_equal'] is not True or item['dit_calls'] != 1 for item in checks)):
        raise ValueError('Equivalence witnesses do not cover identical validation-only uniform/routed forwards')
    fvd_protocol_path = root / 'configs/fvd.json'
    fvd_ready_path = root / 'audit/fvd_ready.json'
    evidence.bind(fvd_ready_path)
    fvd_ready = read_json(fvd_ready_path)
    if fvd_ready['status'] != 'passed':
        raise ValueError('The predeclared exploratory FVD detector has not been verified')
    evidence.bind(fvd_protocol_path, fvd_ready['protocol_sha256'])
    evidence.bind(fvd_ready['weights_path'], fvd_ready['weights_sha256'])
    evidence.bind(fvd_ready['clip_manifest_path'], fvd_ready['clip_manifest_sha256'])
    evidence.bind(root / 'code/fvd_metrics.py', fvd_ready['implementation_sha256'])
    return dict(test_evaluator_path=str(root / 'code/evaluate_test.py'), test_evaluator_sha256=new_sha,
        validation_evaluator_path=str(root / 'code/evaluate.py'), validation_evaluator_sha256=old_sha,
        image_protocol_path=str(protocol_path), image_protocol_sha256=protocol_sha,
        distribution_protocol_path=str(protocol_path), distribution_protocol_sha256=protocol_sha,
        core_equivalence_path=str(equivalence_path), core_equivalence_sha256=evidence.sha(equivalence_path),
        fvd_protocol_path=str(fvd_protocol_path), fvd_protocol_sha256=evidence.sha(fvd_protocol_path),
        fvd_ready_path=str(fvd_ready_path), fvd_ready_sha256=evidence.sha(fvd_ready_path))


def image_space(root, plan):
    """Budget raw RGB plus PNG overhead once per prediction/shared reference."""
    image_root = root / 'visuals/test'
    variants = (*LABELS, 'input', 'gt')
    existing = sum(sum(path.stat().st_size for path in (image_root / label).glob('*.png')) for label in variants)
    total_bound = math.ceil(plan['test_pairs'] * len(variants) * 576 * 1024 * 3 * 1.02)
    reserve = 5 * 1024 ** 3
    needed = max(total_bound - existing, 0) + reserve
    free = shutil.disk_usage(root).free
    if free < needed:
        raise RuntimeError(f'Insufficient disk for complete shared PNG export: need {needed} free bytes, have {free}')
    return dict(free_bytes=free, required_remaining_bytes=needed, raw_png_bound_bytes=total_bound,
                shared_input_gt=True, reserved_metric_bytes=reserve)


def read_json(path):
    return json.loads(Path(path).read_text())


def rows(path):
    result = list(map(json.loads, Path(path).read_text().splitlines()))
    if not result or len({row['pair_id'] for row in result}) != len(result):
        raise ValueError(f'Empty or duplicate manifest/assignment: {path}')
    return result


class Evidence:
    """Stream large weights; reuse a digest only while inode/stat are unchanged."""
    def __init__(self):
        self.cache = {}
        self.sources = {}

    def sha(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        previous = self.cache.get(str(path))
        if previous and previous[0] == identity:
            return previous[1]
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        after = path.stat()
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != identity:
            raise ValueError(f'Source changed while hashing: {path}')
        self.cache[str(path)] = identity, digest
        return digest

    def bind(self, path, expected=None):
        path = str(Path(path).resolve())
        digest = self.sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Source SHA mismatch: {path}')
        self.sources[path] = digest
        return digest


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Frozen artifact differs; preserve evidence and resolve provenance: {path}')
    else:
        save_json(path, value)


def validate_decision(decision, expected_sources, summary, policy):
    """The experiment owner writes this *after* interpreting actual validation."""
    if decision.get('status') != 'decided' or decision.get('method_family') != 'core7':
        raise ValueError('A real validation decision for core7 is required')
    if decision.get('methods') != list(LABELS) or decision.get('test_used_for_selection') is not False:
        raise ValueError('Decision changes the core family or uses test selection')
    if not isinstance(decision.get('conclusion'), str) or not decision['conclusion'].strip():
        raise ValueError('Decision must state the actual validation conclusion')
    supplied = decision.get('sources_sha256', {})
    if any(supplied.get(path) != digest for path, digest in expected_sources.items()):
        raise ValueError('Decision is not bound to the current full validation evidence/policy')
    required, complete = decision.get('confirmation_required'), decision.get('confirmation_completed')
    if not isinstance(required, bool) or not isinstance(complete, bool):
        raise ValueError('Confirmation status must be explicit booleans')
    if required:
        if not complete:
            raise ValueError('Predeclared positive-result confirmation controls remain incomplete')
        raise ValueError('Confirmed controls require an expanded evaluated method family; core7 cannot omit them')
    if complete:
        raise ValueError('Controls not required must not be represented as completed')
    values = summary['summary']
    baseline = values['G_continue']['metrics']['lpips']['scene_equal']
    routed = values['routed']['metrics']['lpips']['scene_equal']
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (baseline, routed)):
        raise ValueError('Validation LPIPS is missing/nonfinite')
    gain = (baseline - routed) / baseline
    if gain >= policy['confirmation']['relative_lpips_threshold']:
        if decision.get('positive_claim') is not False or not str(decision.get('nonconfirmation_reason', '')).strip():
            raise ValueError('At least 1% gain requires confirmation or an explicit unsupported-positive conclusion with log/ROI evidence')
    elif decision.get('positive_claim') is not False:
        raise ValueError('The predeclared practical-gain threshold has not been met')
    return gain


def verify_training(root, evidence, config_sha, train_sha, val_sha, feature_ready_sha):
    plan_path = root / 'runs/specialization_plan.json'
    evidence.bind(plan_path)
    plan = read_json(plan_path)
    passes = plan['target_passes']
    common = evidence.bind(root / 'runs/G/final.pt')
    feature = read_json(root / 'audit/features_ready.json')
    expected = dict(config_sha256=config_sha, policy_sha256=evidence.sha(root / 'configs/decisions.json'),
                    common_sha256=common, features_ready_sha256=feature_ready_sha,
                    train_assignments_sha256=feature['train_assignments_sha256'],
                    val_assignments_sha256=feature['val_assignments_sha256'], k=2)
    if plan['identity'] != expected or passes not in (2, 4, 8):
        raise ValueError('Training plan is not the frozen core specialization experiment')
    budget_path = root / 'audit' / f'budget_{passes:02d}.json'
    evidence.bind(budget_path)
    budget = read_json(budget_path)
    if budget.get('extend_both') is not False or budget.get('test_used') is not False:
        raise ValueError('Specialization budget is not at its validation-selected stopping boundary')
    ledgers = {'G': root / 'data/ledger_common.jsonl',
               'G_continue': root / 'data' / f'ledger_uniform_{passes:02d}.jsonl',
               'E0': root / 'data' / f'ledger_bank_0_{passes:02d}.jsonl',
               'E1': root / 'data' / f'ledger_bank_1_{passes:02d}.jsonl'}
    audits = {}
    for name, ledger in ledgers.items():
        audit_path = root / 'audit' / f'train_{name}.json'
        evidence.bind(audit_path)
        audit = read_json(audit_path)
        if audit.get('status') != 'passed' or audit.get('engineering_only') is not False:
            raise ValueError(f'Formal training audit missing: {name}')
        if any(audit.get(key) is not True for key in ('logical_ledger_exact', 'optimizer_complete', 'validation_coverage_verified')):
            raise ValueError(f'Incomplete training accounting: {name}')
        identity = audit['identity']
        if identity['config_sha256'] != config_sha or identity['manifest_sha256'] != train_sha or identity['validation_manifest_sha256'] != val_sha:
            raise ValueError(f'Training input/config identity mismatch: {name}')
        if name != 'G' and identity['init_sha256'] != common:
            raise ValueError('Specialists/uniform branch did not share the common initialization')
        evidence.bind(ledger, identity['ledger_sha256'])
        evidence.bind(root / 'runs' / name / 'final.pt', audit['final_checkpoint_sha256'])
        audits[name] = audit
    def signatures(path):
        return [(r['global_position'], r['pair_id'], r['weight'], r['epoch'])
                for r in map(json.loads, path.read_text().splitlines())]
    if sorted(signatures(ledgers['E0']) + signatures(ledgers['E1'])) != signatures(ledgers['G_continue']):
        raise ValueError('Expert bank is not an exact partition of the uniform sample/weight ledger')
    if audits['E0']['samples'] + audits['E1']['samples'] != audits['G_continue']['samples']:
        raise ValueError('Aggregate specialist sample budget differs from the uniform control')
    if len({audit['frozen_sha256'] for audit in audits.values()}) != 1:
        raise ValueError('The frozen Harmonizer backbone differs across training runs')
    return passes


def verify_validation(root, directory, evidence, val_rows, val_sha, config_sha, assignment_sha):
    audit, summary, best = (read_json(directory / name) for name in VAL_ARTIFACTS[:3])
    if audit.get('status') != 'passed' or summary.get('status') != 'passed' or summary.get('split') != 'val':
        raise ValueError('Complete validation analysis has not passed')
    if set(audit['methods']) != set(LABELS) or summary['measured_methods'] != list(LABELS):
        raise ValueError('Validation must actually measure all seven core branches')
    if audit['manifest_sha256'] != val_sha or summary['manifest_sha256'] != val_sha:
        raise ValueError('Validation does not cover the frozen complete manifest')
    if summary['assignments_sha256'] != assignment_sha:
        raise ValueError('Validation grouping changed')
    consistency = read_json(directory / 'live_consistency.json')
    tolerances = {'lpips': 1e-5, 'psnr': 1e-4, 'ssim': 1e-5,
                  'asset_lpips': 1e-5, 'asset_psnr': 1e-4, 'asset_ssim': 1e-5}
    if consistency.get('status') != 'passed' or consistency.get('violations') != [] or consistency.get('absolute_tolerance') != tolerances:
        raise ValueError('Live routing versus independent experts did not pass fixed numeric tolerances')
    if set(consistency['max_metric_difference']) != {'routed', 'permuted'}:
        raise ValueError('Both actual routing branches need numerical verification')
    if summary.get('live_vs_derived_max_metric_difference') != consistency['max_metric_difference'] or summary.get('live_derived_absolute_tolerance') != tolerances:
        raise ValueError('Summary does not match the live routing consistency evidence')
    if any(value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > tolerances[metric])
           for values in consistency['max_metric_difference'].values() for metric, value in values.items()):
        raise ValueError('Reported live routing differences exceed fixed numeric tolerances')
    evidence.bind(root / 'code/analyze.py', audit['analysis_sha256'])
    if summary['analysis_code_sha256'] != audit['analysis_sha256']:
        raise ValueError('Summary and audit use different analysis code')
    data_sha = evidence.sha(root / 'audit/data_receipt.json')
    if audit['source_data_receipt_sha256'] != data_sha or summary['data_receipt_sha256'] != data_sha:
        raise ValueError('Validation data audit source changed')
    implementation = {name: evidence.sha(root / 'code' / name) for name in IMPLEMENTATION}
    bank = [evidence.sha(root / 'runs' / name / 'final.pt') for name in EXPERTS]
    metadata = read_json(root / 'audit/features_ready.json')['router_metadata_path']
    expected_ids = {row['pair_id'] for row in val_rows}
    for label in LABELS:
        method = audit['methods'][label]
        identity = method['identity']
        if method['status'] != 'passed' or method['pairs'] != len(val_rows):
            raise ValueError(f'Incomplete full validation method: {label}')
        if identity['label'] != label or identity['split'] != 'val' or identity['limit']:
            raise ValueError('Validation method scope differs')
        expected_checkpoint = evidence.sha(root / 'runs' / label / 'final.pt') if label in ('G_continue', *EXPERTS) else None
        expected_mode = label if label in ('mean', 'routed', 'permuted') else 'single'
        expected_bank = bank if label in ('mean', 'routed', 'permuted') else None
        expected_router = evidence.sha(metadata) if label in ('routed', 'permuted') else None
        expected_identity = dict(config_sha256=config_sha, checkpoint_sha256=expected_checkpoint,
            bank_sha256=expected_bank, router_sha256=expected_router, assignments_sha256=assignment_sha,
            mode=expected_mode, expert=0, evaluator_sha256=evidence.sha(root / 'code/evaluate.py'),
            implementation_sha256=implementation)
        if {key: identity[key] for key in METHOD_KEYS} != expected_identity:
            raise ValueError(f'Validation method/model implementation changed: {label}')
        observed_ids = set()
        for source, digest in method['source_sha256'].items():
            if evidence.sha(source) != digest:
                raise ValueError(f'Validation evidence changed: {source}')
            if Path(source).parent.name == 'records':
                record = read_json(source)
                if record['pair_id'] != Path(source).stem or record['pair_id'] in observed_ids:
                    raise ValueError('Duplicate/misnamed validation record')
                observed_ids.add(record['pair_id'])
        if observed_ids != expected_ids:
            raise ValueError(f'Validation record identities do not cover the complete set: {label}')
    scores = {name: summary['summary'][name]['metrics']['lpips']['scene_equal'] for name in EXPERTS}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in scores.values()):
        raise ValueError('Invalid validation expert scores')
    chosen = min(scores, key=lambda name: (scores[name], name))
    if best['best_expert'] != chosen or best['scores'] != scores or best['expert_order'] != list(EXPERTS):
        raise ValueError('Fixed expert is not the validation scene-equal LPIPS choice')
    if best['validation_manifest_sha256'] != val_sha or best['assignments_sha256'] != assignment_sha:
        raise ValueError('Fixed-expert selection uses different validation data/grouping')
    if best['checkpoint_sha256'] != dict(zip(EXPERTS, bank)) or summary['fixed_best_expert'] != best:
        raise ValueError('Fixed-expert selection refers to different checkpoints')
    return audit, summary, best


def prepare(root, directory, confirmation, output, shards):
    evidence = Evidence()
    for name in (*IMPLEMENTATION, 'evaluate.py', 'analyze.py', 'assign.py', 'benchmark.py', 'jobs.py', 'finalize.py'):
        evidence.bind(root / 'code' / name)
    evidence.bind(root / 'run.sh')
    evidence.bind(root / 'configs/decisions.json')
    config_sha = evidence.bind(root / 'configs/base.json')
    config = read_json(root / 'configs/base.json')
    evidence.bind(config['checkpoint'], config['checkpoint_sha256'])
    if config['history_frames'] != 0 or config['diffusion_forward_calls'] != 1:
        raise ValueError('This method family is single-frame, single-step Harmonizer')
    evidence.bind(root / 'audit/data_receipt.json')
    data = read_json(root / 'audit/data_receipt.json')
    if data['status'] != 'passed':
        raise ValueError('Data audit did not pass')
    manifests = {split: root / 'data' / (split + '.jsonl') for split in ('train', 'val', 'test')}
    digests = {split: evidence.bind(path, data['manifests'][split]['sha256']) for split, path in manifests.items()}
    val_rows = rows(manifests['val'])
    test_rows = rows(manifests['test'])  # Metadata only: never open input/gt/mask here.
    if any(row['split'] != 'test' for row in test_rows):
        raise ValueError('Test manifest contains other splits')
    ready_path = root / 'audit/features_ready.json'
    ready_sha = evidence.bind(ready_path)
    ready = read_json(ready_path)
    if ready['status'] != 'passed' or ready['k'] != 2 or ready['backend'] != 'daclip' or ready['test_used_for_selection'] is not False:
        raise ValueError('The selected canonical two-condition router is not ready')
    for name in ('router_metadata', 'router_npz', 'train_assignments', 'val_assignments'):
        evidence.bind(ready[name + '_path'], ready[name + '_sha256'])
    for item in ready['evidence'].values():
        evidence.bind(item['path'], item['sha256'])
    metadata = read_json(ready['router_metadata_path'])
    checkpoint_hashes = {item['weight_sha256'] for item in metadata['source_receipts']}
    if len(checkpoint_hashes) != 1:
        raise ValueError('Router source features do not share a unique DA-CLIP checkpoint')
    evidence.bind(root / 'models/daclip_ViT-B-32.pt', checkpoint_hashes.pop())
    source_path = root / 'audit/features_source.json'
    evidence.bind(source_path)
    for item in read_json(source_path)['files']:
        evidence.bind(root / item['path'], item['sha256'])
    passes = verify_training(root, evidence, config_sha, digests['train'], digests['val'], ready_sha)
    decision_sources = {str((directory / name).resolve()): evidence.bind(directory / name) for name in VAL_ARTIFACTS}
    decision_sources[str((root / 'configs/decisions.json').resolve())] = evidence.sha(root / 'configs/decisions.json')
    audit, summary, best = verify_validation(root, directory, evidence, val_rows, digests['val'], config_sha, ready['val_assignments_sha256'])
    export_contract = verify_test_export(root, evidence, val_rows)
    evidence.bind(confirmation)
    decision = read_json(confirmation)
    gain = validate_decision(decision, decision_sources, summary, read_json(root / 'configs/decisions.json'))
    for path, digest in decision['sources_sha256'].items():
        evidence.bind(path, digest)
    benchmark_labels = ['B0', 'G_continue', best['best_expert'], 'mean', 'routed']
    plan = dict(schema=1, status='validation_frozen', method_family='core7', methods=list(LABELS),
        benchmark_labels=benchmark_labels, benchmark_rounds=len(benchmark_labels), benchmark_warmup=3,
        benchmark_maximum_inputs=20, test_shards=shards, test_pairs=len(test_rows), specialization_passes=passes,
        test_manifest_path=str(manifests['test']), test_manifest_sha256=digests['test'],
        validation_manifest_path=str(manifests['val']), validation_manifest_sha256=digests['val'],
        validation_analysis=str(directory), decision_path=str(confirmation), decision_sha256=evidence.sha(confirmation),
        best_expert=best['best_expert'], val_selection_path=str(directory / 'best_expert.json'),
        val_relative_lpips_gain=gain, ready_path=str(ready_path),
        router_metadata_path=ready['router_metadata_path'], router_metadata_sha256=ready['router_metadata_sha256'],
        router_npz_path=ready['router_npz_path'], router_npz_sha256=ready['router_npz_sha256'],
        source_sha256=evidence.sources, **export_contract)
    immutable(output / 'plan.json', plan)
    gate = dict(status='passed', operation='validation_frozen_test_assignment_authorization',
        method_family_locked=True, method_family='core7', methods=list(LABELS),
        test_manifest_sha256=digests['test'], router_metadata_sha256=ready['router_metadata_sha256'],
        router_npz_sha256=ready['router_npz_sha256'], plan_sha256=evidence.sha(output / 'plan.json'),
        validation_decision_sha256=evidence.sha(confirmation), test_metrics_used=False)
    immutable(output / 'test_gate.json', gate)
    return plan, audit, evidence


def validate_assignment(plan, output, evidence):
    destination = output / 'test_assignments.jsonl'
    receipt = read_json(destination.with_suffix('.receipt.json'))
    expected = dict(status='passed', operation='frozen_input_assignment_only', fit_performed=False,
        k_selection_performed=False, batch_size=1, rows=plan['test_pairs'],
        manifest_sha256=plan['test_manifest_sha256'], ready_sha256=evidence.sha(plan['ready_path']),
        router_metadata_sha256=plan['router_metadata_sha256'], router_npz_sha256=plan['router_npz_sha256'],
        output_sha256=evidence.sha(destination), test_lock_sha256=evidence.sha(output / 'test_gate.json'))
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Test assignment receipt does not match the frozen authorization')
    root = Path(plan['ready_path']).parent.parent
    for key, path in (('code_sha256', root / 'code/assign.py'), ('routing_code_sha256', root / 'code/routing.py'),
                      ('features_code_sha256', root / 'code/features.py'), ('weights_sha256', root / 'models/daclip_ViT-B-32.pt')):
        if receipt.get(key) != evidence.sha(path):
            raise ValueError('Assignment implementation/weight identity changed')
    assignment_rows = list(map(json.loads, destination.read_text().splitlines()))
    actual = {row['pair_id']: row for row in assignment_rows}
    if len(assignment_rows) != plan['test_pairs'] or len(actual) != len(assignment_rows):
        raise ValueError('Test assignments have duplicate IDs or an incorrect row count')
    expected_rows = rows(plan['test_manifest_path'])
    if set(actual) != {row['pair_id'] for row in expected_rows}:
        raise ValueError('Test assignments lack exact full ID coverage')
    for row in expected_rows:
        item = actual[row['pair_id']]
        if type(item['group']) is not int or item['group'] not in (0, 1):
            raise ValueError('Test assignment is outside the frozen group set')
        if any(item.get(key) != row.get(key) for key in ('pair_id', 'scene', 'log', 'camera', 'split')):
            raise ValueError('Test assignment metadata differs from the frozen manifest')
    return destination


def freeze_family(plan, audit, output, assignments, evidence):
    methods = {label: {key: audit['methods'][label]['identity'][key] for key in METHOD_KEYS} for label in LABELS}
    for method in methods.values():
        method['assignments_sha256'] = evidence.sha(assignments)
        method['evaluator_sha256'] = plan['test_evaluator_sha256']
        method['image_protocol_sha256'] = plan['image_protocol_sha256']
    family = dict(schema=1, status='passed', method_family_locked=True, method_family='core7',
        test_manifest_sha256=plan['test_manifest_sha256'], validation_manifest_sha256=plan['validation_manifest_sha256'],
        methods=methods, fixed_best_expert=plan['best_expert'], val_selection_path=plan['val_selection_path'],
        val_selection_sha256=evidence.sha(plan['val_selection_path']), plan_sha256=evidence.sha(output / 'plan.json'),
        decision_sha256=plan['decision_sha256'], assignments_path=str(assignments),
        assignments_receipt_sha256=evidence.sha(assignments.with_suffix('.receipt.json')),
        test_used_for_selection=False, benchmark_labels=plan['benchmark_labels'],
        **{key: plan[key] for key in EXPORT_FIELDS})
    immutable(output / 'family.json', family)
    return output / 'family.json'


def evaluation_arguments(root, plan, output, label, shard):
    bank = [str(root / 'runs' / name / 'final.pt') for name in EXPERTS]
    args = [plan['test_evaluator_path'], '--config', str(root / 'configs/base.json'),
        '--manifest', plan['test_manifest_path'], '--split', 'test', '--label', label,
        '--shard', str(shard), '--shards', str(plan['test_shards']),
        '--assignments', str(output / 'test_assignments.jsonl'), '--freeze', str(output / 'family.json'),
        '--image-protocol', plan['image_protocol_path']]
    if label in ('G_continue', *EXPERTS):
        args += ['--checkpoint', str(root / 'runs' / label / 'final.pt')]
    elif label in ('mean', 'routed', 'permuted'):
        args += ['--bank', *bank, '--mode', label]
        if label != 'mean':
            args += ['--router', plan['router_metadata_path']]
    return args


def completed_shard(root, plan, family, output, label, shard, evidence):
    directory = root / 'runs/evaluation/test' / label / f'shard_{shard:02d}'
    if not (directory / 'identity.json').exists():
        return False
    identity = read_json(directory / 'identity.json')
    if {key: identity[key] for key in TEST_METHOD_KEYS} != family['methods'][label]:
        raise ValueError('Existing formal-test shard belongs to another method identity')
    if any(identity[key] != value for key, value in dict(label=label, split='test', limit=0,
            shard=shard, shards=plan['test_shards'], manifest_sha256=plan['test_manifest_sha256'],
            freeze_sha256=evidence.sha(output / 'family.json')).items()):
        raise ValueError('Existing formal-test shard has a different frozen scope')
    status_path = directory / 'status.json'
    if not status_path.exists() or read_json(status_path).get('status') != 'complete':
        return False
    status = read_json(status_path)
    selected = rows(plan['test_manifest_path'])[shard::plan['test_shards']]
    if status.get('done') != len(selected) or status.get('total') != len(selected) or status.get('max_dit_calls') != 1:
        return False
    if status.get('all_images_exported') is not True or status.get('image_protocol_sha256') != plan['image_protocol_sha256']:
        return False
    canonical = {key: value for key, value in identity.items() if key != 'shard'}
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    paths = list((directory / 'records').glob('*.json'))
    if {path.stem for path in paths} != {row['pair_id'] for row in selected}:
        return False
    for path in paths:
        record = read_json(path)
        if record.get('pair_id') != path.stem or record.get('run_identity_sha256') != digest or record.get('dit_calls') != 1:
            return False
        if set(record.get('images', {})) != {'prediction', 'input', 'gt'}:
            return False
        for kind, item in record['images'].items():
            image_path = root / 'visuals/test' / (label if kind == 'prediction' else kind) / (path.stem + '.png')
            if item['path'] != str(image_path):
                raise ValueError('Exported PNG does not use the frozen/shared destination')
            if not image_path.is_file():
                return False
            if evidence.sha(image_path) != item['sha256']:
                raise ValueError('Saved test PNG checksum changed')
    return True


async def gpu_empty(device):
    async def query(*args):
        process = await asyncio.create_subprocess_exec('nvidia-smi', *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await asyncio.wait_for(process.communicate(), 20)
        if process.returncode:
            raise RuntimeError('GPU occupancy query failed: ' + stderr.decode())
        return stdout.decode().strip().splitlines()
    uuid_rows = await query('--query-gpu=uuid', '--format=csv,noheader', '--id=' + str(device))
    if len(uuid_rows) != 1:
        raise RuntimeError('Ambiguous benchmark GPU identity')
    processes = await query('--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits')
    return not any(line.split(',')[0].strip() == uuid_rows[0].strip() for line in processes)


async def orchestrate(args):
    root, directory, confirmation, output = ROOT, args.val_analysis.resolve(), args.confirmation.resolve(), args.out.resolve()
    if not output.is_relative_to(root) or not directory.is_relative_to(root) or not confirmation.is_relative_to(root):
        raise ValueError('All artifacts must remain inside dh_scene')
    with ExitStack() as stack:
        acquire_lock(root / 'runs/finalization.lock', stack)
        plan, audit, evidence = prepare(root, directory, confirmation, output, args.shards)
        def state(stage, status, **extra):
            save_json(output / 'status.json', dict(stage=stage, status=status, plan_sha256=evidence.sha(output / 'plan.json'), **extra))
        stages = STAGES if args.stage == 'all' else (args.stage,)
        stage = 'prepare'
        try:
            for stage in stages:  # Dependent phases are sequential; GPU jobs below are concurrent.
                state(stage, 'running')
                if stage == 'prepare':
                    state(stage, 'complete', test_pixels_opened=False)
                    continue
                assignment_path = output / 'test_assignments.jsonl'
                if stage == 'assign' and not assignment_path.exists():
                    await execute('test_assign', ['code/assign.py', '--manifest', plan['test_manifest_path'],
                        '--output', str(assignment_path), '--ready', plan['ready_path'],
                        '--test-lock', str(output / 'test_gate.json')], [args.gpus[0]])
                assignments = validate_assignment(plan, output, evidence)
                family_path = freeze_family(plan, audit, output, assignments, evidence)
                family = read_json(family_path)
                if stage == 'evaluate':
                    state(stage, 'running', storage=image_space(root, plan))
                    queue = asyncio.Queue()
                    for label in LABELS:
                        for shard in range(plan['test_shards']):
                            if not completed_shard(root, plan, family, output, label, shard, evidence):
                                queue.put_nowait((label, shard))
                    async def worker(device):
                        while True:
                            try:
                                label, shard = queue.get_nowait()
                            except asyncio.QueueEmpty:
                                return
                            await execute(f'test_{label}_{shard:02d}', evaluation_arguments(root, plan, output, label, shard), [device])
                            if not completed_shard(root, plan, family, output, label, shard, evidence):
                                raise RuntimeError(f'Evaluation did not complete: {label}/{shard}')
                            queue.task_done()
                    async with asyncio.TaskGroup() as group:
                        for device in args.gpus:
                            group.create_task(worker(device))
                if stage in ('analyze', 'distribution', 'fvd', 'benchmark'):
                    if not all(completed_shard(root, plan, family, output, label, shard, evidence)
                               for label in LABELS for shard in range(plan['test_shards'])):
                        raise ValueError('Complete test evaluation is required before analysis/benchmark')
                    analysis_output = root / 'reports/analysis/test/final'
                    if stage == 'analyze':
                        await execute('analyze_test', ['code/analyze.py', '--split', 'test', '--manifest', plan['test_manifest_path'],
                            '--labels', *LABELS, '--baseline', 'G_continue', '--expert-labels', *EXPERTS,
                            '--assignments', str(assignments), '--val-selection', plan['val_selection_path'],
                            '--evaluator', plan['test_evaluator_path'], '--out', str(analysis_output)], [])
                    analysis_audit = read_json(analysis_output / 'audit.json')
                    if analysis_audit.get('status') != 'passed' or analysis_audit['manifest_sha256'] != plan['test_manifest_sha256']:
                        raise ValueError('Formal-test analysis has not passed')
                    if analysis_audit.get('evaluator_sha256') != plan['test_evaluator_sha256']:
                        raise ValueError('Formal-test analysis audited another evaluator')
                if stage == 'distribution':
                    # This separate supervisor freezes metric implementation/runtime
                    # at its first execution. Image/model protocols are already locked.
                    await execute('test_distribution', [sys.executable, str(root / 'code/postprocess.py'),
                        '--family', str(family_path), '--gpus', *map(str, args.gpus)], [], container=False)
                    if read_json(root / 'reports/distribution/test/summary.json').get('status') != 'passed':
                        raise ValueError('Complete FID/KID analysis did not pass')
                if stage == 'fvd':
                    await execute('test_fvd', ['code/fvd_metrics.py', '--labels', *LABELS,
                        '--freeze', str(family_path), '--device', 'cuda'], [args.gpus[0]])
                    if read_json(root / 'reports/distribution/test/fvd.json').get('status') != 'passed':
                        raise ValueError('Exploratory FVD analysis did not pass')
                if stage == 'benchmark':
                    while not await gpu_empty(args.benchmark_gpu):
                        state(stage, 'waiting_for_exclusive_gpu', gpu=args.benchmark_gpu)
                        if not args.wait_for_benchmark_gpu:
                            raise RuntimeError('Benchmark GPU is occupied; resume benchmark later or enable --wait-for-benchmark-gpu')
                        await asyncio.sleep(30)
                    benchmark_output = root / 'reports/benchmark/final'
                    await execute('benchmark_test', ['code/benchmark.py', '--family', str(family_path),
                        '--labels', *plan['benchmark_labels'], '--identity-split', 'test',
                        '--manifest', plan['validation_manifest_path'], '--rounds', str(plan['benchmark_rounds']),
                        '--warmup', str(plan['benchmark_warmup']), '--maximum-inputs', str(plan['benchmark_maximum_inputs']),
                        '--out', str(benchmark_output)], [args.benchmark_gpu])
                    if read_json(benchmark_output / 'summary.json').get('status') != 'passed':
                        raise ValueError('Exclusive deployment benchmark did not pass')
                state(stage, 'complete')
        except BaseException as error:
            state(stage, 'failed', error=str(error), resumable=True)
            raise
        print(json.dumps(dict(status='complete', requested_stage=args.stage, output=str(output)), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-analysis', type=Path, default=ROOT / 'reports/analysis/val/final')
    parser.add_argument('--confirmation', type=Path, required=True, help='Real validation decision, not a new user-permission request')
    parser.add_argument('--stage', choices=(*STAGES, 'all'), default='prepare')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/formal_test')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--benchmark-gpu', type=int, default=0)
    parser.add_argument('--wait-for-benchmark-gpu', action='store_true')
    args = parser.parse_args()
    if args.shards != 4 or sorted(args.gpus) != list(range(8)) or args.benchmark_gpu not in args.gpus:
        raise ValueError('The frozen core test uses four shards per method and all eight distinct GPUs')
    asyncio.run(orchestrate(args))


if __name__ == '__main__':
    main()
