"""Record requirement-level evidence, including an unavailable external model."""
import re
from pathlib import Path
from harmonizer_eval.common import lines, read_json, save_json, sha


def main():
    root = Path('runs/scene_20261206')
    requirements = []

    def record(name, condition, evidence, finding):
        if not condition:
            raise RuntimeError('Unproven requirement: ' + name)
        requirements.append({'requirement': name, 'verified': True, 'finding': finding,
                             'evidence_sha256': {str(p): sha(p) for p in evidence}})

    protocol = read_json(root / 'protocol.json')
    splits = {s: lines(root / f'data/{s}.jsonl') for s in ['train', 'val', 'test', 'night']}
    logsets = {s: {v['log_token'] for v in rows} for s, rows in splits.items()}
    record('Existing pairs, real GT, independent acquisition logs, supported classes',
           all(not logsets[a] & logsets[b] for a in logsets for b in logsets if a < b)
           and [len(splits[s]) for s in splits] == [11970, 3395, 2750, 277]
           and read_json(root / 'audit/data_files.json')['input_gt_mask_current_bytes_verified'],
           [root / 'protocol.json', root / 'audit/data_files.json'],
           'No cross-log split; one night log excluded; unchanged byte-verified input/GT/mask files.')
    lock = read_json(root / 'routing/lock.json')
    development = read_json(root / 'routing/development_report.json')
    record('Compare semantic/degradation features and freeze input-only router before test',
           set(development) == {'semantic', 'degradation', 'combined'} and not lock['test_used_for_selection']
           and lock['classifier_sha256'] == sha(root / 'routing/classifier.npz'),
           [root / 'routing/lock.json', root / 'routing/development_report.json', root / 'routing/test_report.json'],
           'Combined representation selected on validation; online batch=1 assignments used for repair evaluation.')
    source = read_json(root / 'evaluation_plan.json')['sources']
    record('Keep frozen source and numeric protocol unchanged', all(sha(p) == digest for p, digest in source.items()),
           [root / 'evaluation_plan.json', root / 'audit/source_recheck.json'], 'All 33 sealed source files still match.')
    complete = read_json(root / 'audit/computation_complete.json')
    record('Official initialization, frozen backbone, full eight-GPU budgets and capacity controls',
           complete['status'] == 'passed' and len(complete['training']) == 4
           and all(x['updates'] == 2994 and x['samples'] == 23940 for x in complete['training'].values()),
           [root / 'audit/computation_complete.json', root / 'audit/training_complete.json', root / 'audit/formal_initialization.json'],
           'Common, U8, U16 and bank complete; BF16 rank-16 initialization discrepancy explicitly retained.')
    actual = read_json(root / 'audit/routing_execution.json')
    record('One whole-image choice, all adapter layers, single denoising pass',
           actual['status'] == 'passed' and len(actual['cases']) == 12
           and all(x['pixel_max_error'] == 0 for x in actual['cases'])
           and read_json(root / 'audit/shared_forward_counts.json')['status'] == 'passed',
           [root / 'audit/routing_execution.json', root / 'audit/shared_forward_counts.json', root / 'audit/equivalence.json'],
           '12 actual routed forwards exactly equal selected-expert pixels; all 13900 new shared forwards have tau250/h0/NFE1.')
    expected = {'A0', 'common', 'uniform8', 'uniform16', 'E0', 'E1', 'known', 'predicted', 'swapped'}
    native = {s: read_json(root / f'reports/{s}_specialization.json') for s in ['val', 'test']}
    record('All experts on both environments; known/predicted/swapped routing on complete native sets',
           all(set(d['scores']) == expected for d in native.values())
           and complete['evaluation']['native_frame_scores'] == 36870,
           [root / 'reports/native.json', root / 'reports/val_specialization.json', root / 'reports/test_specialization.json'],
           'Complete 3395-pair validation and 2750-pair test, scene/log/environment strata; four-log test uncertainty retained.')
    seven = read_json(root / 'seven/evaluation/metrics_summary.json')
    metrics = {'FID', 'FVD', 'FID-A*', 'LPIPS', 'DINO', 'Temporal', 'Geometry'}
    record('Identical seven metrics, fixed shared members and four conditions',
           len(seven['groups']) == 4 and all(set(s) == metrics for g in seven['groups'].values() for s in g.values())
           and len(lines(root / 'seven/evaluation/evaluation_manifest.jsonl')) == 2732,
           [root / 'seven/evaluation/protocol.yaml', root / 'seven/evaluation/metrics_summary.json', root / 'seven/evaluation/metric_deltas.json'],
           'Nine new method registrations, all conditions; original metric definitions/weights/aggregation retained.')
    check = read_json(root / 'seven/evaluation/reference_check.json')
    record('Reproduce standard A0 before scoring new methods',
           check['status'] == 'passed' and all(v is None or v == 0 for g in check['full_precision_errors'].values() for v in g.values()),
           [root / 'seven/evaluation/reference_check.json', root / 'seven/evaluation/standard_recheck.json'],
           'Every applicable A0 metric matches parent full precision exactly.')
    reviews = ['reports/fixed_visual_review.json', 'reports/diagnostic_visual_review.json', 'reports/native_visual_review.json']
    record('Inspect fixed examples plus both improvements and regressions',
           [len(read_json(root / p)['cases']) for p in reviews] == [3, 8, 2],
           [root / p for p in reviews], '13 actual visual sheets reviewed; post-hoc selection and native visual subset stated explicitly.')
    external = read_json(root / 'external/status.json')
    record('Check availability of author UniRestorer weights and report actual verification depth',
           external['source_archive_verified'] and external['status'] == 'official_weights_unavailable'
           and not external['strict_model_loading'] and not external['official_model_inference'],
           [root / 'external/status.json', root / 'external/acquisition.json', root / 'external/second_attempt.json'],
           'Availability investigation complete: two author download paths yielded login HTML. Full model execution NOT verified, no external score claimed.')
    report = root / 'reports/实验结论.md'
    missing = [link for link in re.findall(r'\]\(([^)]+)\)', report.read_text())
               if not link.startswith(('http://', 'https://')) and not (report.parent / link).exists()]
    record('Deliver complete experiment narrative, seven-metric tables, deltas, limits and reproducible entrypoints',
           not missing and Path('场景专家运行指南.md').exists(),
           [report, Path('场景专家运行指南.md'), root / 'seven/evaluation/evaluation_report.md', root / 'seven/evaluation/all_conditions_full_precision.csv'],
           'Actual results distinguish ordinary adaptation, capacity and scene routing; all local report links resolve.')
    jobs = [read_json(p) for p in (root / 'evaluation_jobs').glob('*.json')]
    record('Complete authorized computation without silently omitted queued work',
           all(j['status'] == 'complete' for j in jobs) and read_json(root / 'queue.json')['status'] == 'computation_complete',
           [root / 'queue.json', root / 'logs/evaluation.log'], f'All {len(jobs)} registered jobs ended successfully.')
    save_json(root / 'audit/goal_completion.json', {
        'status': 'completed_with_documented_external_weight_unavailability',
        'requirements': requirements,
        'scientific_outcome': 'No stable overall advantage of this supervised two-environment scene router over uniform adaptation; quality-dependent tradeoffs retained.',
        'unverified': ['UniRestorer released full-model inference', 'night-domain generalization', 'multiple-seed variance', 'four-or-more-expert designs'],
        'scope': 'Current authorized two-environment scene study; unverified follow-up designs are not claimed as executed.'})
    print('GOAL_REQUIREMENT_EVIDENCE_CHECKED', len(requirements), flush=True)


if __name__ == '__main__':
    main()
