"""Validate this research delivery, without asserting unperformed model experiments."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    documents = [ROOT/'场景专家调研.md', ROOT/'下一轮协议.md',
                 ROOT/'data/数据审计.md', ROOT/'data/基线描述.md',
                 *sorted((ROOT/'literature').glob('*.md'))]
    assert len(documents) == 7
    for document in documents:
        assert document.is_file() and document.stat().st_size > 100
        for link in re.findall(r'\]\(([^)]+)\)', document.read_text()):
            if link.startswith(('https:', 'http:', 'mailto:', '#')):
                continue
            assert (document.parent/link.split('#')[0]).exists(), (document, link)
    for path in ROOT.rglob('*.json'):
        json.loads(path.read_text())
    for path in (ROOT/'code').glob('*.py'):
        ast.parse(path.read_text())
    with (ROOT/'data/published_scene_labels.csv').open(encoding='utf-8-sig') as handle:
        scenes = list(csv.DictReader(handle))
    with (ROOT/'data/scene_catalogue.csv').open(encoding='utf-8-sig') as handle:
        planned = list(csv.DictReader(handle))
    with (ROOT/'data/pair_catalogue.jsonl').open() as handle:
        pairs = [json.loads(line) for line in handle]
    assert len(planned) == len({r['scene'] for r in planned}) == 100
    assert len(scenes) == len({r['scene'] for r in scenes}) == 51
    assert len({r['log_token'] for r in scenes}) == 25
    assert len(pairs) == len({(r['dataset'],r['exposure_id']) for r in pairs}) == 19873
    assert len({r['sample_data_token'] for r in pairs}) == 19794
    assert sum(r['rigid_multiobject'] and not r['prior_flagged_instances'] for r in pairs) == 18392
    assert len({r['scene'] for r in pairs if r['rigid_multiobject'] and not r['prior_flagged_instances']}) == 50
    labels = {r['scene']:r['candidate_group'] for r in scenes}
    assert all(r['candidate_group'] == labels[r['scene']] for r in pairs)
    source_index = json.loads((ROOT/'evidence/grouping_sources.json').read_text())
    assert all(digest(ROOT/'evidence'/r['file']) == r['sha256'] for r in source_index['files'])
    baseline = json.loads((ROOT/'data/baseline_receipt.json').read_text())
    assert all(digest(Path(path)) == sha for path,sha in baseline['source_sha256'].items())
    requirement_evidence = {
        'scene_specific_training_and_global_routing_question': ['场景专家调研.md','下一轮协议.md'],
        'actual_100_scene_plan_and_published_pool': ['data/inventory.json','data/scene_catalogue.csv'],
        'sourced_scene_classification_with_unknowns': ['data/published_scene_labels.csv','data/light_review_labels.json'],
        'alternative_literature_classification_standards': ['literature/grouping.md','literature/sr.md'],
        'sr_and_restoration_official_code_review': ['literature/sr.md','evidence/sr/audit.json'],
        'harmonization_official_code_review': ['literature/harmonization.md','evidence/harmonization/sources.json'],
        'expert_count_and_minimal_comparisons': ['下一轮协议.md'],
        'independent_log_and_quality_constraints': ['data/log_groups.csv','data/prior_exclusion_candidates.csv','data/数据审计.md'],
        'single_step_and_budget_attribution': ['下一轮协议.md'],
        'historical_baseline_descriptive_scope': ['data/baseline_receipt.json','data/基线描述.md'],
    }
    assert all((ROOT/path).exists() for paths in requirement_evidence.values() for path in paths)
    result = dict(status='passed', date_utc='2026-12-03',
                  scope='Research deliverable consistency and provenance checks; not model inference or full image-quality certification',
                  requirement_evidence=requirement_evidence,
                  document_sha256={str(p.relative_to(ROOT)):digest(p) for p in documents},
                  counts=dict(planned_scenes=100,published_scenes=51,logs=25,pairs=19873,candidate_pairs=18392),
                  source_readme_note='Upstream snapshots preserve relative links and unfinished instructions; they are not local install guides.',
                  not_performed=['Learned feature extraction or final clustering','New expert or router training',
                                 'New model quality comparison','Full decoding and rehashing of all pair images'])
    (ROOT/'验收.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status':'passed','documents':len(documents),'requirements':len(requirement_evidence)},ensure_ascii=False))


if __name__ == '__main__':
    main()
