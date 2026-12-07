"""Read-only inventory of current multi-object releases and scene conditions.

Writes only dh_scene_research/data. No model, GPU, package installation or
modification of dataset files. Weather absence remains unknown. Scene-level
light labels are explicitly sourced to a one-frame-per-scene AI visual review.
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2')
OUT = ROOT / 'dh_scene_research/data'
NUSC = Path('/mnt/public_data/nuScenes/v1.0-trainval')


def jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def readcsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def savejson(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def savecsv(name, records):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def counts(records, scene_table):
    scenes = {r['scene'] for r in records}
    return dict(pairs=len(records), exposures=len({r['sample_data_token'] for r in records}),
                scenes=len(scenes), logs=len({scene_table[s]['log_token'] for s in scenes}),
                edited_pairs=sum(bool(r['edited']) for r in records),
                edited_exposures=len({r['sample_data_token'] for r in records if r['edited']}),
                scene_names=sorted(scenes),
                log_tokens=sorted({scene_table[s]['log_token'] for s in scenes}))


def main():
    OUT.mkdir(exist_ok=True)
    scene_path, log_path = NUSC / 'scene.json', NUSC / 'log.json'
    scenes = {r['name']: r for r in json.loads(scene_path.read_text())}
    logs = {r['token']: r for r in json.loads(log_path.read_text())}
    source_paths = [scene_path, log_path, Path(__file__)]
    reviews = {r['scene']: r for r in json.loads((OUT / 'light_review_labels.json').read_text())}
    source_paths.append(OUT / 'light_review_labels.json')
    bad_path = ROOT / 'dh_moe/audit/semantic_decisions.json'
    bad_assets = json.loads(bad_path.read_text())['excluded']
    source_paths.append(bad_path)
    exclusions_path = ROOT/'dh_moe/audit/exclusions.json'
    prior_exclusions = {r['record']['exposure_id']:r['record'] for r in json.loads(exclusions_path.read_text())}
    source_paths.append(exclusions_path)
    batches, plans, by_scene, group_counts = {}, {}, defaultdict(list), Counter()
    original_records, rigid_ids = [], set()
    source_receipts = {}
    planned_scenes = []
    for name in ('new', 'next50'):
        base = (ROOT / 'dataset' / name / 'current').resolve(strict=True)
        exposure_path, group_path = base / 'metadata/exposures.jsonl', base / 'metadata/groups.jsonl'
        plan_path = ROOT / 'dataset' / name / 'indexes/scenes.csv'
        source_paths += [exposure_path, group_path, plan_path]
        rows, groups, plan = jsonl(exposure_path), jsonl(group_path), readcsv(plan_path)
        assert len({r['exposure_id'] for r in rows}) == len(rows)
        assert {v['exposure_id'] for g in groups for v in g['views']} == {r['exposure_id'] for r in rows}
        for group in groups:
            group_counts[group['scene']] += 1
            if len(group['members']) >= 2 and all(m['kind'] == 'rigid' for m in group['members'].values()):
                rigid_ids.update((name, v['exposure_id']) for v in group['views'])
        for r in rows:
            r = dict(r, batch=name, version=base.name, root=str(base))
            by_scene[r['scene']].append(r)
            original_records.append(r)
        batches[name] = rows
        plans[name] = plan
        present = {r['scene'] for r in rows}
        source_receipts[name] = dict(resolved_version=str(base), groups=len(groups),
                                    planned_scenes=len(plan),
                                    group_member_count=dict(sorted(Counter(str(len(g['members'])) for g in groups).items())),
                                    rigid_multiobject_groups=sum(len(g['members'])>=2 and all(m['kind']=='rigid' for m in g['members'].values()) for g in groups),
                                    visible_multiobject_groups=sum(g['visibility']['multi_object'] is True for g in groups),
                                    groups_with_same_camera_multiobject=sum(bool(g['visibility']['multi_object_cameras']) for g in groups),
                                    supervision_primary=dict(Counter(g['supervision']['primary'] for g in groups)),
                                    group_member_kinds=dict(Counter(m['kind'] for g in groups for m in g['members'].values())),
                                    **counts(rows, scenes))
        if name == 'new':
            frames_path=ROOT/'dataset/new/indexes/frames.jsonl'
            source_paths.append(frames_path)
            frame_rows=jsonl(frames_path)
            fresh_ids={r['group_id'] for r in frame_rows}
            assert fresh_ids <= {g['group_id'] for g in groups}
            source_receipts[name]['fresh_groups']=len(fresh_ids)
            source_receipts[name]['retained_historical_groups']=len(groups)-len(fresh_ids)
        for p in plan:
            key = 'capture_stages' if name == 'new' else 'dispositions_json'
            planned_scenes.append(dict(batch=name, scene=p['scene'], has_current_output=p['scene'] in present,
                                      dispositions=json.loads(p[key])))
    assert len({r['scene'] for r in planned_scenes}) == len(planned_scenes) == 100
    assert set(reviews) == set(by_scene)
    for scene, review in reviews.items():
        assert review['reviewed_input_sha256'] == sha(review['input'])
        assert review['scope'] == 'one CAM_FRONT input at median retained timestamp; AI non-blind inspection'
        assert review['light_label'] in ('daylight', 'night')

    # Preserve prior roles as provenance, not an automatically adopted split.
    prior_roles, prior_logs, prior_sources = defaultdict(list), defaultdict(set), {}
    for project in ('dh_moe', 'dh_tau'):
        for split in ('train', 'val', 'test'):
            path = ROOT / project / 'audit' / f'{split}.jsonl'
            if not path.exists():
                continue
            source_paths.append(path)
            rs = jsonl(path)
            names = {r['scene'] for r in rs}
            key = f'{project}/{split}'
            prior_sources[key] = dict(path=str(path), rows=len(rs), scenes=sorted(names))
            prior_logs[key] = {scenes[s]['log_token'] for s in names}
            for s in names:
                prior_roles[s].append(key)
    for filename in ('A_all', 'next50_all', 'longseq_all'):
        path = ROOT / 'dh_quality_shift/manifests' / f'{filename}.jsonl'
        source_paths.append(path)
        rs = jsonl(path)
        names = {r['scene'] for r in rs}
        key = f'dh_quality_shift/{filename}'
        prior_sources[key] = dict(path=str(path), rows=len(rs), scenes=sorted(names),
                                  meaning='frozen model evaluation / result exposure, not adapter training')
        prior_logs[key] = {scenes[s]['log_token'] for s in names}
        for s in names:
            prior_roles[s].append(key)

    catalogue = []
    for p in sorted(planned_scenes, key=lambda x: x['scene']):
        name = p['scene']
        meta = scenes[name]
        log = logs[meta['log_token']]
        desc = meta['description']
        rs = by_scene[name]
        night_explicit = bool(re.search(r'\bnight\b', desc, re.I))
        rain_explicit = bool(re.search(r'\brain\b|\brainy\b|\braining\b', desc, re.I))
        # After-rain explicitly differs from current rain; current 100 do not contain it.
        rain_label = 'after_rain' if re.search(r'after rain', desc, re.I) else 'rain_mentioned' if rain_explicit else 'unknown'
        review = reviews.get(name)
        light = review['light_label'] if review else ('night' if night_explicit else 'unknown')
        group = ('night_rain' if light == 'night' and rain_label == 'rain_mentioned' else
                 'daylight_rain' if light == 'daylight' and rain_label == 'rain_mentioned' else
                 'daylight_rain_unconfirmed' if light == 'daylight' else 'unclassified')
        stat = counts(rs, scenes)
        bad_rows = [r for r in rs if set(r['instance_tokens']) & set(bad_assets)]
        rigid = [r for r in rs if (r['batch'], r['exposure_id']) in rigid_ids]
        catalogue.append(dict(
            batch=p['batch'], scene=name, has_current_output=p['has_current_output'],
            version=source_receipts[p['batch']]['resolved_version'],
            log_token=meta['log_token'], location=log['location'], logfile=log['logfile'],
            date_captured=log['date_captured'], description=desc,
            light_label=light, light_evidence=('AI representative-image review + capture time' if review else
                'explicit scene description' if night_explicit else 'unlabelled'),
            light_confidence=('high for reviewed frame; provisional across scene' if review else
                'explicit metadata' if night_explicit else 'unknown'),
            rain_label=rain_label, rain_evidence=('explicit scene description' if rain_explicit else 'not stated'),
            weather_confidence=('metadata-positive; no absence inference' if rain_explicit else 'unknown'),
            candidate_group=group, pairs=stat['pairs'], exposures=stat['exposures'],
            edited_pairs=stat['edited_pairs'], edited_exposures=stat['edited_exposures'], groups=group_counts[name],
            rigid_multiobject_pairs=len(rigid),
            prior_flagged_asset_pairs=len(bad_rows),
            official_release_splits=';'.join(sorted({r['split'] for r in rs})),
            prior_scene_roles=';'.join(prior_roles[name]),
            prior_log_roles=';'.join(k for k, ls in prior_logs.items() if meta['log_token'] in ls),
            representative_pair=(review['pair_id'] if review else ''),
            representative_input=(review['input'] if review else ''),
            visual_sheet=(review['sheet'] if review else ''),
            dispositions=json.dumps(p['dispositions'], ensure_ascii=False, sort_keys=True)))
    current = [r for r in catalogue if r['has_current_output']]
    current_index = {r['scene']: r for r in current}
    group_stats = {}
    for label in sorted({r['candidate_group'] for r in current}):
        rs = [r for r in original_records if current_index[r['scene']]['candidate_group'] == label]
        group_stats[label] = counts(rs, scenes)
        group_stats[label]['scene_locations'] = dict(Counter(current_index[s]['location'] for s in group_stats[label]['scene_names']))
    new_logs, next_logs = map(lambda name: set(source_receipts[name]['log_tokens']), ('new', 'next50'))
    new_scene, next_scene = map(lambda name: set(source_receipts[name]['scene_names']), ('new', 'next50'))
    new_tokens, next_tokens = map(lambda name: {r['sample_data_token'] for r in batches[name]}, ('new', 'next50'))
    missing = [r for r in catalogue if not r['has_current_output']]
    all_stats = counts(original_records, scenes)
    physical_conflicts = defaultdict(set)
    for r in original_records:
        physical_conflicts[r['sample_data_token']].add(r['files']['gt']['sha256'])
    gt_conflicts = {k: sorted(v) for k, v in physical_conflicts.items() if len(v) > 1}
    assert not gt_conflicts
    path_checks = Counter()
    for r in original_records:
        for role in ('input', 'target', 'gt', 'mask'):
            path = Path(r['root']) / r['files'][role]['path']
            if not path.is_file():
                raise FileNotFoundError(path)
            path_checks[role] += 1
    raw_with_bad = [r for r in original_records if set(r['instance_tokens']) & set(bad_assets)]
    exact_prior_excluded = [r for r in original_records if r['exposure_id'] in prior_exclusions]
    exclusion_candidates=[]
    for r in raw_with_bad:
        previous=prior_exclusions.get(r['exposure_id'])
        exclusion_candidates.append(dict(batch=r['batch'],scene=r['scene'],exposure_id=r['exposure_id'],
            sample_data_token=r['sample_data_token'],camera=r['camera'],edited=r['edited'],
            flagged_instances=';'.join(sorted(set(r['instance_tokens']) & set(bad_assets))),
            exact_prior_excluded_pair=previous is not None,
            same_input_hash_as_prior=(r['files']['input']['sha256']==previous['files']['input']['sha256'] if previous else ''),
            same_gt_hash_as_prior=(r['files']['gt']['sha256']==previous['files']['gt']['sha256'] if previous else ''),
            source='dh_moe/audit/semantic_decisions.json + exclusions.json',
            action='candidate exclusion; no source mutation; final new training manifest not frozen'))
    savecsv('prior_exclusion_candidates.csv',exclusion_candidates)
    rigid_records = [r for r in original_records if (r['batch'], r['exposure_id']) in rigid_ids]
    candidate_records = [r for r in rigid_records if not set(r['instance_tokens']) & set(bad_assets)]
    old_root = (ROOT/'dataset/old/current').resolve(strict=True)
    old_path = old_root/'metadata/exposures.jsonl'
    source_paths.append(old_path)
    old_rows = jsonl(old_path)
    old_night = [r for r in old_rows if re.search(r'\bnight\b', scenes[r['scene']]['description'], re.I)]
    old_rain = [r for r in old_rows if re.search(r'\brain\b', scenes[r['scene']]['description'], re.I)
                and not re.search(r'after rain', scenes[r['scene']]['description'], re.I)]
    old_after_rain = [r for r in old_rows if re.search(r'after rain', scenes[r['scene']]['description'], re.I)]
    old_condition_scenes = []
    for s in sorted({r['scene'] for r in old_night + old_rain + old_after_rain}):
        sr = [r for r in old_rows if r['scene']==s]
        old_condition_scenes.append(dict(scene=s, log_token=scenes[s]['log_token'],
            description=scenes[s]['description'], location=logs[scenes[s]['log_token']]['location'],
            logfile=logs[scenes[s]['log_token']]['logfile'],
            pairs=len(sr), exposures=len({r['sample_data_token'] for r in sr}),
            edited_pairs=sum(r['edited'] for r in sr),
            object_count_min=min(len(r['instance_tokens']) for r in sr),
            object_count_max=max(len(r['instance_tokens']) for r in sr),
            in_new_pool=s in current_index, log_in_new_pool=scenes[s]['log_token'] in (new_logs | next_logs)))
    log_groups = []
    for token in sorted(new_logs | next_logs):
        rs = [r for r in original_records if scenes[r['scene']]['log_token']==token]
        names=sorted({r['scene'] for r in rs})
        log_groups.append(dict(log_token=token, location=logs[token]['location'], logfile=logs[token]['logfile'],
            scenes=';'.join(names), scene_count=len(names), pairs=len(rs),
            edited_pairs=sum(r['edited'] for r in rs),
            condition_labels=';'.join(sorted({current_index[s]['candidate_group'] for s in names})),
            prior_roles=';'.join(k for k, ls in prior_logs.items() if token in ls),
            next50_novel_log=token in next_logs-new_logs))
    savecsv('log_groups.csv',log_groups)
    savecsv('old_condition_candidates.csv',old_condition_scenes)
    summary = dict(
        observed_utc=datetime.now(timezone.utc).isoformat(),
        scope='Current-release metadata count and path existence; no full pixel decoding/hash verification. Light reviewed on one front input per published scene.',
        source_manifests={str(p): sha(p) for p in dict.fromkeys(source_paths)},
        releases=source_receipts, union=all_stats,
        overlaps=dict(scenes=sorted(new_scene & next_scene), physical_exposures=len(new_tokens & next_tokens),
                      logs=sorted(new_logs & next_logs), next50_novel_logs=sorted(next_logs - new_logs),
                      next50_novel_log_scenes=sorted(s for s in next_scene if scenes[s]['log_token'] not in new_logs)),
        candidate_groups=group_stats,
        planned=dict(scenes=100, logs=len({scenes[r['scene']]['log_token'] for r in catalogue}),
                     night_scenes=[r['scene'] for r in catalogue if re.search(r'\bnight\b',r['description'],re.I)],
                     rain_scenes=[r['scene'] for r in catalogue if r['rain_label']=='rain_mentioned'],
                     missing_output_scenes=len(missing), missing_by_batch=dict(Counter(r['batch'] for r in missing))),
        file_existence=dict(path_checks), same_exposure_gt_hash_conflicts=gt_conflicts,
        prior_sources=prior_sources,
        old_separate_inventory=dict(root=str(old_root), overall=counts(old_rows,scenes),
            explicit_night=counts(old_night,scenes), explicit_current_rain=counts(old_rain,scenes),
            explicit_after_rain=counts(old_after_rain,scenes),
            night_novel_logs=sorted({scenes[r['scene']]['log_token'] for r in old_night}-(new_logs|next_logs)),
            policy='Separate candidate inventory only. Not merged into new/next50 pool; not newly image- or semantic-audited.'),
        prior_semantic_flags=dict(source=str(bad_path), flagged_instance_count=len(bad_assets),
                                  current_affected=counts(raw_with_bad, scenes),
                                  exact_prior_excluded_pair_count=len(exact_prior_excluded),
                                  exact_pair_input_hash_matches=sum(r['same_input_hash_as_prior'] is True for r in exclusion_candidates),
                                  exact_pair_gt_hash_matches=sum(r['same_gt_hash_as_prior'] is True for r in exclusion_candidates),
                                  policy='Flags are inherited evidence, not newly certified exclusions; candidate-only sensitivity inventory below.'),
        rigid_multiobject_only=counts(rigid_records, scenes),
        rigid_without_prior_flagged_assets=counts(candidate_records, scenes),
        warnings=[
            '100 planned scenes are not 100 published scenes.',
            'Daylight does not imply sunny or dry. Rain-unconfirmed is not a negative weather label.',
            'Only one night scene/log; no independent train/validation/test night strata possible.',
            'All five daylight-rain logs were captured in Boston on 2018-09-18; log separation does not establish independent storm/day generalization.',
            'Next50 shares 7 of 8 capture logs with first batch; only two scenes in one novel log.',
            'All 51 scene results have appeared in dh_quality_shift frozen-model evaluation; no pristine test-set claim.',
            'Current curated releases still contain earlier flagged instance IDs; newly finalized training manifest requires reconciliation.',
        ])
    savecsv('scene_catalogue.csv', catalogue)
    savecsv('published_scene_labels.csv', current)
    savecsv('missing_scenes.csv', missing)
    savejson('scene_catalogue.json', catalogue)
    savejson('inventory.json', summary)
    minimal = [dict(dataset=r['batch'], release=r['version'], scene=r['scene'],
                    log_token=scenes[r['scene']]['log_token'], exposure_id=r['exposure_id'],
                    sample_data_token=r['sample_data_token'], camera=r['camera'],
                    edited=r['edited'], instance_tokens=r['instance_tokens'],
                    candidate_group=current_index[r['scene']]['candidate_group'],
                    rigid_multiobject=(r['batch'],r['exposure_id']) in rigid_ids,
                    prior_flagged_instances=sorted(set(r['instance_tokens']) & set(bad_assets)),
                    paths={k:str(Path(r['root'])/v['path']) for k,v in r['files'].items()})
               for r in original_records]
    with (OUT/'pair_catalogue.jsonl').open('w') as stream:
        stream.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in minimal)
    print(json.dumps({k:summary[k] for k in ('union','overlaps','candidate_groups','planned','rigid_multiobject_only','rigid_without_prior_flagged_assets')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
