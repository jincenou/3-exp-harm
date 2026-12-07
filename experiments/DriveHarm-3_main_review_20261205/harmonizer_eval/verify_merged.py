"""Verify the multi-object release and atomically publish its canonical entry."""
import argparse
import errno
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from .common import ROOT, Path, os, sha, lines, read_json, save_json


def references(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)
    elif isinstance(value, str) and value.startswith('metadata/'):
        assert '..' not in Path(value).parts
        yield value


def verify_and_publish(dest):
    from .merge_data import write_rows
    dest = Path(dest).resolve()
    release = read_json(dest / 'RELEASE.json')
    assert release['version'] == 'merged_20261205_v2'
    assert release['status'] in ('prepared', 'ready')
    for relative, expected in release['metadata_sha256'].items():
        assert sha(dest / relative) == expected, relative
    source_paths = {}
    conflicting_source_paths = set()
    for root_name, info in release['sources'].items():
        root = Path(root_name)
        for relative, key in [('metadata/exposures.jsonl', 'manifest_sha256'),
                              ('metadata/groups.jsonl', 'groups_sha256'),
                              ('checksums.json', 'checksums_sha256')]:
            assert sha(root / relative) == info[key], root / relative
        for relative, expected in read_json(root / 'checksums.json')['metadata'].items():
            if len(Path(relative).parts) < 3:
                continue  # Source-global manifests remain under provenance/releases.
            if relative in source_paths:
                if source_paths[relative]['sha256'] != expected:
                    conflicting_source_paths.add(relative)
            else:
                source_paths[relative] = {'source': str(root / relative), 'path': relative, 'sha256': expected}
    records = lines(dest / 'metadata/exposures.jsonl')
    groups = lines(dest / 'metadata/groups.jsonl')
    excluded = lines(dest / 'metadata/excluded_records.jsonl')
    by_id = {r['id']: r for r in records}
    ids = set(by_id)
    rejected_ids = {r['exposure_id'] for r in excluded}
    assert len(ids) == len(records) == 19831
    assert len(rejected_ids) == len(excluded) == 42 and not (ids & rejected_ids)
    assert len(groups) == 3575 and all(len(g['instance_tokens']) >= 2 for g in groups)
    physical, logs, referenced_ids = defaultdict(list), defaultdict(list), set()
    media = {}
    for r in records:
        assert r['id'] == r['exposure_id'] and r['supervision'] == 'gt'
        physical[r['sample_data_token']].append(r)
        logs[r['log_token']].append(r)
        assert r['files'] == r['versions']['production']['files']
        assert r['has_5k'] == ('5k' in r['versions'])
        if r['has_5k']:
            assert r['versions']['production']['files']['gt']['sha256'] == r['versions']['5k']['files']['gt']['sha256']
        for version in r['versions'].values():
            assert set(version['files']) == {'input', 'target', 'gt', 'mask'}
            for desc in version['files'].values():
                path = dest / desc['path']
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino)
                if key in media:
                    assert media[key]['sha256'] == desc['sha256']
                else:
                    media[key] = {'path': str(path), 'sha256': desc['sha256'], 'bytes': stat.st_size}
    assert len(physical) == 19752 and len(logs) == 25
    for members in physical.values():
        for field in ('scene', 'camera', 'timestamp_us', 'split', 'log_token'):
            assert len({r[field] for r in members}) == 1, field
        for quality in ('production', '5k'):
            for role in ('gt', 'target'):
                assert len({r['versions'][quality]['files'][role]['sha256'] for r in members if quality in r['versions']}) <= 1
    required = set()
    for g in groups:
        assert (dest / g['audit']).is_file()
        assert sha(dest / g['audit']) == g['audit_sha256']
        for view in g['views']:
            uid = view['exposure_id']; referenced_ids.add(uid)
            assert uid in ids and view['files'] == by_id[uid]['files']
            assert g['group_id'] in by_id[uid]['group_ids']
            assert set(g['instance_tokens']) == set(by_id[uid]['instance_tokens'])
            assert g['split'] == by_id[uid]['split'] and g['log_token'] == by_id[uid]['log_token']
        required.update(references(g))
    assert referenced_ids == ids
    # Include recursive metadata dependencies without copying unused historical groups.
    pending = list(required)
    while pending:
        relative = pending.pop()
        assert relative in source_paths, relative
        assert relative not in conflicting_source_paths, relative
        source = Path(source_paths[relative]['source'])
        if source.suffix == '.json':
            for extra in references(read_json(source)):
                if extra not in required:
                    required.add(extra); pending.append(extra)
    links = Counter()
    for relative in sorted(required):
        value = source_paths[relative]; source = Path(value['source']); target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV, errno.EMLINK):
                    raise
                target.symlink_to(source)
        links['symlink' if target.is_symlink() else 'hardlink'] += 1
    jobs = [*media.values(), *[dict(source_paths[p], path=str(dest / p)) for p in sorted(required)]]
    def check(value):
        assert sha(value['path']) == value['sha256'], value['path']
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(check, jobs), 1):
            if i % 10000 == 0:
                print('MERGED_VERIFY', i, len(jobs), flush=True)
    # Group-level checksums must agree with the independently verified source registry.
    def check_refs(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value and str(value['path']).startswith('metadata/'):
                assert source_paths[value['path']]['sha256'] == value['sha256']
            if 'plan' in value and 'plan_sha256' in value:
                assert source_paths[value['plan']]['sha256'] == value['plan_sha256']
            for v in value.values(): check_refs(v)
        elif isinstance(value, list):
            for v in value: check_refs(v)
    for g in groups: check_refs(g)
    splits = {s: lines(dest / 'splits' / (s + '.jsonl')) for s in ('train', 'val', 'test')}
    split_ids = {s: {r['id'] for r in rs} for s, rs in splits.items()}
    assert set.union(*split_ids.values()) == ids
    assert sum(len(v) for v in split_ids.values()) == len(ids)
    for s, rs in splits.items():
        assert len(rs) == len(split_ids[s])
        assert all(r == by_id[r['id']] and r['split'] == s for r in rs)
    ledger = []
    for log, members in sorted(logs.items()):
        assert len({r['split'] for r in members}) == 1
        for field in ('model_training_log_seen', 'model_development_log_seen'):
            assert all(r[field] == members[0][field] for r in members)
        ledger.append({'log_token': log, 'split': members[0]['split'],
            'scenes': sorted({r['scene'] for r in members}), 'records': len(members),
            'physical_exposures': len({r['sample_data_token'] for r in members}),
            'historical_roles': sorted(set().union(*(set(r['provenance']['historical_log_roles']) for r in members))),
            'model_training_log_seen': members[0]['model_training_log_seen'],
            'model_development_log_seen': members[0]['model_development_log_seen']})
    for name, chosen in [('paired_5k', [r for r in records if r['has_5k']]),
                          ('edited_pairs', [r for r in records if r['edited']])]:
        assert lines(dest / 'metadata' / (name + '.jsonl')) == chosen
    assert len(lines(dest / 'metadata/paired_5k.jsonl')) == 16063
    assert lines(dest / 'splits/common_test.jsonl') == [r for r in records if r['common_test_eligible']]
    assert len(lines(dest / 'splits/common_test.jsonl')) == 2750
    assert not lines(dest / 'splits/trained3000_unseen_val.jsonl')
    temporal = read_json(dest / 'metadata/temporal_sequences.json')
    sequence_ids = set()
    for seq in temporal['sequences']:
        members = [by_id[i] for i in seq['exposure_ids']]
        assert members and len({r['scene'] for r in members}) == len({r['camera'] for r in members}) == 1
        assert len({r['log_token'] for r in members}) == len({r['split'] for r in members}) == 1
        assert all(0 < b['timestamp_us'] - a['timestamp_us'] <= temporal['max_gap_us'] for a, b in zip(members, members[1:]))
        sequence_ids.update(seq['exposure_ids'])
    assert sequence_ids == ids
    write_rows(dest / 'metadata/ancillary_verification.jsonl', [source_paths[p] for p in sorted(required)])
    save_json(dest / 'splits/log_roles.json', {'rule': 'train > val > test at log level', 'logs': ledger})
    counts = {s: {'records': len(rs), 'physical_exposures': len({r['sample_data_token'] for r in rs}),
        'scenes': len({r['scene'] for r in rs}), 'logs': len({r['log_token'] for r in rs}),
        'paired_5k': sum(r['has_5k'] for r in rs)} for s, rs in splits.items()}
    assert counts == release['counts_by_split']
    release['status'] = 'ready'
    for name in ('metadata/ancillary_verification.jsonl', 'splits/log_roles.json'):
        release['metadata_sha256'][name] = sha(dest / name)
    release['verifier_sha256'] = sha(Path(__file__))
    release['ancillary_files_verified'] = len(required)
    save_json(dest / 'RELEASE.json', release)
    result = {'status': 'passed', 'checked_utc': datetime.now(timezone.utc).isoformat(),
        'version': release['version'], 'release_sha256': sha(dest / 'RELEASE.json'),
        'records': len(records), 'physical_exposures': len(physical), 'groups': len(groups),
        'scenes': release['scenes'], 'logs': len(logs), 'counts_by_split': counts,
        'excluded_records': len(excluded), 'legacy_records_in_active_members': 0,
        'minimum_configured_objects': min(len(g['instance_tokens']) for g in groups),
        'log_split_disjoint': True, 'paired_gt_consistent': True,
        'verified_unique_media_inodes': len(media), 'verified_ancillary_paths': len(required),
        'ancillary_link_modes': dict(links), 'temporal_sequences': len(temporal['sequences']),
        'trained3000_unseen_validation_records': 0, 'verifier_sha256': sha(Path(__file__))}
    save_json(dest / 'NAMESPACE_VERIFICATION.json', result)
    current = dest.parent.parent / 'current'
    assert not current.exists() or current.is_symlink(), 'Refuse to replace a real directory'
    temporary = current.with_name('current.' + str(os.getpid()) + '.part')
    temporary.symlink_to(dest, target_is_directory=True)
    os.replace(temporary, current)
    audit = ROOT / 'runs/unification_audit_20261205'
    save_json(audit / 'merged_dataset_release.json', release)
    save_json(audit / 'merged_dataset_verification.json', result)
    print('MERGED_NAMESPACE_VERIFIED', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT / 'data/driveharm_unified/versions/merged_20261205_v2')
    verify_and_publish(parser.parse_args().root)
