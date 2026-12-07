#!/usr/bin/env python3
"""Freeze aligned quality-version pairs without modifying published data.

Image SHA fields are the immutable release declarations. Every referenced path
is stat-checked, every alpha mask is decoded, all group audits and referenced
plans are byte-hashed, and a deterministic scene/camera image sample is hashed.
The inference worker must verify input/GT bytes against these declarations.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
PROD = WORK / 'dataset/new/versions/production_f9c0698a8bcf40db'
LOW = WORK / 'dataset/degraded/step5000/versions/replay_v1'
SCENES = Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def save_rows(path, values):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as handle:
        for row in values:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def counter(values):
    return dict(sorted(Counter(values).items()))


def summary(values):
    return dict(rows=len(values), physical_exposures=len({r['exposure_token'] for r in values}),
                scenes=len({r['scene'] for r in values}), logs=len({r['log_token'] for r in values}),
                splits=counter(r['split'] for r in values), scenes_rows=counter(r['scene'] for r in values),
                visibility=counter(r.get('visibility_class', 'not_applicable') for r in values))


def main():
    start = datetime.now(timezone.utc).isoformat()
    pe = rows(PROD / 'metadata/exposures.jsonl')
    de = rows(LOW / 'metadata/exposures.jsonl')
    pg = {r['group_id']: r for r in rows(PROD / 'metadata/groups.jsonl')}
    dg = {r['source_group_id']: r for r in rows(LOW / 'metadata/groups.jsonl')}
    pm = {r['exposure_id']: r for r in pe}
    dm = {r['source_exposure_id']: r for r in de}
    assert len(pm) == len(pe) and len(dm) == len(de)
    shared_groups = sorted(pg.keys() & dg.keys())
    scene_metadata = {r['name']: r for r in json.loads(SCENES.read_text())}
    split_scene = {}
    seen_ids = set()
    seen_tokens = set()
    split_paths = []
    for split in ('train', 'val', 'test'):
        raw = WORK / f'dh_moe/audit/raw_{split}.jsonl'
        split_paths.append(raw)
        for r in rows(raw):
            assert split_scene.get(r['scene'], split) == split
            split_scene[r['scene']] = split
        kept = WORK / ('dh_moe/audit/train.jsonl' if split == 'train' else f'dh_tau/audit/{split}.jsonl')
        split_paths.append(kept)
        for r in rows(kept):
            seen_ids.add(r['exposure_id'])
            seen_tokens.add(r['sample_data_token'])
    decisions_path = WORK / 'dh_moe/audit/semantic_decisions.json'
    semantic = json.loads(decisions_path.read_text())['excluded']

    # All provenance paths are checked, and small identity payloads are hashed.
    paths = {}
    small_hashes = {}
    pair_groups = defaultdict(list)
    group_checks = []
    plan_cache = {}
    checkpoints = defaultdict(dict)
    errors = []

    def register(path, expected, kind, verify=False):
        path = str(path)
        if path in paths:
            assert paths[path]['sha256'] == expected, (path, 'conflicting SHA declarations')
        else:
            p = Path(path)
            assert p.is_file() and p.stat().st_size > 0, path
            paths[path] = dict(path=path, sha256=expected, kind=kind, bytes=p.stat().st_size)
        if verify and path not in small_hashes:
            actual = sha(path)
            assert actual == expected, (path, 'SHA mismatch', expected, actual)
            small_hashes[path] = actual
        return path

    for index, gid in enumerate(shared_groups):
        p, d = pg[gid], dg[gid]
        assert p['scene'] == d['scene'] and p['split'] == d['split']
        assert sorted(p['instance_tokens']) == sorted(d['instance_tokens'])
        pa_path = register(PROD / p['audit'], p['audit_sha256'], 'production_group_audit', True)
        da_path = register(d['source_audit']['path'], d['source_audit']['sha256'], '5k_group_audit', True)
        pa, da = json.loads(Path(pa_path).read_text()), json.loads(Path(da_path).read_text())
        signature = sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in p['views'])
        assert signature == sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in d['views'])
        assert sorted(map(tuple, pa['recipe']['exposures'])) == signature
        assert sorted(map(tuple, da['recipe']['exposures'])) == signature
        for member in d['members']:
            token = member['instance_token']
            q = p['members'][token]
            assert all(q.get(k) == member.get(k) for k in ('kind', 'plan_sha256', 'motion_sha256'))
            plan_path = register(PROD / q['plan'], q['plan_sha256'], 'production_plan', True)
            register(member['source_plan_path'], member['plan_sha256'], '5k_source_plan', True)
            if plan_path not in plan_cache:
                plan_cache[plan_path] = json.loads(Path(plan_path).read_text())
            plan = plan_cache[plan_path]
            assert plan['instance_token'] == token
            assert plan.get('asset_id') == member['asset_id']
            assert str(plan.get('asset')) == member['asset_path_in_source_plan']
            assert sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in plan['rows']) == signature
            for v in plan['rows']:
                assert all(k in v for k in ('world_from_native', 'model_camera_to_world', 'K'))
            for audit in (pa, da):
                am = audit['recipe']['members'][token]
                assert all(am.get(k) == member[k] for k in ('plan_sha256', 'motion_sha256'))
        pviews = {v['exposure_id']: v for v in p['views']}
        paviews = {v['sample_data_token']: v for v in pa['views']}
        for v in d['views']:
            source_id = v['source_exposure_id']
            assert source_id in pviews and source_id in pm and source_id in dm
            pv = pviews[source_id]
            assert pv['camera'] == v['camera'] and pv['sample_data_token'] == v['sample_data_token']
            assert all(pv['files'][role]['sha256'] == pm[source_id]['files'][role]['sha256'] for role in ('input','target','gt','mask'))
            assert all(v['files'][role]['sha256'] == dm[source_id]['files'][role]['sha256'] for role in ('input','target','gt','mask'))
            pair_groups[source_id].append(dict(gid=gid, low_gid=d['variant_group_id'],
                p_aux=p.get('auxiliary_masks', {}).get(v['camera'], {}), d_aux=v['files'],
                prod_visible_metadata=paviews[v['sample_data_token']].get('object_visibility', []),
                low_visible_metadata=v.get('object_visibility', [])))
        pid, did = pa['recipe']['scene_identity'], da['recipe']['scene_identity']
        group_checks.append(dict(source_group_id=gid, scene=p['scene'], views=len(signature),
            plan_motion_asset_camera_identity_verified=True, production_audit=pa_path, low_audit=da_path,
            production_renderer_sha256=pid.get('code_sha256'), low_renderer_sha256=did.get('code_sha256'),
            local_edit_envelope=[pid.get('local_edit_envelope'), did.get('local_edit_envelope')],
            production_captures_sha256=pid.get('captures_sha256'), low_captures_sha256=did.get('captures_sha256')))
        checkpoints[p['scene']]['production'] = dict(checkpoint_sha256=pid.get('checkpoint_sha256'),
            config_sha256=pid.get('config_sha256'), source_config=d['checkpoint']['training_provenance']['source_config'])
        assert d['checkpoint']['step'] == 5000
        assert d['checkpoint']['training_provenance']['initialized_from_checkpoint'] is False
        checkpoints[p['scene']]['5k'] = d['checkpoint']
        if (index + 1) % 500 == 0:
            print(json.dumps({'phase':'groups','checked':index+1,'total':len(shared_groups)}), flush=True)

    paired_ids = sorted(pm.keys() & dm.keys())
    assert set(paired_ids) == set(pair_groups)
    for source_id in paired_ids:
        p, d = pm[source_id], dm[source_id]
        assert all(p[k] == d[k] for k in ('scene','camera','sample_data_token','timestamp_us','split'))
        assert p['files']['gt']['sha256'] == d['files']['gt']['sha256']
        for base, r in ((PROD, p), (LOW, d)):
            for role, f in r['files'].items():
                register(base / f['path'], f['sha256'], role)

    # Byte-hash/decode all unique masks, whose nonzero support defines editing.
    mask_paths = sorted({str(base/r['files']['mask']['path']) for sid in paired_ids
                        for base,r in ((PROD,pm[sid]),(LOW,dm[sid]))})
    def mask_info(path):
        actual = sha(path)
        assert actual == paths[path]['sha256'], (path, 'mask SHA mismatch')
        with Image.open(path) as im:
            assert im.size == (1600,900), (path, im.size)
            im = im.convert('L')
            hist = im.histogram()
            bbox = im.point(lambda value: 255 if value >= 3 else 0).getbbox()
        return path, dict(sha256=actual, visible_pixels=sum(hist[3:]), bbox=bbox)
    mask_checks = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, (path, result) in enumerate(pool.map(mask_info, mask_paths)):
            mask_checks[path] = result
            if (i+1) % 5000 == 0:
                print(json.dumps({'phase':'masks','checked':i+1,'total':len(mask_paths)}), flush=True)

    def version(base, r, role, refs, quality):
        result = {'input_role':role}
        for dst, src in (('input',role),('gt','gt'),('mask','mask')):
            f = r['files'][src]
            result[dst] = str(base/f['path'])
            result[dst+'_sha256'] = f['sha256']
        result['visible_pixels'] = mask_checks[result['mask']]['visible_pixels']
        result['asset_bbox_native'] = mask_checks[result['mask']]['bbox']
        support = {result['mask']: dict(path=result['mask'],sha256=result['mask_sha256'],kind='mask')}
        for ref in refs:
            aux = ref['p_aux' if quality == 'production' else 'd_aux']
            for kind in ('edit_envelope','native_actor_alpha'):
                if kind not in aux:
                    continue
                f=aux[kind]
                path=register(base/f['path'], f['sha256'],kind)
                support[path] = dict(path=path,sha256=f['sha256'],kind=kind)
                if kind not in result:
                    result[kind], result[kind+'_sha256'] = path, f['sha256']
        result['support_masks'] = sorted(support.values(), key=lambda x:(x['kind'],x['path']))
        return result

    b_rows=[]
    by_token=defaultdict(list)
    for sid in paired_ids:
        p,d=pm[sid],dm[sid]
        refs=pair_groups[sid]
        versions={q:version(base,r,'input',refs,q) for q,base,r in [('production',PROD,p),('5k',LOW,d)]}
        visibility=[versions[q]['visible_pixels']>0 for q in ('production','5k')]
        label='both_visible' if all(visibility) else 'both_zero' if not any(visibility) else 'one_sided_visible'
        exclusions={t:semantic[t] for t in p['instance_tokens'] if t in semantic}
        common=dict(scene=p['scene'],log_token=scene_metadata[p['scene']]['log_token'],split=split_scene[p['scene']],
            exposure_token=p['sample_data_token'],camera=p['camera'],timestamp_us=p['timestamp_us'],
            official_release_split=p['split'], source_ids=[sid],variants=[sid],
            prior_dh_record_seen=sid in seen_ids,prior_dh_exposure_seen=p['sample_data_token'] in seen_tokens,
            prior_semantic_exclusion=exclusions)
        row=dict(common,key='B_'+sid,experiment='B',a_key='A_'+p['sample_data_token'],versions=versions,
            edited=all(visibility), visibility_class=label, production_metadata_edited=p['edited'],
            instance_tokens=p['instance_tokens'],source_group_ids=sorted(r['gid'] for r in refs),
            provenance=dict(source_exposure_id=sid,low_pair_id=d['variant_pair_id'],
                source_group_ids=sorted(r['gid'] for r in refs), group_identity_audit='audit/pair_groups.json',
                same_plan_motion_and_camera=True,gt_identity='same release SHA256; sampled bytes + worker verification'))
        b_rows.append(row)
        by_token[p['sample_data_token']].append((p,d,row))

    a_rows=[]
    target_conflicts=[]
    for token, variants in sorted(by_token.items()):
        identities={(p['files']['target']['sha256'],d['files']['target']['sha256'],p['files']['gt']['sha256']) for p,d,b in variants}
        if len(identities)!=1:
            target_conflicts.append(dict(exposure_token=token,identities=sorted(identities)))
            continue
        p,d,b=variants[0]
        common={k:b[k] for k in ('scene','log_token','split','exposure_token','camera','timestamp_us','official_release_split')}
        a=dict(common,key='A_'+token,experiment='A',source_ids=sorted(p['exposure_id'] for p,d,b in variants),
            variants=sorted(p['exposure_id'] for p,d,b in variants),edited=False,
            versions={q:version(base,r,'target',[],q) for q,base,r in [('production',PROD,p),('5k',LOW,d)]},
            b_visible_keys=[b['key'] for p,d,b in variants if b['edited']],
            b_visible_exposure=any(b['edited'] for p,d,b in variants),
            prior_dh_exposure_seen=token in seen_tokens,
            provenance=dict(input_role='target',reference_role='gt',dedup='physical exposure and both-version target SHA256',
                source_group_ids=sorted({g for p,d,b in variants for g in b['source_group_ids']})))
        a_rows.append(a)
    save(ROOT/'audit/pair_target_conflicts.json', target_conflicts)
    assert not target_conflicts, 'Target conflicts require investigation before releasing A.'

    # Deterministic byte checks: one paired record per scene/camera for all RGB roles.
    selected={}
    for sid in paired_ids:
        p=pm[sid]
        selected.setdefault((p['scene'],p['camera']),sid)
    sampled=[]
    for sid in selected.values():
        for base,r in ((PROD,pm[sid]),(LOW,dm[sid])):
            for role in ('input','target','gt'):
                f=r['files'][role];path=str(base/f['path'])
                register(path,f['sha256'],role,True)
                sampled.append(path)

    outputs={}
    sets={'A_all':a_rows,'B_all':b_rows,'B_visible':[r for r in b_rows if r['edited']],
          'B_zero':[r for r in b_rows if r['visibility_class']=='both_zero'],
          'B_one_sided':[r for r in b_rows if r['visibility_class']=='one_sided_visible']}
    for name, values in sets.items():
        path=ROOT/'manifests'/f'{name}.jsonl';save_rows(path,values)
        outputs[str(path.relative_to(ROOT))]=dict(sha256=sha(path),**summary(values))
    for experiment, values in [('A',a_rows),('B',[r for r in b_rows if r['edited']])]:
        for split in ('train','val','test'):
            selected_rows=[r for r in values if r['split']==split]
            path=ROOT/'manifests'/f'{experiment}_{split}.jsonl';save_rows(path,selected_rows)
            outputs[str(path.relative_to(ROOT))]=dict(sha256=sha(path),**summary(selected_rows))

    scenes=sorted({r['scene'] for r in a_rows})
    split_report={s:dict(split=split_scene[s],log_token=scene_metadata[s]['log_token'],
        description=scene_metadata[s]['description'],
        original_split_source='dh_moe/audit/raw_'+split_scene[s]+'.jsonl',
        prior_semantic_excluded_assets={t:v for t,v in semantic.items() if v['scene']==s},
        observation_status='previously inventoried/visually reviewed; no pristine unseen-log claim',
        old_dh_exposures_seen=sum(r['prior_dh_exposure_seen'] for r in a_rows if r['scene']==s)) for s in scenes}
    split_logs={split:{r['log_token'] for r in a_rows if r['split']==split} for split in ('train','val','test')}
    assert not (split_logs['train']&split_logs['val'] or split_logs['train']&split_logs['test'] or split_logs['val']&split_logs['test'])
    assert len(scenes)==34 and len(shared_groups)==2899
    excluded=dict(production_groups_without_5k=sorted(pg.keys()-dg.keys()),
        low_groups_removed_from_cleaned_production=sorted(dg.keys()-pg.keys()),
        production_exposure_ids_without_5k=sorted(pm.keys()-dm.keys()),
        low_source_exposure_ids_removed_from_cleaned_production=sorted(dm.keys()-pm.keys()),
        reasons=dict(production_without_5k='Historical single-human groups absent from rigid-only replay',
            low_not_in_cleaned_production='26 source groups removed by current production cleanup; no automatic reinstatement'),
        semantic_exclusions_carried_as_labels=semantic)
    source_paths=[PROD/'metadata/exposures.jsonl',PROD/'metadata/groups.jsonl',
                  LOW/'metadata/exposures.jsonl',LOW/'metadata/groups.jsonl',SCENES,decisions_path,*split_paths]
    renderer=WORK/'splatad_pair/tools/render_degraded_subsets.py'
    contract=WORK/'splatad_pair/tools/degraded_render_contract.py'
    report=dict(status='passed',started_utc=start,completed_utc=datetime.now(timezone.utc).isoformat(),
        builder_sha256=sha(Path(__file__)),
        checkpoint_recheck=dict(scenes=len(checkpoints),step5000_and_fresh_init=True),
        roots=dict(production=str(PROD),low=str(LOW)),source_manifests={str(p):sha(p) for p in source_paths},
        source_inventory=dict(production_groups=len(pg),low_groups=len(dg),matched_groups=len(shared_groups),
            production_rows=len(pe),low_rows=len(de),matched_rows=len(paired_ids)),outputs=outputs,
        excluded=excluded,scene_splits=split_report,split_logs={k:sorted(v) for k,v in split_logs.items()},
        cross_split_log_overlap=0,duplicate_target_identity_conflicts=target_conflicts,
        masks=dict(unique_decoded=len(mask_checks),threshold_uint8=3,
            production_metadata_disagrees_with_visible_mask=sum(r['production_metadata_edited']!=(r['versions']['production']['visible_pixels']>0) for r in b_rows)),
        byte_verification=dict(all_referenced_paths_stat_checked=len(paths),small_and_sampled_byte_hashes=len(small_hashes),
            rgb_sample_policy='first source_exposure_id per scene/camera; input,target,gt for both versions',
            rgb_sample_paths=sampled,mask_hashes='all 32126 primary mask paths; listed in pair_masks.json',
            unverified_large_image_bytes='Release SHA256 declarations retained; workers must verify bytes when reading input/GT'),
        pose_and_edit_verification=dict(groups=len(group_checks),
            method='Both actual render audit recipes name identical plan/motion hashes and exposure signatures; plan bytes verified against both releases; same asset IDs and paths; every plan contains K, camera-to-world and world-from-native.',
            runtime_camera_check_evidence=dict(renderer=str(renderer),sha256=sha(renderer),
                contract=str(contract),contract_sha256=sha(contract),
                scope='Source inspection: capture registration is validated; rendering asserts camera transforms against the frozen plan at atol 1e-5. This audit does not reload GPU capture tensors.'),
            renderer_sha_pairs=sorted({(g['production_renderer_sha256'],g['low_renderer_sha256']) for g in group_checks}),
            caveat='Production and replay renderer SHA identities can differ; comparison is between published reconstruction versions, not a single-checkpoint-prefix causal training-step experiment.'),
        support_policy='B support_masks includes every matched-group edit_envelope/native_actor_alpha plus visible alpha from each version; worker forms their union. Inspect missing envelopes before selecting a background crop.',
        scene_0019='Recovered historical train from raw_train; previously visually reviewed and excluded for reversed-heading asset. A retained; B label allows predefined semantic-exclusion sensitivity.')
    save(ROOT/'audit/pair_groups.json',group_checks)
    save(ROOT/'audit/pair_masks.json',mask_checks)
    save(ROOT/'audit/pair_paths.json',list(paths.values()))
    save(ROOT/'audit/pair_checkpoints.json',dict(checkpoints))
    save(ROOT/'audit/scene_split_main.json',dict(scenes=split_report,logs={k:sorted(v) for k,v in split_logs.items()}))
    save(ROOT/'audit/pair_audit.json',report)
    print(json.dumps(dict(status='passed',outputs=outputs),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
