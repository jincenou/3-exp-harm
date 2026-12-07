"""Publish one immutable namespace for both production releases and available 5k pairs."""
import copy
import errno
import fcntl
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from PIL import Image
from .common import *

PARENT=ROOT/'data/driveharm_unified'
VERSION='merged_20261205_v2'
DEST=PARENT/'versions'/VERSION
SOURCES=[WORK/'dataset/new/versions/production_f9c0698a8bcf40db',WORK/'dataset/next50/versions/production_105302f8eeb46efd']
LOW=WORK/'dataset/degraded/step5000/versions/replay_v1'


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.jsonl.part')
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    PARENT.mkdir(parents=True,exist_ok=True)
    lock=(PARENT/'merge.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (DEST/'RELEASE.json').exists():
        from .verify_merged import verify_and_publish
        verify_and_publish(DEST)
        print('VERIFIED_PUBLISHED',DEST,flush=True);return
    DEST.mkdir(parents=True,exist_ok=True);(DEST/'metadata').mkdir(exist_ok=True)
    provenance=DEST/'provenance/releases';provenance.mkdir(parents=True,exist_ok=True)
    for path in [*SOURCES,LOW]:
        name=path.name if path!=LOW else 'step5000_replay_v1';link=provenance/name
        if link.is_symlink():assert link.resolve()==path.resolve()
        elif not link.exists():link.symlink_to(path,target_is_directory=True)
        else:raise ValueError(f'Unexpected provenance target: {link}')
    sources={};base={};origin={};allgroups=[]
    for root in SOURCES:
        index=root/'metadata/exposures.jsonl';rows=lines(index)
        sources[str(root)]={'manifest_sha256':sha(index),'groups_sha256':sha(root/'metadata/groups.jsonl'),
                           'checksums_sha256':sha(root/'checksums.json'),'records':len(rows)}
        for row in rows:
            uid=row['exposure_id'];assert uid not in base,uid;base[uid]=row;origin[uid]=root
        allgroups += [(root,row) for row in lines(root/'metadata/groups.jsonl')]
    assert len(base)==19873
    rejected_groups=[g for _,g in allgroups if len(g['instance_tokens'])==1]
    assert len(rejected_groups)==7
    assert {g['scene'] for g in rejected_groups}=={'scene-0395'}
    assert all(m['kind']=='human' for g in rejected_groups for m in g['members'].values())
    rejected_ids={v['exposure_id'] for g in rejected_groups for v in g['views']}
    assert len(rejected_ids)==42
    exclusions=[{'exposure_id':uid,'scene':base[uid]['scene'],'sample_data_token':base[uid]['sample_data_token'],
        'release_root':str(origin[uid]),'reason':'excluded historical single-human group; user requires new multi-object data',
        'group_ids':[g['group_id'] for g in rejected_groups if uid in {v['exposure_id'] for v in g['views']}]} for uid in sorted(rejected_ids)]
    write_rows(DEST/'metadata/excluded_records.jsonl',exclusions)
    base={uid:r for uid,r in base.items() if uid not in rejected_ids}
    allgroups=[(root,g) for root,g in allgroups if g not in rejected_groups]
    assert len(base)==19831 and len(allgroups)==3575
    assert all(len(g['instance_tokens'])>=2 for _,g in allgroups)
    scene_map={r['name']:r['log_token'] for r in read_json('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')}
    roles=defaultdict(set)
    for split in ('train','val','test'):
        for row in lines(WORK/'dh_scene/data'/f'{split}.jsonl'):roles[row['log_token']].add(split)
    for row in lines(WORK/'dh_quality_shift/manifests/A_all.jsonl'):roles[row['log_token']].add(row['split'])
    priority={'train':0,'val':1,'test':2};resolved={log:min(v,key=priority.get) for log,v in roles.items()}
    conflicts={log:sorted(v) for log,v in roles.items() if len(v)>1}
    assert conflicts=={'bc41a49366734ebf978d6a71981537dc':['train','val']}
    groups_by_id=defaultdict(list)
    for root,g in allgroups:
        for view in g['views']:
            uid=view['exposure_id'];assert uid in base and origin[uid]==root
            assert base[uid]['files']==view['files'];groups_by_id[uid].append(g['group_id'])
    low={}
    for r in lines(LOW/'metadata/exposures.jsonl'):
        uid=r['source_exposure_id']
        if uid not in base:continue
        assert uid not in low;low[uid]=r;source=base[uid]
        for field in ('scene','camera','sample_data_token','timestamp_us'):assert r[field]==source[field]
        assert r['files']['gt']['sha256']==source['files']['gt']['sha256']
    assert len(low)==16063
    legacy={};semantic={}
    for r in lines(WORK/'dh_quality_shift/manifests/B_visible.jsonl'):
        for uid in r['source_ids']:
            if uid in base:
                legacy[uid]=r['key']
                if r.get('prior_semantic_exclusion'):semantic[uid]=r['prior_semantic_exclusion']
    survey=read_json(ROOT/'runs/unification_audit_20261205/server_survey.json')
    model_train={m:set(survey['datasets'][name]['logs']) for m,name in
                 [('moe','moe/train'),('scene','scene/train'),('trained3000','trained3000/schedule')]}
    model_dev={m:set(survey['datasets'][name]['logs']) for m,name in [('moe','moe/val'),('scene','scene/val')]}
    media={};link_counts=Counter();records=[]
    def link_files(files,source_root,quality,uid):
        result={}
        for role,description in files.items():
            if role not in ('input','target','gt','mask'):continue
            source=source_root/description['path'];assert source.is_file(),source
            relative=f'images/{quality}/{role}/{uid}.png';target=DEST/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert os.path.samefile(source,target)
            else:
                try:os.link(source,target)
                except OSError as error:
                    if error.errno not in (errno.EPERM,errno.EXDEV,errno.EACCES,errno.EMLINK):raise
                    target.symlink_to(source)
            mode='symlink' if target.is_symlink() else 'hardlink';link_counts[mode]+=1
            st=source.stat();key=(st.st_dev,st.st_ino);expected=description['sha256']
            if key in media:assert media[key]['sha256']==expected
            else:media[key]={'source':str(source),'sha256':expected,'bytes':st.st_size}
            result[role]={'path':relative,'sha256':expected,'storage':mode}
        assert set(result)=={'input','target','gt','mask'};return result
    for number,(uid,r) in enumerate(sorted(base.items())):
        root=origin[uid];log=scene_map[r['scene']];split=resolved[log]
        versions={'production':{'files':link_files(r['files'],root,'production',uid)}}
        if uid in low:
            lr=low[uid];versions['5k']={'files':link_files(lr['files'],LOW,'5k',uid),
                'variant_pair_id':lr['variant_pair_id'],'render_recipe_sha256':lr['render_recipe_sha256'],
                'checkpoint':lr['checkpoint'],'source_manifest':str(LOW/'metadata/exposures.jsonl')}
        records.append({'schema':1,'id':uid,'exposure_id':uid,'key':r['key'],'scene':r['scene'],'log_token':log,
             'split':split,'sample_data_token':r['sample_data_token'],'camera':r['camera'],'timestamp_us':r['timestamp_us'],
             'instance_tokens':r['instance_tokens'],'edited':r['edited'],'group_ids':sorted(groups_by_id[uid]),
             'versions':versions,'has_5k':uid in low,'files':versions['production']['files'],
             'supervision':'gt','target_role':'unedited reconstruction','prior_semantic_exclusion':semantic.get(uid,{}),
             'model_training_log_seen':{m:log in logs for m,logs in model_train.items()},
             'model_development_log_seen':{m:log in logs for m,logs in model_dev.items()},
             'common_test_eligible':split=='test' and all(log not in logs for logs in [*model_train.values(),*model_dev.values()]),
             'provenance':{'release_id':root.name,'release_root':str(root),'release_split':r['split'],
                 'original_exposure_id':uid,'legacy_B_key':legacy.get(uid),'historical_log_roles':sorted(roles[log]),
                 'split_resolution':'train > val > test at acquisition-log level'}})
        if number%1000==0:print('MERGE_LINKS',number,len(base),dict(link_counts),flush=True)
    records.sort(key=lambda r:(priority[r['split']],r['scene'],r['camera'],r['timestamp_us'],r['id']))
    save_json(DEST/'metadata/build_progress.json',{'status':'verifying_source_bytes','records':len(records),
              'logical_media_paths':sum(link_counts.values()),'unique_source_inodes':len(media)})
    def verify(item):
        key,info=item;actual=sha(info['source']);assert actual==info['sha256'],info['source']
        with Image.open(info['source']) as im:
            assert im.format=='PNG';size=list(im.size);mode=im.mode
        return key,{**info,'verified_sha256':actual,'size_wh':size,'mode':mode}
    verified={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(key,info) in enumerate(pool.map(verify,media.items()),1):
            verified[key]=info
            if i%2000==0:print('MERGE_VERIFY',i,len(media),flush=True)
    byid={r['id']:r for r in records}
    for row in records:
        for quality,version in row['versions'].items():
            sizes=set()
            for file in version['files'].values():
                st=(DEST/file['path']).stat();sizes.add(tuple(verified[(st.st_dev,st.st_ino)]['size_wh']))
            assert len(sizes)==1,(row['id'],quality,sizes);version['native_size_wh']=list(next(iter(sizes)))
        if row['has_5k']:assert row['versions']['production']['native_size_wh']==row['versions']['5k']['native_size_wh']
    write_rows(DEST/'metadata/exposures.jsonl',records)
    write_rows(DEST/'metadata/paired_5k.jsonl',[r for r in records if r['has_5k']])
    write_rows(DEST/'metadata/edited_pairs.jsonl',[r for r in records if r['edited']])
    for split in priority:write_rows(DEST/'splits'/f'{split}.jsonl',[r for r in records if r['split']==split])
    write_rows(DEST/'splits/common_test.jsonl',[r for r in records if r['common_test_eligible']])
    write_rows(DEST/'splits/trained3000_unseen_val.jsonl',[r for r in records if r['split']=='val' and not r['model_training_log_seen']['trained3000']])
    groups=[];sequences=[]
    for root,g in allgroups:
        item=copy.deepcopy(g);log=scene_map[g['scene']];item['log_token']=log;item['split']=resolved[log]
        item['provenance']={'release_id':root.name,'original_split':g['split']}
        item['audit']=f'provenance/releases/{root.name}/'+g['audit']
        item['views']=[{'exposure_id':v['exposure_id'],'camera':v['camera'],'sample_data_token':v['sample_data_token'],
                        'timestamp_us':v['timestamp_us'],'files':byid[v['exposure_id']]['files']} for v in g['views']]
        groups.append(item)
    assert len({g['group_id'] for g in groups})==len(groups)==3575
    write_rows(DEST/'metadata/groups.jsonl',sorted(groups,key=lambda r:r['group_id']))
    max_gaps=[]
    for root in SOURCES:
        temporal=read_json(root/'metadata/temporal_sequences.json');max_gaps.append(temporal['max_gap_us'])
        for seq in temporal['sequences']:
            if set(seq['exposure_ids']) & rejected_ids:
                assert set(seq['exposure_ids'])<=rejected_ids,'Refuse to bridge a rejected temporal exposure'
                continue
            members=[byid[i] for i in seq['exposure_ids']]
            assert members and len({r['scene'] for r in members})==len({r['camera'] for r in members})==1
            assert all(a['timestamp_us']<b['timestamp_us'] for a,b in zip(members,members[1:]))
            sequences.append({**seq,'scene':members[0]['scene'],'log_token':members[0]['log_token'],
                'split':members[0]['split'],'provenance_release':root.name})
    assert len(set(max_gaps))==1
    save_json(DEST/'metadata/temporal_sequences.json',{'max_gap_us':max_gaps[0],'break_on_rejected_exposure':True,
              'sequences':sequences,'policy':'Preserve original within-scene/camera sequences; do not stitch source releases.'})
    write_rows(DEST/'metadata/media_verification.jsonl',[v for _,v in sorted(verified.items())])
    counts={s:{'records':sum(r['split']==s for r in records),
               'physical_exposures':len({r['sample_data_token'] for r in records if r['split']==s}),
               'scenes':len({r['scene'] for r in records if r['split']==s}),'logs':len({r['log_token'] for r in records if r['split']==s}),
               'paired_5k':sum(r['split']==s and r['has_5k'] for r in records)} for s in priority}
    identity={str(p.relative_to(DEST)):sha(p) for folder in ('metadata','splits') for p in (DEST/folder).glob('*') if p.is_file() and p.name!='build_progress.json'}
    release={'schema':2,'status':'prepared','version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
        'root':str(DEST),'records':len(records),'physical_exposures':len({r['sample_data_token'] for r in records}),
        'scenes':len({r['scene'] for r in records}),'logs':len({r['log_token'] for r in records}),'groups':len(groups),
        'paired_5k':len(low),'missing_5k':len(records)-len(low),'original_source_batches':2,
        'counts_by_split':counts,'sources':sources,'low_manifest_sha256':sha(LOW/'metadata/exposures.jsonl'),
        'split_conflicts':conflicts,'split_resolution':'train > val > test at log level; old experiments unchanged',
        'model_eligibility':'Per-record training/development log flags; trained3000 has no unseen validation in this pool.',
        'common_test_records':sum(r['common_test_eligible'] for r in records),'link_modes':dict(link_counts),
        'verified_unique_source_inodes':len(verified),'verified_source_bytes':sum(r['bytes'] for r in verified.values()),
        'metadata_sha256':identity,'builder_sha256':sha(Path(__file__)),
        'excluded_records':len(exclusions),'excluded_groups':len(rejected_groups),
        'previous_version':'merged_20261205_v1','minimum_configured_objects_per_group':2,
        'storage_contract':'Hardlinks where permitted, symlinks otherwise. Read-only use; never modify images in place. Source releases retained. Not a portable independent copy.',
        'scope':'Published multi-object groups from both batches; historical single-human groups excluded. long_sequence_demos remains a separate registered sequence collection.'}
    assert release['records']==19831 and release['physical_exposures']==19752 and release['scenes']==51
    assert release['common_test_records']==2750
    save_json(DEST/'RELEASE.json',release)
    from .verify_merged import verify_and_publish
    verify_and_publish(DEST)
    print('MERGE_PUBLISHED',json.dumps({k:release[k] for k in ('root','records','physical_exposures','scenes','logs','paired_5k','counts_by_split','link_modes')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
