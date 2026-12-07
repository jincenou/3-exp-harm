"""Attach source ancillary metadata and audit the merged namespace and log roles."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from .common import *
from .merge_data import DEST,SOURCES


def main():
    release=read_json(DEST/'RELEASE.json');assert release['status']=='ready'
    paths={};links=Counter()
    for root in SOURCES:
        for relative,expected in read_json(root/'checksums.json')['metadata'].items():
            if len(Path(relative).parts)<3:continue # global source manifests remain in provenance
            source=root/relative;target=DEST/relative
            assert source.is_file(),source
            if relative in paths:assert paths[relative]['sha256']==expected
            else:paths[relative]={'source':str(source),'path':relative,'sha256':expected}
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                try:os.link(source,target)
                except PermissionError:target.symlink_to(source)
            links['symlink' if target.is_symlink() else 'hardlink']+=1
    def check(value):
        assert sha(DEST/value['path'])==value['sha256'],value['path'];return value
    verified=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,value in enumerate(pool.map(check,paths.values()),1):
            verified.append(value)
            if i%10000==0:print('ANCILLARY_VERIFIED',i,len(paths),flush=True)
    from .merge_data import write_rows
    write_rows(DEST/'metadata/ancillary_verification.jsonl',verified)
    records=lines(DEST/'metadata/exposures.jsonl');ids={r['id'] for r in records};physical=defaultdict(list);logs=defaultdict(list)
    assert len(ids)==len(records)==19873
    for r in records:physical[r['sample_data_token']].append(r);logs[r['log_token']].append(r)
    for token,members in physical.items():
        assert len({r['scene'] for r in members})==len({r['camera'] for r in members})==len({r['timestamp_us'] for r in members})==1
        for quality in ('production','5k'):
            selected=[r for r in members if quality in r['versions']]
            for role in ('gt','target'):
                assert len({r['versions'][quality]['files'][role]['sha256'] for r in selected})<=1
    ledger=[]
    for log,members in sorted(logs.items()):
        splits={r['split'] for r in members};assert len(splits)==1
        ledger.append({'log_token':log,'split':next(iter(splits)),
            'scenes':sorted({r['scene'] for r in members}),'records':len(members),
            'physical_exposures':len({r['sample_data_token'] for r in members}),
            'historical_roles':sorted(set().union(*(set(r['provenance']['historical_log_roles']) for r in members))),
            'model_training_log_seen':members[0]['model_training_log_seen'],
            'model_development_log_seen':members[0]['model_development_log_seen']})
    save_json(DEST/'splits/log_roles.json',{'rule':'train > val > test at log level','logs':ledger})
    sets={s:{r['id'] for r in lines(DEST/'splits'/f'{s}.jsonl')} for s in ('train','val','test')}
    assert set.union(*sets.values())==ids
    assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
    groups=lines(DEST/'metadata/groups.jsonl');references=0
    def visit(value):
        nonlocal references
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value and isinstance(value['path'],str) and not value['path'].startswith('/'):
                assert (DEST/value['path']).is_file(),value['path'];references+=1
            if 'plan' in value and isinstance(value['plan'],str):assert (DEST/value['plan']).is_file(),value['plan']
            for x in value.values():visit(x)
        elif isinstance(value,list):
            for x in value:visit(x)
    for g in groups:
        assert (DEST/g['audit']).is_file()
        assert {v['exposure_id'] for v in g['views']}<=ids;visit(g)
    stats={'status':'passed','checked_utc':datetime.now(timezone.utc).isoformat(),'release_sha256':sha(DEST/'RELEASE.json'),
        'records':len(records),'physical_exposures':len(physical),'groups':len(groups),'logs':len(logs),
        'ancillary_files_verified':len(verified),'ancillary_link_modes':dict(links),'resolved_group_path_references':references,
        'same_exposure_gt_and_unedited_target_consistent':True,'log_split_disjoint':True,
        'semantic_flagged_records':sum(bool(r['prior_semantic_exclusion']) for r in records),
        'trained3000_validation_unseen_records':sum(r['split']=='val' and not r['model_training_log_seen']['trained3000'] for r in records),
        'paths_sha256':{'metadata/ancillary_verification.jsonl':sha(DEST/'metadata/ancillary_verification.jsonl'),
                         'splits/log_roles.json':sha(DEST/'splits/log_roles.json')},'script_sha256':sha(Path(__file__))}
    save_json(DEST/'NAMESPACE_VERIFICATION.json',stats)
    save_json(ROOT/'runs/unification_audit_20261205/merged_dataset_verification.json',stats)
    print('MERGED_NAMESPACE_VERIFIED',json.dumps(stats),flush=True)


if __name__=='__main__':main()
