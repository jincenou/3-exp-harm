#!/usr/bin/env python3
"""Read-only audit and immutable absolute-path adaptation of accepted data."""
import argparse, collections, concurrent.futures, hashlib, json, os, pathlib, re, time
from datetime import datetime, timezone
from PIL import Image


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def schema_check(value, spec, where):
    """Validate all validation keywords present in the frozen simple schema."""
    types = {'object': dict, 'array': list, 'string': str, 'integer': int, 'boolean': bool, 'number': (int,float), 'null': type(None)}
    if 'type' in spec:
        assert isinstance(value, types[spec['type']]), (where, 'type')
        if spec['type'] in ['integer', 'number']:
            assert not isinstance(value, bool), (where, 'bool_is_not_number')
    if 'enum' in spec: assert value in spec['enum'], (where, 'enum')
    if 'const' in spec: assert value == spec['const'], (where, 'const')
    if 'minimum' in spec: assert value >= spec['minimum'], (where, 'minimum')
    if 'minLength' in spec: assert len(value) >= spec['minLength'], (where, 'minLength')
    if 'pattern' in spec: assert re.search(spec['pattern'], value), (where, 'pattern')
    if isinstance(value, dict):
        assert all(k in value for k in spec.get('required', [])), (where, 'required')
        for k,v in value.items():
            sub=spec.get('properties',{}).get(k,spec.get('additionalProperties',True))
            assert sub is not False, (where,k,'additionalProperties')
            if isinstance(sub,dict): schema_check(v,sub,where+'.'+k)
    if isinstance(value,list):
        if spec.get('uniqueItems'): assert len({json.dumps(v,sort_keys=True) for v in value})==len(value), (where,'uniqueItems')
        if 'items' in spec:
            for i,v in enumerate(value): schema_check(v,spec['items'],where+f'[{i}]')


def safe_path(root, rel):
    p=pathlib.Path(rel)
    assert not p.is_absolute() and '..' not in p.parts, rel
    result=root/p
    assert result.is_file(), str(result)
    return result


def image_info(path):
    with Image.open(path) as im:
        im.load()
        return {'size':list(im.size), 'mode':im.mode, 'extrema':im.getextrema() if im.mode=='L' else None}


def table_subset(path, tokens):
    """The upstream NuScenes table has one flat object delimited by braces per record."""
    result={}; lines=[]
    with open(path) as f:
        for line in f:
            if line.strip()=='{': lines=[line]
            elif lines:
                lines.append(line)
                if line.strip() in ['},','}']:
                    obj=json.loads(''.join(lines).rstrip().rstrip(','));lines=[]
                    if obj['token'] in tokens: result[obj['token']]=obj
    return result


def audit_long(root,out,workers):
    t=time.monotonic(); rows=read_jsonl(root/'manifest.jsonl'); seqs=read_jsonl(root/'sequence_manifest.jsonl')
    source=json.load(open(root/'audit.json')); schema=json.load(open(root/'manifest.schema.json')); hashes=json.load(open(root/'files_sha256.json'))
    raw=json.load(open(root/'metadata/raw_camera_records.json'))
    assert source['status']=='passed_complete' and not source['issues']
    assert sha(root/'manifest.jsonl')==source['manifest_sha256']
    assert sha(root/'sequence_manifest.jsonl')==source['sequence_manifest_sha256']
    split_audit=json.load(open('/mnt/ojc/workplace2/dh_tau/audit/data_audit.json'))
    split_for_scene={scene:split for split,d in split_audit['manifests'].items() for scene in d['scenes']}
    scene_logs=json.load(open('/mnt/ojc/workplace2/dh_moe/audit/scene_logs.json'))
    seqmap={s['sequence_id']:s for s in seqs};groups=collections.defaultdict(list);physical=collections.defaultdict(list);keys=set(); image_roles=collections.defaultdict(set)
    for i,r in enumerate(rows):
        schema_check(r,schema,str(i)); key=tuple(r[k] for k in schema['x-unique-key'])
        assert key not in keys;keys.add(key)
        assert r['research_split']==split_for_scene[r['scene']]
        assert r['log_token']==scene_logs[r['scene']]
        assert r['camera']=='CAM_FRONT'
        groups[(r['sequence_id'],r['reconstruction_step'],r['edit_mode'])].append(r)
        physical[(r['sequence_id'],r['frame_index'])].append(r)
        for role in ['input','target','gt']:
            rel=r['paths'][role];safe_path(root,rel);assert hashes[rel]==r['file_sha256'][role];image_roles[rel].add(role)
        for role,rel in r['paths']['masks'].items():
            safe_path(root,rel);assert hashes[rel]==r['file_sha256']['masks'][role];image_roles[rel].add('mask')
        for role in ['plan','recipe','render_audit']:
            rel=r[role+'_path'];safe_path(root,rel);assert hashes[rel]==r[role+'_sha256']
        assert r['inserted_count']==len(r['active_instance_tokens'])
        if r['edit_mode']=='none': assert r['paths']['input']==r['paths']['target'] and not r['active_instance_tokens']
        meta=r['camera_metadata']; sd=raw['sample_data'][r['sample_data_token']]
        assert sd['timestamp']==r['timestamp_us'] and sd['width']==1600 and sd['height']==900
        assert sd['ego_pose_token']==meta['ego_pose_token'] and sd['calibrated_sensor_token']==meta['calibrated_sensor_token']
        assert meta['ego_pose_token'] in raw['ego_pose'] and meta['calibrated_sensor_token'] in raw['calibrated_sensor']
        assert meta['sample_data_token']==r['sample_data_token']
    summaries=[]
    for (sid,step,edit),rr in sorted(groups.items()):
        rr.sort(key=lambda r:r['frame_index']);s=seqmap[sid];n=s['length']
        assert s['status']=='verified_complete' and len(rr)==n==s['expected_length']
        assert [r['frame_index'] for r in rr]==list(range(n))
        assert [r['sample_data_token'] for r in rr]==s['sample_data_tokens']
        assert [r['timestamp_us'] for r in rr]==s['timestamps_us']
        assert rr[0]['gap_before']=='sequence_start'
        deltas=[]
        for a,b in zip(rr,rr[1:]):
            assert a['timestamp_us']<b['timestamp_us'];deltas.append(b['timestamp_us']-a['timestamp_us'])
            assert raw['sample_data'][a['sample_data_token']]['next']==b['sample_data_token']
            assert raw['sample_data'][b['sample_data_token']]['prev']==a['sample_data_token']
            assert b['gap_before']=='adjacent_sample_data_next'
        cond=next(c for c in s['conditions'] if c['reconstruction_step']==step and c['edit_mode']==edit)
        assert cond['status']=='complete' and cond['missing_frames']==0 and not cond['gaps'] and cond['completed_frames']==n
        summaries.append({'sequence_id':sid,'condition_id':f'{sid}__step{step}__{edit}','scene':s['scene'],'log_token':s['log_token'],'camera':s['camera'],'research_split':s['research_split'],'reconstruction_step':step,'edit_mode':edit,'length':n,'duration_seconds':(rr[-1]['timestamp_us']-rr[0]['timestamp_us'])/1e6,'min_interval_us':min(deltas),'max_interval_us':max(deltas),'continuous':True,'zero_inserted_frames':sum(not r['active_instance_tokens'] for r in rr),'frames':[r['frame_index'] for r in rr]})
    for p,rr in physical.items():
        assert len(rr)==4 and {(r['reconstruction_step'],r['edit_mode']) for r in rr}=={(5000,'none'),(5000,'multi'),(30000,'none'),(30000,'multi')}
        for k in ['sample_data_token','timestamp_us','camera','scene','research_split']:
            assert len({r[k] for r in rr})==1
        assert len({r['file_sha256']['gt'] for r in rr})==1
    # Hash every published file; identical inode can be safely hashed once.
    inode_paths=collections.defaultdict(list)
    for rel,h in hashes.items():
        p=safe_path(root,rel);st=p.stat();inode_paths[(st.st_dev,st.st_ino)].append((rel,h))
    def check_inode(items):
        rel,h=items[0];got=sha(root/rel)
        assert all(got==expected for _,expected in items), rel
        return (len(items),(root/rel).stat().st_size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        hash_results=list(ex.map(check_inode,inode_paths.values()))
    print('All published SHA256 checked',len(hashes),flush=True)
    # Full decode of all image files referenced by model inputs/GT/masks.
    image_inodes=collections.defaultdict(list)
    for rel,roles in image_roles.items():
        st=(root/rel).stat();image_inodes[(st.st_dev,st.st_ino)].append((rel,roles))
    def check_image(items):
        rel=items[0][0];info=image_info(root/rel)
        assert info['size']==[1600,900],rel
        for name,roles in items:
            if 'mask' in roles: assert info['mode']=='L', name
            if roles & {'input','target','gt'}: assert info['mode']=='RGB',name
            if name=='masks/zero.png': assert info['extrema']==(0,0)
        return len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        decoded=list(ex.map(check_image,image_inodes.values()))
    print('All referenced PNG decoded',sum(decoded),flush=True)
    adapted=[]
    for r in rows:
        keep=['sequence_id','frame_index','scene','log_token','camera','sample_data_token','timestamp_us','research_split','reconstruction_step','edit_mode','width','height','gap_before','checkpoint_path','checkpoint_sha256','active_instance_tokens','asset_bindings','events','source_frame_events','inserted_count','candidate_count','object_visibility','file_sha256']
        a={k:r[k] for k in keep};a['data_version']='long_sequence_demos_v1';a['source_manifest_sha256']=source['manifest_sha256']
        a['condition_id']=f"{r['sequence_id']}__step{r['reconstruction_step']}__{r['edit_mode']}"
        a['paths']={k:str(root/r['paths'][k]) for k in ['input','target','gt']};a['paths']['masks']={k:str(root/v) for k,v in r['paths']['masks'].items()}
        a.update({k:a['paths'][k] for k in ['input','target','gt','masks']});adapted.append(a)
    adapted.sort(key=lambda r:(r['sequence_id'],r['reconstruction_step'],r['edit_mode'],r['frame_index']))
    with open(out/'data_long_v1_frames.jsonl','w') as f:
        for r in adapted:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(out/'data_long_v1_sequences.json',{'data_root':str(root),'frame_manifest':str(out/'data_long_v1_frames.jsonl'),'sequences':summaries})
    result={'status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-t,'source_root':str(root),'source_hashes':{n:sha(root/n) for n in ['README.md','manifest.jsonl','sequence_manifest.jsonl','manifest.schema.json','audit.json','files_sha256.json']},'source_acceptance':source['status'],'row_count':len(rows),'physical_exposures':len(physical),'physical_sequences':len(seqs),'condition_sequences':len(groups),'rows_by_split':dict(collections.Counter(r['research_split'] for r in rows)),'full_published_file_hash_checks':len(hashes),'unique_inodes_hashed':len(inode_paths),'unique_bytes_hashed':sum(n for _,n in hash_results),'referenced_png_paths_decoded':sum(decoded),'unique_png_inodes_decoded':len(image_inodes),'same_exposure_gt_equal_by_verified_sha':True,'official_frozen_sample_data_next_prev_all_verified':True,'split_matches_frozen_research_scene_and_log':True,'limitations':['No long validation sequences in v1. Three test scenes stay test; scene-1081 stays training-domain qualitative.','Only CAM_FRONT and none/multi modes. No single-object mode.','native_actor_alpha is Gaussian ownership contribution, not GT semantic segmentation; pure background cannot be inferred as 1-visible_asset_alpha.','External checkpoint/asset files were not rehashed in this consumer audit; publication audit and content SHA are recorded.'], 'outputs':{'frames_sha256':sha(out/'data_long_v1_frames.jsonl'),'sequence_summary_sha256':sha(out/'data_long_v1_sequences.json')}}
    dump(out/'data_long_v1_audit.json',result)
    return result


def audit_val(out):
    base=pathlib.Path('/mnt/ojc/workplace2'); oldseq=json.load(open(base/'dh_tau/audit/sequences.json'))['splits']['val'];valrows=read_jsonl(base/'dh_moe/audit/val.jsonl'); byid={r['exposure_id']:r for r in valrows}
    tokens={r['sample_data_token'] for r in valrows}
    table=pathlib.Path('/mnt/public_data/nuScenes/v1.0-trainval/sample_data.json')
    raw=table_subset(table,tokens)
    assert len(raw)==len(tokens)
    all_segments=[]; details=[]
    for s in oldseq:
        rr=[byid[x] for x in s['frames']];segs=[[]];gaps=[]
        for j,r in enumerate(rr):
            assert r['split']=='val' and r['scene']==s['scene'] and r['camera']==s['camera']
            assert r['timestamp_us']==raw[r['sample_data_token']]['timestamp']
            if j and raw[rr[j-1]['sample_data_token']]['next']!=r['sample_data_token']:
                gaps.append(j);segs.append([])
            segs[-1].append(r)
        details.append({'sequence_id':s['sequence_id'],'scene':s['scene'],'camera':s['camera'],'declared_length':len(rr),'nonadjacent_before_indices':gaps,'adjacent_segment_lengths':[len(x) for x in segs]})
        for i,seg in enumerate(segs):
            if len(seg)>=5:all_segments.append((s,i,seg))
    # Also audit all accepted validation exposures per camera. A contiguous chain is
    # recorded as a candidate only; original window provenance must remain explicit.
    pools=collections.defaultdict(list)
    for r in valrows:pools[(r['scene'],r['camera'])].append(r)
    pool_segments=[]
    for (scene,cam),rr in pools.items():
        rr.sort(key=lambda r:r['timestamp_us']);segs=[[]]
        for r in rr:
            if segs[-1] and raw[segs[-1][-1]['sample_data_token']]['next']!=r['sample_data_token']:segs.append([])
            segs[-1].append(r)
        pool_segments.extend({'scene':scene,'camera':cam,'length':len(s),'exposure_ids':[r['exposure_id'] for r in s]} for s in segs)
    result={'status':'audited','source_manifest':str(base/'dh_moe/audit/val.jsonl'),'source_manifest_sha256':sha(base/'dh_moe/audit/val.jsonl'),'source_sequences_sha256':sha(base/'dh_tau/audit/sequences.json'),'official_sample_data_table':str(table),'accepted_exposure_count':len(valrows),'old_declared_window_count':len(oldseq),'old_declared_length_distribution':dict(collections.Counter(len(s['frames']) for s in oldseq)),'old_windows_with_nonadjacent_pairs':sum(bool(x['nonadjacent_before_indices']) for x in details),'strict_adjacent_min5_segments_within_old_windows':len(all_segments),'strict_adjacent_segment_max_length_within_old_windows':max(max(x['adjacent_segment_lengths']) for x in details),'all_val_max_physically_adjacent_chain':max(s['length'] for s in pool_segments),'all_val_adjacent_chains_ge5':[s for s in pool_segments if s['length']>=5],'window_details':details,'limitations':['Long-validation feedback degradation and persistence after four-frame queue exit cannot be established from 5-7-frame declared windows.','Any excluded exposure or failed official next link is a real gap; no stitching or silent skipping is allowed.','Only original accepted windows can be adapted without further asset-binding/provenance validation.']}
    dump(out/'data_val_continuity_audit.json',result)
    # Strict index for any complete accepted windows surviving adjacency verification.
    adapted=[]
    scene_logs=json.load(open(base/'dh_moe/audit/scene_logs.json'))
    for s,segid,rr in all_segments:
        for i,r in enumerate(rr):
            a={'sequence_id':s['sequence_id']+f'_adj{segid}','frame_index':i,'scene':r['scene'],'log_token':scene_logs[r['scene']],'camera':r['camera'],'sample_data_token':r['sample_data_token'],'timestamp_us':r['timestamp_us'],'research_split':'val','reconstruction_step':30000,'edit_mode':'multi' if len(s['instance_tokens'])>1 else 'single','active_instance_tokens':s['instance_tokens'],'source_window_id':s['source_window_id'],'data_version':'production_fd16d868f91f8388','gap_before':'sequence_start' if i==0 else 'adjacent_sample_data_next','paths':{k:r['paths'][k] for k in ['input','target','gt']},'source_exposure_id':r['exposure_id'],'file_sha256':{k:v['sha256'] for k,v in r['files'].items()}}
            a['paths']['masks']={'alpha':r['paths']['mask']};a.update(a['paths']);a['condition_id']=f"{a['sequence_id']}__step30000__{a['edit_mode']}";adapted.append(a)
    with open(out/'data_val_strict_frames.jsonl','w') as f:
        for r in adapted:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('Validation continuity', {k:v for k,v in result.items() if k not in ['window_details','all_val_adjacent_chains_ge5']},flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path('/mnt/ojc/workplace2/dataset/long_sequence_demos/versions/v1'));p.add_argument('--out',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/'audit');p.add_argument('--workers',type=int,default=8);p.add_argument('--only',choices=['long','val','all'],default='all');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.only in ['long','all']:
        r=audit_long(args.root,args.out,args.workers);print(json.dumps(r,ensure_ascii=False),flush=True)
    if args.only in ['val','all']:audit_val(args.out)
if __name__=='__main__':main()
