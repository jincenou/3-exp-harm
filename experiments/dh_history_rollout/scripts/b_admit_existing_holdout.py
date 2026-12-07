"""Audit existing unedited SplatAD sequences without rendering or altering data.

Selection is metadata-only, before B model outputs: two longest independent logs
become B-only validation extensions; next five logs form untouched test candidates.
Original A/train/val/test manifests remain unchanged.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw
from audit_data import table_subset

PROJECT=Path(__file__).resolve().parents[1]
OUT=PROJECT/'b_experiment'
SOURCE=(PROJECT.parent/'dataset/old/current').resolve()
PAIR=PROJECT.parent/'splatad_pair/experiments/full_frame_20261124'
SELECTION=[('val','scene-0194','CAM_FRONT'),('val','scene-1109','CAM_FRONT'),
    ('test','scene-1044','CAM_FRONT_RIGHT'),('test','scene-0555','CAM_FRONT_LEFT'),
    ('test','scene-0905','CAM_FRONT'),('test','scene-0519','CAM_BACK_RIGHT'),('test','scene-0024','CAM_FRONT_LEFT')]

def rows(p):return [json.loads(l) for l in Path(p).open() if l.strip()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if p.exists() and p.read_text()!=text:raise FileExistsError(p)
    p.write_text(text)

def main():
    records=rows(SOURCE/'metadata/exposures.jsonl');groups=rows(SOURCE/'metadata/groups.jsonl')
    lookup=defaultdict(list)
    for group in groups:
        for view in group['views']:lookup[view['exposure_id']].append(group)
    scenes={r['name']:r for r in json.loads(Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json').read_text())}
    inv=json.loads((PROJECT/'audit/training_inventory.json').read_text())
    prior_logs={role:set(inv['frozen_split_sources'][role]['logs']) for role in ['train','val','test']}
    selected_logs=[scenes[scene]['log_token'] for _,scene,_ in SELECTION]
    assert len(selected_logs)==len(set(selected_logs))
    assert not set(selected_logs).intersection(set.union(*prior_logs.values()))
    chosen=[r for r in records if (r['scene'],r['camera']) in {(s,c) for _,s,c in SELECTION}]
    tokens={r['sample_data_token'] for r in chosen}
    cache=OUT/'audit/holdout_selected_raw.json'
    if cache.exists():raw=json.loads(cache.read_text());assert set(raw)==tokens
    else:
        full=table_subset(Path('/mnt/public_data/nuScenes/v1.0-trainval/sample_data.json'),tokens)
        raw={k:{name:v[name] for name in ['token','next','prev','timestamp','filename']} for k,v in full.items()}
        assert len(raw)==len(tokens);write(cache,raw)
    selection={'selection':SELECTION,'source':str(SOURCE),'source_manifest_sha256':sha(SOURCE/'metadata/exposures.jsonl'),
        'selection_basis':'Longest available true-next chain in distinct logs excluded from all original research splits; primary front camera preferred when tied. No model output examined. New B-only roles do not alter original A splits.',
        'condition':'unedited target render to physical GT only; edited input not used; no 5k counterpart claimed','original_log_overlap':[],'new_logs':selected_logs}
    write(OUT/'configs/holdout_extension_selection.json',selection)
    output=[];evidence=[];checked={}
    for split,scene,camera in SELECTION:
        candidates=[r for r in chosen if (r['scene'],r['camera'])==(scene,camera)]
        mapping={}
        for r in candidates:
            key=r['sample_data_token']
            if key in mapping:
                assert all(mapping[key]['files'][f]['sha256']==r['files'][f]['sha256'] for f in ['target','gt'])
            mapping.setdefault(key,r)
        segments=[];current=[]
        for r in sorted(mapping.values(),key=lambda x:x['timestamp_us']):
            token=r['sample_data_token'];assert r['timestamp_us']==raw[token]['timestamp']
            if current and raw[current[-1]['sample_data_token']]['next']!=token:segments.append(current);current=[]
            current.append(r)
        if current:segments.append(current)
        seg=max(segments,key=lambda s:(len(s),-s[0]['timestamp_us']))
        seq=f"Bext_{scene}_{camera}_{seg[0]['timestamp_us']}_{seg[-1]['timestamp_us']}"
        origins=[PAIR/'scenes'/scene/'training_result.json',PAIR/'extensions/complex_environment30_20261125/scenes'/scene/'training_result.json']
        producer=next(p for p in origins if p.exists());production=json.loads(producer.read_text())
        checkpoint=Path(production['checkpoint'])
        assert checkpoint.name=='step-000030000.ckpt'
        identities=set();audit_paths=set()
        for i,r in enumerate(seg):
            group=sorted(lookup[r['exposure_id']],key=lambda g:g['group_id'])[0]
            audit=SOURCE/group['audit'];assert sha(audit)==group['audit_sha256']
            data=json.loads(audit.read_text());identity=data['recipe']['scene_identity']
            identities.add(json.dumps(identity,sort_keys=True));audit_paths.add(str(audit))
            assert group['supervision']['target']=='unedited reconstruction reference'
            for role in ['target','gt']:
                path=SOURCE/r['files'][role]['path'];digest=r['files'][role]['sha256']
                if str(path) not in checked:
                    assert sha(path)==digest
                    with Image.open(path) as im:im.load();assert im.mode=='RGB' and im.size==(1600,900)
                    checked[str(path)]=digest
            assert len(identities)==1,f'Renderer changed within {scene}'
            output.append({'sequence_id':seq,'frame_index':i,'scene':scene,'log_token':scenes[scene]['log_token'],'camera':camera,
                'sample_data_token':r['sample_data_token'],'timestamp_us':r['timestamp_us'],'research_split':split,
                'split_scope':'B_only_extension_v1','reconstruction_step':30000,'edit_mode':'none','inserted_count':0,
                'active_instance_tokens':[],'asset_bindings':{},'events':[],'gap_before':False,
                'paths':{'input':str(SOURCE/r['files']['target']['path']),'target':str(SOURCE/r['files']['target']['path']),'gt':str(SOURCE/r['files']['gt']['path']),'masks':{}},
                'file_sha256':{'input':r['files']['target']['sha256'],'target':r['files']['target']['sha256'],'gt':r['files']['gt']['sha256']},
                'source_exposure_id':r['exposure_id'],'source_group_id':group['group_id'],'renderer_identity':identity,
                'original_GT_filename':raw[r['sample_data_token']]['filename'],'original_next':raw[r['sample_data_token']]['next']})
        identity=json.loads(next(iter(identities)))
        checkpoint_rehashed=False
        if checkpoint.exists():assert sha(checkpoint)==identity['checkpoint_sha256'];checkpoint_rehashed=True
        evidence.append({'sequence_id':seq,'scene':scene,'split':split,'camera':camera,'log_token':scenes[scene]['log_token'],
            'frames':len(seg),'seconds':(seg[-1]['timestamp_us']-seg[0]['timestamp_us'])/1e6,'renderer_identity':identity,
            'producer_record':str(producer),'producer_record_sha256':sha(producer),'checkpoint':str(checkpoint),
            'checkpoint_rehashed_now':checkpoint_rehashed,'step_evidence':'Producer record points to step-000030000.ckpt; retained publication audit carries checkpoint SHA. Missing historical checkpoints are not reconstructed.',
            'audit_files_verified':len(audit_paths),'image_quality_status':'pending_visual_input_GT_review' if split=='val' else 'sealed_test_candidates_no_model_outputs_examined'})
        if split=='val':
            # Raw input/GT only: no model output is used to admit or pick scenes.
            indexes=[round(j*(len(seg)-1)/7) for j in range(8)]
            sheet=Image.new('RGB',(800,8*250),'white');draw=ImageDraw.Draw(sheet)
            for j,index in enumerate(indexes):
                draw.text((8,j*250+4),f'{scene} frame {index}: reconstruction | GT',fill='black')
                for k,role in enumerate(['target','gt']):
                    with Image.open(SOURCE/seg[index]['files'][role]['path']) as im:
                        sheet.paste(im.resize((400,225),Image.Resampling.LANCZOS),(k*400,j*250+22))
            dest=OUT/'review'/f'{scene}_raw_contact.png';dest.parent.mkdir(exist_ok=True);sheet.save(dest)
    out=OUT/'data/holdout_extension_candidate.jsonl'
    text=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in output)
    if out.exists() and out.read_text()!=text:raise FileExistsError(out)
    out.write_text(text)
    write(OUT/'audit/holdout_extension_files.json',{'status':'file_and_metadata_checks_passed_visual_val_review_pending','sequences':evidence,
        'unique_images_rehashed_and_decoded':len(checked),'manifest_sha256':sha(out),'original_source_version':str(SOURCE),
        'scope':'Only existing unedited 30k target renders; no image synthesis, no altered source data or prior splits; five independent new test logs sealed before model evaluation.'})
    print(json.dumps(evidence,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
