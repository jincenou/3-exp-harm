"""Verify existing completed caches and prepare output-independent asset references."""
from collections import Counter
import json
import shutil
import numpy as np
from PIL import Image
from .common import ROOT, WORK, sha, lines, read_json, save_json, FID_WEIGHTS
from .seven_metrics import RUN, OUT, CLASSES, projected_box

DATA=WORK/'dataset/long_sequence_demos/versions/v1'
LONG=ROOT/'runs/shared_long_512x288_20261205'
EXT=ROOT/'runs/shared_extensions_512x288_20261205'


def write_lines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'protocol.yaml').exists(), 'Frozen protocol already exists; do not rewrite preparation'
    base=lines(LONG/'methods/official_A0/scoring_manifest.jsonl')
    assert len(base)==2732 and len({r['id'] for r in base})==2732
    candidates=[LONG/'methods'/f'{w}_A{k}' for w in ('official','trained3000') for k in range(4)]
    candidates += [ROOT/'runs/shared_moe_512x288_20261205/methods'/f'moe_B{k}' for k in (1,2,3)]
    candidates += [ROOT/'runs/rank_20261205/shared_512'/k for k in ('U','static','strength','rank')]
    manifests=[]; inventory=[]; common_rgb=None; sources={}; checked_weights={}
    for directory in candidates:
        card=read_json(directory/'model_card.json'); model=card['model_id']
        manifest=directory/'scoring_manifest.jsonl'; rows=lines(manifest)
        assert [r['id'] for r in rows]==[r['id'] for r in base],model
        for r,b in zip(rows,base):
            for key in ('id','scene','log_token','split','cohort','quality','frame_index','timestamp_us','camera','sample_data_token'):
                assert r[key]==b[key],(model,key)
            for role in ('input','gt'): assert r['paths'][role]==b['paths'][role] and r['sha256'][role]==b['sha256'][role]
        assert card['inference']['size_wh']==[512,288] and card['inference']['timestep']==250
        core=directory/'scores'; summary=read_json(core/'summary.json'); cfg=read_json(core/'protocol.json')
        assert summary['status']=='complete' and summary['protocol_sha256']==sha(core/'protocol.json')
        assert cfg['manifest_sha256']==sha(manifest) and cfg['model_card_sha256']==sha(directory/'model_card.json')
        assert summary['features_sha256']==sha(core/'features.npz')
        with np.load(core/'features.npz',allow_pickle=False) as f:
            assert f['ids'].tolist()==[r['id'] for r in rows]
            hashes=f['rgb_sha256'].copy()
            if common_rgb is None: common_rgb=hashes[:,:2]
            else: np.testing.assert_array_equal(common_rgb,hashes[:,:2])
        ext=EXT/'methods'/model if directory.parent==LONG/'methods' else directory/'extensions'
        e=read_json(ext/'summary.json'); assert e['status']=='complete'
        assert e['identity']['manifest_sha256']==sha(manifest)
        assert e['identity']['core_summary_sha256']==sha(core/'summary.json')
        assert e['identity']['clips_sha256']==sha(EXT/'clips.jsonl')
        assert e['identity']['extension_protocol_sha256']==sha(EXT/'protocol.json')
        for name in ('lpips.npz','fvd.npz'): assert sha(ext/name)==e['artifact_sha256'][name]
        for w in card['checkpoints']:
            if w['path'] not in checked_weights:
                p=ROOT/w['path']; checked_weights[w['path']]={'expected':w['sha256'],'available':p.exists()}
                if p.exists():
                    actual=sha(p); assert actual==w['sha256']; checked_weights[w['path']]['actual']=actual
        for r,h in zip(rows,hashes):
            r['rgb_sha256']=dict(zip(('gt','input','prediction'),map(str,h)))
        manifests.append((model,rows))
        inventory.append({'model_id':model,'directory':str(directory),'core':str(core),'extensions':str(ext),
            'model_card':card,'model_card_sha256':sha(directory/'model_card.json'),'manifest_sha256':sha(manifest),
            'core_summary_sha256':sha(core/'summary.json'),'core_features_sha256':sha(core/'features.npz'),
            'extensions_summary_sha256':sha(ext/'summary.json'),'lpips_sha256':sha(ext/'lpips.npz'),'fvd_sha256':sha(ext/'fvd.npz')})
        print('CACHE_VERIFIED',model,flush=True)
    merged=[]
    for i,b in enumerate(base):
        row={k:v for k,v in b.items() if k not in ('paths','sha256','box','common_box','asset_valid')}
        row['paths']={k:b['paths'][k] for k in ('gt','input')}
        row['sha256']={k:b['sha256'][k] for k in ('gt','input')}
        row['rgb_sha256']=dict(zip(('gt','input'),map(str,common_rgb[i])))
        row['predictions']={m:{'path':rs[i]['paths']['prediction'],'sha256':rs[i]['sha256']['prediction'],
                              'rgb_sha256':rs[i]['rgb_sha256']['prediction']} for m,rs in manifests}
        merged.append(row)
    write_lines(OUT/'evaluation_manifest.jsonl',merged)
    save_json(OUT/'methods.json',inventory); save_json(RUN/'audit/model_weights.json',checked_weights)
    shutil.copyfile(EXT/'clips.jsonl',OUT/'clips.jsonl')
    full=lines(DATA/'manifest.jsonl')
    source={(r['scene'],r['frame_index'],r['reconstruction_step'],r['edit_mode']):r for r in full}
    raw=Path('/mnt/public_data/nuScenes/v1.0-trainval')
    categories={r['token']:r['name'] for r in read_json(raw/'category.json')}
    classes={r['token']:categories[r['category_token']] for r in read_json(raw/'instance.json')}
    asset_rows=[]; rejected=[]; unique=set()
    for i,row in enumerate(merged):
        if row['cohort']!='long_multi': continue
        sr=source[(row['scene'],row['frame_index'],int(row['quality'][:-1])*1000,'multi')]
        other=source[(row['scene'],row['frame_index'],5000 if sr['reconstruction_step']==30000 else 30000,'multi')]
        assert sr['sample_data_token']==row['sample_data_token'] and sr['timestamp_us']==row['timestamp_us']
        assert sr['file_sha256']['gt']==row['sha256']['gt'] and sr['file_sha256']['input']==row['sha256']['input']
        for token in sorted(set(sr['active_instance_tokens'])|set(other['active_instance_tokens'])):
            info={'record_id':row['id'],'instance_token':token}; masks=[]; vis=[]; boxes=[]; reason=None
            for s in (sr,other):
                if token not in s['active_instance_tokens']: reason='not_active_in_both_qualities'; break
                binding=s['asset_bindings'][token]; obs=binding['source_observation']
                assert obs['instance_token']==token and obs['scene_id']==row['scene']
                assert obs['production_identity']['status']=='matched' and binding['registration'] is None
                assert 'no jitter' in binding['geometry_basis']
                unique.add(binding['asset_id'])
                label=CLASSES.get(classes[token])
                if label is None: reason='non_vehicle_category'; break
                mk='instance_'+token+'_alpha'; path=DATA/s['paths']['masks'][mk]
                assert sha(path)==s['file_sha256']['masks'][mk]
                mask=np.asarray(Image.open(path).convert('L'))>=128; ys,xs=np.where(mask)
                visibility=next(v for v in s['object_visibility'] if v['instance_token']==token)
                masks.append({'path':str(path),'sha256':sha(path),'native_pixels':int(mask.sum())}); vis.append(visibility['visible_fraction'])
                if len(xs)==0: reason='no_alpha128_pixels'; break
                box=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],np.float64)
                if min((box[2:]-box[:2])*.32)<4 or mask.sum()*.32**2<16: reason='small_asset_below_4px_side_or_16px_area'; break
                if visibility['visible_fraction']<.1: reason='visible_fraction_below_0.1'; break
                boxes.append(box)
            if reason:
                rejected.append(dict(info,reason=reason)); continue
            union=np.r_[np.min(boxes,axis=0)[:2],np.max(boxes,axis=0)[2:]]
            pad=(union[2:]-union[:2])*.15; union[:2]-=pad; union[2:]+=pad
            union[[0,2]]=np.clip(union[[0,2]],0,1600)*.32; union[[1,3]]=np.clip(union[[1,3]],0,900)*.32
            crop=np.r_[np.floor(union[:2]),np.ceil(union[2:])].astype(int).tolist()
            geometry=projected_box(sr,token); alternate=projected_box(other,token)
            if geometry is not None and alternate is not None: np.testing.assert_allclose(geometry,alternate,atol=.05,rtol=0)
            eligible=geometry is not None and alternate is not None and min(vis)>=.5 and min(np.array(geometry)[2:]-np.array(geometry)[:2])>=4
            asset_rows.append(dict(info,id=row['id']+'/'+token,row_index=i,scene=row['scene'],quality=row['quality'],
                asset_id=sr['asset_bindings'][token]['asset_id'],category=classes[token],label=label,crop=crop,
                masks=masks,visible_fractions=vis,geometry_box=geometry,geometry_valid=bool(eligible),
                geometry_exclusion=None if eligible else 'visibility_below_0.5_or_invalid_small_projected_box',
                geometry_source={'world_from_asset':sr['world_transforms'][token],
                    'box_from_asset':sr['asset_bindings'][token]['box_from_asset'],
                    'dimensions_wlh':sr['asset_bindings'][token]['native_dimensions_wlh'],'camera':sr['camera_metadata']},
                reference={'path':row['paths']['gt'],'sha256':row['sha256']['gt'],'type':'same_exposure_native_instance_reinsertion'}))
        if i%200==0: print('ASSET_PREPARE',i,len(asset_rows),flush=True)
    write_lines(OUT/'assets.jsonl',asset_rows); write_lines(OUT/'excluded_assets.jsonl',rejected)
    counts=Counter((r['quality'],r['geometry_valid']) for r in asset_rows)
    save_json(RUN/'audit/preparation.json',{'status':'prepared_not_yet_frozen','methods':len(inventory),'frames':len(merged),
        'unique_assets':len(unique),'asset_counts':{str(k):v for k,v in counts.items()},'excluded':dict(Counter(r['reason'] for r in rejected)),
        'source_manifest':str(DATA/'manifest.jsonl'),'source_manifest_sha256':sha(DATA/'manifest.jsonl'),
        'category_sha256':sha(raw/'category.json'),'instance_sha256':sha(raw/'instance.json')})
    print('PREPARED',len(merged),len(asset_rows),dict(counts),flush=True)


if __name__=='__main__':
    from pathlib import Path
    main()
