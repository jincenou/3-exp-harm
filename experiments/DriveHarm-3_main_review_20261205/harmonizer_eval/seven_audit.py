"""Independent checks of published statistics, correspondence, and media delivery."""
import json
from collections import Counter
from pathlib import Path
import subprocess
import numpy as np
import torch
from PIL import Image
from .common import ROOT, sha, lines, read_json, save_json
from .seven_metrics import RUN, OUT, configure, temporal
from .seven_worker import pixels, verify_protocol


def main():
    configure();token=verify_protocol();summary=read_json(OUT/'metrics_summary.json');methods=summary['methods']
    assert len(methods)==16 and summary['protocol_sha256']==token
    rows=lines(OUT/'evaluation_manifest.jsonl');assets=lines(OUT/'assets.jsonl');clips=lines(OUT/'clips.jsonl')
    groups=Counter('/'.join((r['cohort'],r['split'],r['quality'])) for r in rows);assert set(groups.values())=={683}
    assert len({r['id'] for r in rows})==2732 and len({r['sample_data_token'] for r in rows})==683
    assert len(clips)==144 and len({k for c in clips for k in c['record_ids']})==2304
    by_id={r['id']:i for i,r in enumerate(rows)}
    for c in clips:
        assert len(c['record_ids'])==16 and len(set(c['record_ids']))==16
        seq=[rows[by_id[k]] for k in c['record_ids']]
        assert len({(r['source_sequence'],r['camera'],r['cohort'],r['quality']) for r in seq})==1
        assert [r['frame_index'] for r in seq]==list(range(seq[0]['frame_index'],seq[0]['frame_index']+16))
        assert np.all((np.diff([r['timestamp_us'] for r in seq])>0)&(np.diff([r['timestamp_us'] for r in seq])<=125000))
    for quality in ('30k','5k'):
        selected=[a for a in assets if a['quality']==quality]
        assert len(selected)==2053 and sum(a['geometry_valid'] for a in selected)==1533
    source=read_json(OUT/'methods.json');registry={r['model_id']:r for r in source}
    incoming=np.load(RUN/'methods/Input/features.npz',allow_pickle=False)['dino_features'].astype(np.float64)
    incoming/=np.linalg.norm(incoming,axis=1,keepdims=True)
    clip_sample=[]
    for condition in groups:
        for scene in sorted({r['scene'] for r in rows}):
            clip_sample.append(next(i for i,c in enumerate(clips) if c['scene']==scene and '/'.join((c['cohort'],c['split'],c['quality']))==condition))
    receipts={};checks=Counter();stats_errors=[]
    for method in ['GT']+methods:
        d=RUN/'methods'/method;receipt=read_json(d/'complete.json');assert receipt['status']=='complete' and receipt['protocol_sha256']==token
        assert receipt['verified_rgb_frames']==2732 and receipt['assets']==4106 and receipt['geometry_references']==3066
        for name,expected in receipt['artifacts'].items():assert sha(d/name)==expected
        receipts[method]=sha(d/'complete.json')
        f=np.load(d/'features.npz',allow_pickle=False)
        assert f['ids'].tolist()==[r['id'] for r in rows] and f['asset_ids'].tolist()==[a['id'] for a in assets]
        assert np.isfinite(f['asset_features']).all()
        detection=lines(d/'detections.jsonl');seen=set();asset_lookup={a['id']:i for i,a in enumerate(assets)}
        for record in detection:
            used=[]
            for aid,j,value in zip(record['reference_ids'],record['matched_detection_indices'],record['ious']):
                assert aid not in seen;seen.add(aid);a=assets[asset_lookup[aid]];assert a['geometry_valid']
                assert value==float(f['geometry_iou'][asset_lookup[aid]])
                if j==-1:assert value==0;continue
                assert j not in used;used.append(j);pred=record['detections'][j]
                assert pred['label']==a['label'] and pred['score']>=.5
                b=a['geometry_box'];c=pred['box']
                area=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))
                union=(b[2]-b[0])*(b[3]-b[1])+(c[2]-c[0])*(c[3]-c[1])-area
                assert abs(value-area/union)<1e-12;checks['geometry_matched_pairs_checked']+=1
        assert len(seen)==3066;checks['geometry_reference_instances_checked']+=len(seen)
        if method=='GT':continue
        feats=f['dino_features'].astype(np.float64);feats/=np.linalg.norm(feats,axis=1,keepdims=True)
        cosine=np.clip((feats*incoming).sum(1),-1,1)
        reg=registry['official_A0'] if method=='Input' else registry[method];col=0 if method=='Input' else 1
        lp=np.load(reg['extensions']+'/lpips.npz',allow_pickle=False)['distances'][:,col]
        core=read_json(reg['core']+'/summary.json');extension=read_json(reg['extensions']+'/summary.json')
        for condition in groups:
            selected=[i for i,r in enumerate(rows) if '/'.join((r['cohort'],r['split'],r['quality']))==condition]
            vals=summary['groups'][condition][method];scenes=sorted({rows[i]['scene'] for i in selected})
            for key,vector in (('DINO',cosine),('LPIPS',lp.astype(np.float64))):
                avg=float(np.mean([np.mean([vector[i] for i in selected if rows[i]['scene']==scene]) for scene in scenes]))
                assert abs(avg-vals[key])<1e-12
            assert vals['FID']==core['groups'][condition]['fid'][col] and vals['FVD']==extension['groups'][condition]['fvd']['values'][col]
            ci=[i for i,c in enumerate(clips) if '/'.join((c['cohort'],c['split'],c['quality']))==condition]
            assert abs(float(f['temporal'][ci].mean())-vals['Temporal'])<1e-12
            if 'multi' in condition:
                ai=[i for i,a in enumerate(assets) if a['quality']==condition.split('/')[-1] and a['geometry_valid']]
                assert abs(100*(1-f['geometry_iou'][ai].mean())-vals['Geometry'])<1e-12
            else:assert vals['Geometry'] is None and vals['FID-A*'] is None
            checks['method_condition_statistics_checked']+=1
        for ci in clip_sample:
            sequence=[np.asarray(pixels(rows[by_id[k]],method)) for k in clips[ci]['record_ids']]
            assert abs(temporal(sequence)-float(f['temporal'][ci]))<1e-12;checks['temporal_clips_recomputed']+=1
        # Independent sample-space nuclear-norm formula, not the covariance eigensolver.
        if method in ('Input','official_A3'):
            ai=[i for i,a in enumerate(assets) if a['quality']=='30k']
            g=np.load(RUN/'methods/GT/features.npz',allow_pickle=False)
            x=torch.tensor(g['asset_features'][ai],dtype=torch.float64,device='cuda')
            y=torch.tensor(f['asset_features'][ai],dtype=torch.float64,device='cuda')
            xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
            independent=float((xm-ym).square().sum()+(xc.square().sum()+yc.square().sum()-2*torch.linalg.svdvals(xc@yc.T).sum())/(len(x)-1))
            error=abs(independent-summary['groups']['long_multi/test/30k'][method]['FID-A*']);assert error<1e-4
            stats_errors.append({'method':method,'full_set_nuclear_norm_fid_abs_error':error})
        print('AUDIT_METHOD',method,flush=True)
    # Verify media coverage and actual encoded stream, not just filenames.
    media=read_json(RUN/'media/index.json');assert len(media)==9;streams=[]
    probe='/mnt/ojc/miniconda3/envs/qwen35_vlm/bin/ffprobe'
    for item in media:
        p=Path(item['path']);assert sha(p)==item['sha256']
        info=json.loads(subprocess.check_output([probe,'-v','error','-count_frames','-select_streams','v:0','-show_entries',
            'stream=codec_name,pix_fmt,width,height,nb_read_frames:format=duration','-of','json',str(p)]))
        stream=info['streams'][0];assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
        assert [stream['width'],stream['height']]==item['display_size'] and int(stream['nb_read_frames'])==item['frames']
        stamps=item['identity']['timestamps_us'];expected=(stamps[-1]-stamps[0]+stamps[-1]-stamps[-2])/1e6
        assert abs(float(info['format']['duration'])-expected)<.005
        streams.append({'file':p.name,'stream':info})
    for p in (RUN/'media').glob('*_frame*.png'):
        with Image.open(p) as im:assert im.mode=='RGB' and im.getpixel((0,0))==(255,255,255)
    assert read_json(RUN/'queue.json')['status']=='features_complete'
    save_json(RUN/'audit/final_integrity.json',{'status':'passed','protocol_sha256':token,'methods_in_table':16,'feature_jobs':17,
        'counts':dict(checks),'independent_fid_checks':stats_errors,'receipts':receipts,'media_streams':streams,
        'manifest_sha256':sha(OUT/'evaluation_manifest.jsonl'),'summary_sha256':sha(OUT/'metrics_summary.json'),
        'report_sha256':sha(OUT/'evaluation_report.md'),'auditor_source_sha256':sha(Path(__file__)),
        'ffprobe':{'path':probe,'sha256':sha(probe)},
        'scope':'seven-metric scoring and media integrity; not proof that conditional Self-Rollout training completed'})
    print('SEVEN_FINAL_INTEGRITY_PASSED',flush=True)


if __name__=='__main__':main()
