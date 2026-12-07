"""Shared LPIPS/FVD extensions on exact, already-core-scored 512x288 PNGs."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import numpy as np
import torch
from PIL import Image
from .common import ROOT, Path, WH, lines, read_json, save_json, sha, digest, image
from .extension_metrics import LPIPSVGG, AuthorI3D, verify_weights
from .statistics import fid, scene_weights, interval
from .score_predictions import validate_manifest

PROFILE=ROOT/'runs/shared_extensions_512x288_20261205'


def npz_write(path,**values):
    temporary=path.with_suffix('.part')
    with temporary.open('wb') as f:np.savez_compressed(f,**values)
    temporary.replace(path)


def pixels(row,role,expected_rgb):
    if role=='prediction':
        assert sha(row['paths'][role])==row['sha256'][role]
        with Image.open(row['paths'][role]) as p:
            assert p.format=='PNG' and p.mode=='RGB' and p.size==WH
            array=np.asarray(p).copy()
    else:array=np.asarray(image(row['paths'][role],row['sha256'][role])).copy()
    assert hashlib.sha256(array.tobytes()).hexdigest()==expected_rgb
    return array


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--core-scores',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--clips',type=Path,default=PROFILE/'clips.jsonl');a=p.parse_args()
    cfg=read_json(PROFILE/'protocol.json');verify_weights()
    for name,expected in cfg['source_sha256'].items():assert sha(ROOT/name)==expected,name
    assert sha(PROFILE/'preflight.json')==cfg['preflight_sha256'] and sha(a.clips)==cfg['clips_sha256']
    rows=lines(a.manifest);validate_manifest(rows);clips=lines(a.clips)
    core=read_json(a.core_scores/'summary.json');core_cfg=read_json(a.core_scores/'protocol.json')
    assert core['status']=='complete' and core['protocol_sha256']==sha(a.core_scores/'protocol.json')
    assert core_cfg['manifest_sha256']==sha(a.manifest) and core['features_sha256']==sha(a.core_scores/'features.npz')
    with np.load(a.core_scores/'features.npz',allow_pickle=False) as cache:
        assert cache['ids'].tolist()==[r['id'] for r in rows];rgb=cache['rgb_sha256'].copy()
    by_id={r['id']:i for i,r in enumerate(rows)}
    assert all(set(c['record_ids'])<=set(by_id) for c in clips)
    for c in clips:
        assert len(c['record_ids'])==16
        for key in c['record_ids']:
            r=rows[by_id[key]]
            assert all(r[k]==c[k] for k in ('scene','log_token','camera','cohort','quality','split'))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    handle=(out/'worker.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={'extension_protocol_sha256':sha(PROFILE/'protocol.json'),'manifest_sha256':sha(a.manifest),
              'core_summary_sha256':sha(a.core_scores/'summary.json'),'clips_sha256':sha(a.clips)}
    token=digest(identity);receipt=out/'summary.json'
    if receipt.exists():
        old=read_json(receipt);assert old['identity']==identity and old['status']=='complete'
        for name,expected in old['artifact_sha256'].items():assert sha(out/name)==expected
        print('EXTENSION_SCORES_EXISTING_PRESERVED',out,flush=True);return
    header=out/'identity.json'
    if header.exists():assert read_json(header)==identity
    else:save_json(header,identity)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    # Every partial cache is bound to the full committed source and pixel identities.
    distances=np.full((len(rows),2),np.nan,np.float32);checkpoint=out/'lpips.progress.npz';completed=0
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as cache:
            assert str(cache['identity'])==token;completed=int(cache['completed']);distances[:completed]=cache['distances'][:completed]
        assert 0<=completed<=len(rows) and np.isfinite(distances[:completed]).all()
    model=LPIPSVGG()
    for i,row in enumerate(rows):
        if i<completed:continue
        gt=pixels(row,'gt',rgb[i,0]);source=pixels(row,'input',rgb[i,1]);pred=pixels(row,'prediction',rgb[i,2])
        distances[i]=[model(source,gt),model(pred,gt)]
        if (i+1)%100==0 or i==len(rows)-1:
            npz_write(checkpoint,identity=np.asarray(token),completed=np.asarray(i+1),distances=distances)
            print('EXTENSION_LPIPS_PROGRESS',i+1,len(rows),flush=True)
    del model;torch.cuda.empty_cache()
    npz_write(out/'lpips.npz',ids=np.array([r['id'] for r in rows]),distances=distances)
    detector=AuthorI3D();fvds=[];cache_dir=PROFILE/'fvd_pixel_cache';cache_dir.mkdir(exist_ok=True)
    for i,clip in enumerate(clips):
        indices=[by_id[key] for key in clip['record_ids']];features=[]
        for col,role in enumerate(('gt','input','prediction')):
            key=digest({'protocol':identity['extension_protocol_sha256'],'ordered_rgb':[str(rgb[k,col]) for k in indices]})
            target=cache_dir/(key+'.npz');note=target.with_suffix('.json')
            with target.with_suffix('.lock').open('w') as cache_lock:
                fcntl.flock(cache_lock,fcntl.LOCK_EX)
                if note.exists():
                    audit=read_json(note);assert audit['key']==key and audit['sha256']==sha(target)
                    with np.load(target,allow_pickle=False) as cached:value=cached['features'].copy()
                else:
                    frames=np.stack([pixels(rows[k],role,rgb[k,col]) for k in indices]);value=detector(frames)
                    npz_write(target,features=value);save_json(note,{'key':key,'sha256':sha(target)})
            assert value.shape==(400,) and np.isfinite(value).all();features.append(value)
        fvds.append(np.stack(features))
        if (i+1)%12==0 or i==len(clips)-1:print('EXTENSION_FVD_PROGRESS',i+1,len(clips),flush=True)
    f=np.stack(fvds);npz_write(out/'fvd.npz',ids=np.array([c['id'] for c in clips]),features=f)
    del detector;torch.cuda.empty_cache()
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups['/'.join((row['cohort'],row['split'],row['quality']))].append(i)
    results={};artifacts=['lpips.npz','fvd.npz']
    for name,indices in groups.items():
        rs=[rows[i] for i in indices];d=distances[indices].astype(np.float64);scenes=sorted({r['scene'] for r in rs});codes=np.array([scenes.index(r['scene']) for r in rs])
        selected=[i for i,c in enumerate(clips) if '/'.join((c['cohort'],c['split'],c['quality']))==name]
        assert len(selected)==36;features=f[selected];clip_codes=np.array([scenes.index(clips[i]['scene']) for i in selected])
        means=np.stack([d[codes==j].mean(0) for j in range(len(scenes))]);draws=scene_weights(len(scenes),0)
        unique,inverse=np.unique(draws,axis=0,return_inverse=True)
        bf,br,bs=[],[],[]
        for counts in unique:
            bf.append(fid(features[:,0],features[:,1:].transpose(1,0,2),counts=counts[clip_codes]))
            w=counts[codes];br.append((d*w[:,None]).sum(0)/w.sum());bs.append((means*counts[:,None]).sum(0)/counts.sum())
        bf=np.array(bf)[inverse];br=np.array(br)[inverse];bs=np.array(bs)[inverse]
        filename='bootstrap_'+hashlib.sha256(name.encode()).hexdigest()[:16]+'.npz'
        npz_write(out/filename,scenes=np.array(scenes),scene_draw_counts=draws,fvd=bf,lpips_record=br,lpips_scene_equal=bs);artifacts.append(filename)
        results[name]={'n':len(rs),'scenes':len(scenes),'logs':len({r['log_token'] for r in rs}),'order':['input','prediction'],
            'lpips':{'scene_equal_mean':means.mean(0).tolist(),'record_mean':d.mean(0).tolist(),'per_scene':dict(zip(scenes,means.tolist())),
                     'scene_equal_ci':interval(bs),'record_mean_ci':interval(br),'prediction_minus_input_scene_equal_ci':interval(bs[:,1]-bs[:,0])},
            'fvd':{'clips':len(selected),'frames':16,'features':400,'values':fid(features[:,0],features[:,1:].transpose(1,0,2)).tolist(),
                   'ci':interval(bf),'prediction_minus_input_ci':interval(bf[:,1]-bf[:,0])},'bootstrap_file':filename}
    save_json(receipt,{'status':'complete','identity':identity,'model_id':core['model_id'],'groups':results,
                      'artifact_sha256':{name:sha(out/name) for name in artifacts}})
    print('EXTENSION_SCORES_COMPLETE',out,flush=True)


if __name__=='__main__':main()
