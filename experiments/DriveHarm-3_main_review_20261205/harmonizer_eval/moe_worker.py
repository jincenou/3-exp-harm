"""Inference-only evaluation of the original B1/B2/B3 checkpoint identities."""
import argparse
import fcntl
import time
import numpy as np
import torch
from .common import ROOT, image, read_json, save_json, sha, lines
from .merge_data import write_rows
from .moe_runtime import ExistingMoE

OUT=ROOT/'runs/shared_moe_512x288_20261205'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--method',choices=['B1','B2','B3'],required=True);a=parser.parse_args()
    protocol=read_json(OUT/'protocol.json');ph=sha(OUT/'protocol.json')
    for name,expected in protocol['source_sha256'].items():assert sha(ROOT/name)==expected
    assert sha(OUT/'records.jsonl')==protocol['records_sha256']
    assert sha(OUT/'preflight.json')==protocol['preflight_sha256'] and read_json(OUT/'preflight.json')['status']=='passed'
    model_id='moe_'+a.method;dest=OUT/'methods'/model_id;dest.mkdir(parents=True,exist_ok=True)
    handle=(dest/'worker.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    method=protocol['methods'][a.method]
    card={'model_id':model_id,'checkpoint_identity':model_id,'method':protocol['methods_explained'][a.method],
        'checkpoints':[protocol['base'],*({'path':p,'sha256':method['source_hashes'][p]} for p in method['checkpoints'])],
        'inference':protocol['inference'],'benchmark_protocol_sha256':ph,'data_qualification':protocol['qualification'],
        'training_exposure':protocol['training_exposure'],'base_preserved':'official frozen checkpoint, not trained3000'}
    if (dest/'model_card.json').exists():assert read_json(dest/'model_card.json')==card
    else:save_json(dest/'model_card.json',card)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    runner=ExistingMoE(a.method);rows=lines(OUT/'records.jsonl');receipts=[];scores=[];started=time.monotonic();new_calls=0
    versions={n:p._version for n,p in runner.model.named_parameters()}
    for r in rows:
        record_path=dest/'records'/(r['id']+'.json');png=dest/'predictions'/(r['id']+'.png')
        if record_path.exists():
            note=read_json(record_path)
            assert note['protocol_sha256']==ph and note['model_id']==model_id and note['id']==r['id']
            assert note['input_sha256']==r['sha256']['input'] and sha(png)==note['prediction_sha256']
        else:
            current=image(r['paths']['input'],r['sha256']['input'])
            predicted,event=runner.predict_frame(current)
            png.parent.mkdir(parents=True,exist_ok=True)
            if png.exists():np.testing.assert_array_equal(np.asarray(image(png,resize=False)),np.asarray(predicted))
            else:
                temp=png.with_suffix('.part');predicted.save(temp,format='PNG');temp.replace(png)
            note={'id':r['id'],'model_id':model_id,'protocol_sha256':ph,'input_sha256':r['sha256']['input'],
                'prediction_path':str(png),'prediction_sha256':sha(png),'event':event,'frame_index':r['frame_index'],
                'timestamp_us':r['timestamp_us'],'history_ids':[]}
            save_json(record_path,note);new_calls+=1
        assert note['event']['dit_calls']==note['event']['denoise_calls']==1
        assert note['event']['history_frames']==0 and note['event']['adapter_method']==a.method
        receipts.append(note)
        if r['score']:
            scores.append({**{k:r[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box')},
                'paths':dict(r['paths'],prediction=str(png)),'sha256':dict(r['sha256'],prediction=note['prediction_sha256']),
                **{k:r[k] for k in ('source_sequence','frame_index','timestamp_us','camera','sample_data_token')}})
        if len(receipts)%100==0 or len(receipts)==len(rows):
            progress={'model_id':model_id,'completed':len(receipts),'expected':len(rows),'seconds':time.monotonic()-started,'new_dit_calls':new_calls}
            save_json(dest/'progress.json',progress);print('MOE_PROGRESS',progress,flush=True)
    assert all(p._version==versions[n] for n,p in runner.model.named_parameters())
    assert len(scores)==2732 and len(receipts)==2780
    write_rows(dest/'scoring_manifest.jsonl',scores);write_rows(dest/'predictions.jsonl',receipts)
    save_json(dest/'inference_complete.json',{'status':'complete','model_id':model_id,'protocol_sha256':ph,
        'predictions':len(receipts),'scored_records':len(scores),'new_dit_calls':new_calls,
        'scoring_manifest_sha256':sha(dest/'scoring_manifest.jsonl'),'predictions_manifest_sha256':sha(dest/'predictions.jsonl'),
        'parameters_unchanged':True,'seconds':time.monotonic()-started})
    print('MOE_INFERENCE_COMPLETE',model_id,flush=True)


if __name__=='__main__':main()
