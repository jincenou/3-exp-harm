"""Generate one fixed model/history branch and export a shared scorer manifest."""
import argparse
import fcntl
import hashlib
import time
from collections import defaultdict,deque
import numpy as np
import torch
from .common import *
from .merge_data import write_rows
from .sequence_runtime import SequenceHarmonizer

OUT=ROOT/'runs/shared_long_512x288_20261205'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['official','trained3000'],required=True)
    parser.add_argument('--branch',choices=['A0','A1','A2','A3'],required=True);a=parser.parse_args()
    protocol=read_json(OUT/'protocol.json');ph=sha(OUT/'protocol.json')
    assert sha(OUT/'records.jsonl')==protocol['records_sha256']
    for name,expected in protocol['source_sha256'].items():assert sha(ROOT/name)==expected,name
    assert read_json(OUT/'preflight.json')['status']=='passed'
    model_id=a.model+'_'+a.branch;dest=OUT/'methods'/model_id;dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    model_card={'model_id':model_id,'checkpoint_identity':a.model,'method':protocol['branches'][a.branch],
        'checkpoints':[protocol['checkpoints'][a.model]],'inference':dict(protocol['inference'],history_branch=a.branch),
        'benchmark_protocol_sha256':ph,'data_qualification':protocol['qualification']}
    if (dest/'model_card.json').exists():assert read_json(dest/'model_card.json')==model_card
    else:save_json(dest/'model_card.json',model_card)
    rows=lines(OUT/'records.jsonl');sequences=defaultdict(list)
    for r in rows:sequences[r['sequence']].append(r)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    runner=SequenceHarmonizer(a.model);scores=[];receipts=[];started=time.monotonic();new_calls=0
    for sequence,rs in sorted(sequences.items()):
        previous=deque(maxlen=4)
        for r in rs:
            record_path=dest/'records'/(r['id']+'.json');png=dest/'predictions'/(r['id']+'.png')
            current=image(r['paths']['input'],r['sha256']['input'])
            refs=list(reversed(previous)) if len(previous)==4 and a.branch!='A0' else []
            if record_path.exists():
                note=read_json(record_path)
                assert note['protocol_sha256']==ph and note['model_id']==model_id and note['id']==r['id']
                assert note['input_sha256']==r['sha256']['input'] and sha(png)==note['prediction_sha256']
                assert note['history_ids']==[x['id'] for x in refs]
                assert note['history_rgb_sha256']==[x['rgb_sha256'] for x in refs]
                predicted=image(png,resize=False)
            else:
                predicted,event=runner.predict_frame(current,[x['picture'] for x in refs],250)
                png.parent.mkdir(parents=True,exist_ok=True)
                if png.exists():np.testing.assert_array_equal(np.asarray(image(png,resize=False)),np.asarray(predicted))
                else:
                    temp=png.with_suffix('.part');predicted.save(temp,format='PNG');temp.replace(png)
                note={'id':r['id'],'model_id':model_id,'protocol_sha256':ph,'input_sha256':r['sha256']['input'],
                    'prediction_path':str(png),'prediction_sha256':sha(png),'history_ids':[x['id'] for x in refs],
                    'history_rgb_sha256':[x['rgb_sha256'] for x in refs],'history_source':a.branch,
                    'event':event,'frame_index':r['frame_index'],'timestamp_us':r['timestamp_us']}
                save_json(record_path,note);new_calls+=1
            assert note['event']['dit_calls']==note['event']['denoise_calls']==1
            assert note['event']['history_frames']==len(refs)
            if a.branch=='A1':reference=image(r['paths']['gt'],r['sha256']['gt'])
            elif a.branch=='A3':reference=predicted
            else:reference=current
            previous.append({'id':r['id'],'picture':reference,'rgb_sha256':hashlib.sha256(np.asarray(reference).tobytes()).hexdigest()})
            receipts.append(note)
            if r['score']:
                scores.append({**{k:r[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box')},
                    'paths':dict(r['paths'],prediction=str(png)),
                    'sha256':dict(r['sha256'],prediction=note['prediction_sha256']),
                    'source_sequence':r['source_sequence'],'frame_index':r['frame_index'],
                    'timestamp_us':r['timestamp_us'],'camera':r['camera'],'sample_data_token':r['sample_data_token']})
            if len(receipts)%100==0 or len(receipts)==len(rows):
                status={'status':'running','model_id':model_id,'completed':len(receipts),'expected':len(rows),
                    'new_dit_calls':new_calls,'seconds':time.monotonic()-started}
                save_json(dest/'progress.json',status);print('LONG_PROGRESS',status,flush=True)
    assert len(scores)==2732 and len(receipts)==2780
    write_rows(dest/'scoring_manifest.jsonl',scores);write_rows(dest/'predictions.jsonl',receipts)
    save_json(dest/'inference_complete.json',{'status':'complete','model_id':model_id,'protocol_sha256':ph,
        'predictions':len(receipts),'scored_records':len(scores),'new_dit_calls':new_calls,
        'scoring_manifest_sha256':sha(dest/'scoring_manifest.jsonl'),'predictions_manifest_sha256':sha(dest/'predictions.jsonl'),
        'seconds':time.monotonic()-started})
    print('LONG_INFERENCE_COMPLETE',model_id,flush=True)


if __name__=='__main__':main()
