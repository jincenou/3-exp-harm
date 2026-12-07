import json
from pathlib import Path
from .freeze import BASE,RUN,read,sha


def collect(method):
    study=read(RUN/'protocol.json');rows=list(map(json.loads,Path(study['shared_records']['path']).read_text().splitlines()))
    out=RUN/'shared_512'/method;identity=sha(out/'model_card.json');scores=[];notes=[]
    for row in rows:
        note=read(out/'records'/f"{row['id']}.json")
        assert note['model_card_sha256']==identity and sha(note['prediction_path'])==note['prediction_sha256']
        notes.append(note)
        if row['score']:
            result={k:row[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box',
                'source_sequence','frame_index','timestamp_us','camera','sample_data_token')}
            result.update(paths=dict(row['paths'],prediction=note['prediction_path']),sha256=dict(row['sha256'],prediction=note['prediction_sha256']))
            scores.append(result)
    assert len(notes)==2780 and len(scores)==2732
    for name,data in (('scoring_manifest.jsonl',scores),('predictions.jsonl',notes)):
        p=out/name;temp=p.with_suffix('.part');temp.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in data));temp.replace(p)
    (out/'inference_complete.json').write_text(json.dumps({'status':'complete','records':2780,'scored_records':2732,
        'scoring_manifest_sha256':sha(out/'scoring_manifest.jsonl'),'predictions_sha256':sha(out/'predictions.jsonl'),
        'model_card_sha256':identity,'parameters_unchanged':True,'single_step_h0':True},indent=2)+'\n')

if __name__=='__main__':
    for method in ('U','static','strength','rank'):
        collect(method)
        print('SHARED_PREDICTIONS_COLLECTED',method,flush=True)
