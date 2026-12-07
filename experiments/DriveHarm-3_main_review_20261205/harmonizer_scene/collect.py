import json
from harmonizer_eval.common import lines,save_json,sha
from .prepare import BASE,RUN
MANIFEST=BASE/"runs/shared_moe_512x288_20261205/records.jsonl"
METHODS=("A0","common","uniform8","uniform16","E0","E1")

def collect():
    rows=lines(MANIFEST);train_logs={r['log_token'] for r in lines(RUN/'data/train.jsonl')};val_logs={r['log_token'] for r in lines(RUN/'data/val.jsonl')}
    if {r['log_token'] for r in rows}&(train_logs|val_logs):raise RuntimeError('Shared evaluation log leakage')
    labels={r['scene']:r['environment_index'] for r in lines(RUN/'data/test.jsonl')}
    notes={}
    for method in METHODS:
        out=RUN/f'shared/{method}';identity=sha(out/'model_card.json');found={}
        for row in rows:
            note=json.loads((out/'records'/f"{row['id']}.json").read_text())
            if note['model_card_sha256']!=identity or sha(note['prediction_path'])!=note['prediction_sha256']:raise RuntimeError('Invalid shared output')
            found[row['id']]=note
        notes[method]=found
    for method in (*METHODS,'known','predicted','swapped'):
        out=RUN/f'shared/{method}';out.mkdir(exist_ok=True);scores=[]
        if method not in METHODS:
            card=json.loads((RUN/'shared/E0/model_card.json').read_text());card.update(model_id='scene_'+method,checkpoint_identity='scene_'+method,method=method,
                routing=method,classifier_sha256=sha(RUN/'routing/classifier.npz') if method=='predicted' else None,
                prediction_derivation='select exact whole-image output of E0/E1; fixed global route; no image blending; source expert ID retained')
            save_json(out/'model_card.json',card)
        for row in rows:
            selected=method
            if method not in METHODS:
                index=notes['E0'][row['id']]['input_router']['expert'] if method=='predicted' else labels[row['scene']]
                if method=='swapped':index=1-index
                selected='E'+str(index)
            note=notes[selected][row['id']]
            if row['score']:
                record={k:row[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box','source_sequence','frame_index','timestamp_us','camera','sample_data_token')}
                record.update(paths=dict(row['paths'],prediction=note['prediction_path']),sha256=dict(row['sha256'],prediction=note['prediction_sha256']),selected_method=selected)
                scores.append(record)
        if len(scores)!=2732:raise RuntimeError('Unexpected shared scoring membership')
        dest=out/'scoring_manifest.jsonl';tmp=dest.with_suffix('.part');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in scores));tmp.replace(dest)
        save_json(out/'inference_complete.json',{'status':'complete','records':len(rows),'scored_records':len(scores),'manifest_sha256':sha(dest)})

if __name__=="__main__":collect()
