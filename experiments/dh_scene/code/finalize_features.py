"""Freeze the selected partition only after data, stability, visual and live gates."""
import json
from pathlib import Path
from features import ROOT,sha,save_json

def read(path):return json.loads(Path(path).read_text())

def main():
    out=ROOT/'features/selection_single'
    decision=read(out/'decision.json');selected=decision['selected']
    metadata=out/'router.json';arrays=out/'router.npz';router=read(metadata)
    online_path=ROOT/'audit/features_online_check.json';online=read(online_path)
    visual_path=ROOT/'audit/features_visual_review_single.json';visual=read(visual_path)
    full_path=ROOT/'audit/features_full_transform_stability_single.json';full=read(full_path)
    data_path=ROOT/'audit/data_receipt.json';data=read(data_path)
    extraction_path=ROOT/'audit/features_receipt_single.json';extraction=read(extraction_path)
    if not selected['passed'] or selected['backend']!=router['backend'] or selected['k']!=router['k']:
        raise RuntimeError('Numerical selection and router do not match')
    if data['status']!='passed' or extraction['status']!='passed':
        raise RuntimeError('Data/extraction gate not passed')
    if router['image_batch']!=1 or any(item['image_batch']!=1 or item['canonical_view_layout']!='contiguous NCHW' for item in router['source_receipts']):
        raise RuntimeError('Canonical batch/layout contract not satisfied')
    stability=next(x for x in full['results'] if x['backend']==router['backend'] and x['k']==router['k'])
    if not stability['passed'] or full['scope']['uses_test']:
        raise RuntimeError('Full-pipeline stability gate not passed')
    if visual['status']!='review_completed' or visual['test_used']:
        raise RuntimeError('Input visual review absent or invalid')
    if online['status']!='passed' or online['router_json_sha256']!=sha(metadata) or online['router_npz_sha256']!=sha(arrays):
        raise RuntimeError('Online check does not approve these exact router artifacts')
    if online['primary']['count']!=64 or online['boundary']['count']!=16 or any(online[k]['agreement_fraction']!=1 for k in ('primary','boundary')):
        raise RuntimeError('Missing complete primary/boundary route agreement')
    if online.get('extra_boundary') is None or online['extra_boundary']['count']!=16 or online['extra_boundary']['agreement_fraction']!=1:
        raise RuntimeError('Canonical-center boundary stress check not passed')
    if not online['one_dit_per_input'] or online['target_or_mask_consumed'] or online['test_inputs_consumed']:
        raise RuntimeError('Online route violated inference constraints')
    evidence={'numerical_decision':out/'decision.json','visual':visual_path,'full_transform':full_path,'online_check':online_path,'data':data_path,'extraction':extraction_path}
    receipt={'status':'passed','scope':'Frozen input-condition grouping approved for the controlled specialization experiment; no restoration benefit claimed','backend':router['backend'],'k':router['k'],'condition_names':{'0':'condition A','1':'condition B'},'router_metadata_path':str(metadata),'router_metadata_sha256':sha(metadata),'router_npz_path':str(arrays),'router_npz_sha256':sha(arrays),'test_used_for_selection':False,'formal_input_assignment_batch':1,'feature_extraction_batch':1,'canonical_view_layout':'contiguous NCHW','source_feature_directory':router['source_feature_directory'],'online_check_scope':'64 fixed train/val inputs plus retained original boundary and new boundary witnesses; not all-input bitwise equality','code_sha256':sha(__file__)}
    for split in ('train','val'):
        path=out/f'{split}_assignments.jsonl'
        receipt[f'{split}_assignments_path']=str(path);receipt[f'{split}_assignments_sha256']=sha(path)
    receipt['evidence']={key:{'path':str(path),'sha256':sha(path)} for key,path in evidence.items()}
    receipt['decision_note']='Original decision status records the numerical-stage state; this independently verified receipt records completion of all subsequent gates.'
    save_json(ROOT/'audit/features_ready.json',receipt)
    print(json.dumps({'status':'passed','backend':receipt['backend'],'k':receipt['k']}),flush=True)

if __name__=='__main__':main()
