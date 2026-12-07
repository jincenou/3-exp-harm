"""Audit full membership, training ancestry and stored evidence; no new metrics."""
import argparse
import hashlib
import json
import numpy as np
import torch
from harmonizer_eval.common import lines,read_json,save_json,sha
from .prepare import BASE,RUN,CODE
from .seven import OUT,SEVEN,STANDARD,METHODS,verify_parent

def state_sha(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        digest.update(name.encode());digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def training():
    protocol=read_json(RUN/'protocol.json');result={};frozen=set();common=None
    for name,digest in protocol['data_sha256'].items():
        if sha(RUN/'data'/name)!=digest:raise RuntimeError('Frozen dataset changed')
    for mode in ['common','uniform8','uniform16','bank']:
        out=RUN/f'training/{mode}';cfg=read_json(CODE/f'configs/{mode}.json');status=read_json(out/'status.json')
        if sha(CODE/f'configs/{mode}.json')!=protocol['config_sha256'][mode]:raise RuntimeError('Training config changed')
        ckpt=torch.load(out/'final.pt',map_location='cpu',weights_only=False);identity=ckpt['identity']
        if status['status']!='complete' or not ckpt['complete'] or identity['engineering']:raise RuntimeError('Incomplete formal checkpoint')
        if ckpt['step']!=protocol['updates_per_stage'] or ckpt['samples_consumed']!=protocol['samples_per_stage'] or ckpt['world_size']!=8:
            raise RuntimeError('Training budget differs')
        for name,digest in identity['training_code_sha256'].items():
            if sha(CODE/name)!=digest:raise RuntimeError('Training source changed')
        if identity['manifest_sha256']!=protocol['data_sha256']['train.jsonl'] or identity['validation_manifest_sha256']!=protocol['data_sha256']['val.jsonl']:
            raise RuntimeError('Training/validation ancestry differs')
        if identity['init_sha256']!=(None if mode=='common' else sha(RUN/'training/common/final.pt')):raise RuntimeError('Wrong common initialization')
        ledger=RUN/f'data/{"common" if mode=="common" else "branch"}_ledger.jsonl'
        if identity['ledger_sha256']!=sha(ledger):raise RuntimeError('Wrong sample order')
        digest=hashlib.sha256()
        for entry in lines(ledger):digest.update((json.dumps(entry,sort_keys=True,separators=(',',':'))+'\n').encode())
        if ckpt['consumed_ledger_sha256']!=digest.hexdigest():raise RuntimeError('Consumed sample order differs')
        adapter=ckpt['adapter'];actual=state_sha(adapter)
        if actual!=ckpt['adapter_sha256'] or sum(v.numel() for v in adapter.values())!=cfg['trainable_parameters']:
            raise RuntimeError('Adapter state identity/capacity differs')
        notes=[read_json(out/f'final_rank{i}.json') for i in range(8)]
        if any(n['adapter_sha256']!=actual or n['frozen_sha256']!=ckpt['frozen_sha256'] or not n['single_dit_call'] for n in notes):
            raise RuntimeError('Final distributed replicas differ')
        first=[read_json(out/f'rank{i}.json') for i in range(8)]
        if len({n['gpu_uuid'] for n in first})!=8:raise RuntimeError('Eight distinct GPUs not proven')
        frozen.add(ckpt['frozen_sha256'])
        if mode=='common':common=adapter
        if mode=='uniform8' and any(n['initial_adapter_sha256']!=state_sha(common) for n in first):raise RuntimeError('Uniform initialization differs')
        detail={'checkpoint_sha256':sha(out/'final.pt'),'adapter_sha256':actual,'updates':ckpt['step'],'samples':ckpt['samples_consumed'],'parameters':cfg['trainable_parameters']}
        if mode=='bank':
            from .adapters import common_state
            expected=common_state(common,'bank',8,8,8,42)
            if any(n['initial_adapter_sha256']!=state_sha(expected) for n in first):raise RuntimeError('Experts did not share common initialization')
            detail['expert_tensor_change_l2']={str(e):float(torch.sqrt(sum((adapter[k]-expected[k]).double().square().sum() for k in adapter if f'.experts.{e}.' in k))) for e in (0,1)}
            if min(detail['expert_tensor_change_l2'].values())<=0:raise RuntimeError('An expert never learned')
        result[mode]=detail
    if len(frozen)!=1:raise RuntimeError('Backbone differs between formal runs')
    save_json(RUN/'audit/training_complete.json',{'status':'passed','runs':result,'frozen_backbone_sha256':next(iter(frozen))})
    return result

def evaluation():
    verify_parent();cfg=read_json(OUT/'protocol.yaml');token=sha(OUT/'protocol.yaml')
    for path,digest in cfg['files'].items():
        if sha(BASE/path)!=digest:raise RuntimeError('Evaluation source/member changed')
    parent=lines(STANDARD/'evaluation_manifest.jsonl');rows=lines(OUT/'evaluation_manifest.jsonl')
    if len(rows)!=2732:raise RuntimeError('Wrong shared member count')
    for old,new in zip(parent,rows):
        if {k:v for k,v in old.items() if k!='predictions'}!={k:v for k,v in new.items() if k!='predictions'}:raise RuntimeError('Shared references changed')
    for name in ['clips.jsonl','assets.jsonl','excluded_assets.jsonl']:
        if sha(OUT/name)!=sha(STANDARD/name):raise RuntimeError('Shared video/asset members changed')
    for method in METHODS:
        root=RUN/f'shared/{method}';m=lines(root/'scoring_manifest.jsonl');dest=SEVEN/f'methods/scene_{method}'
        card=read_json(root/'model_card.json')
        for weight in card['checkpoints']:
            if sha(weight['path'])!=weight['sha256']:raise RuntimeError('Model weights changed')
        if [r['id'] for r in m]!=[r['id'] for r in rows]:raise RuntimeError('Wrong scoring members')
        for row in m:
            if sha(row['paths']['prediction'])!=row['sha256']['prediction']:raise RuntimeError('Prediction changed after scoring')
        core=read_json(dest/'core/summary.json');corecfg=read_json(dest/'core/protocol.json');ext=read_json(dest/'extensions/summary.json')
        if core['protocol_sha256']!=sha(dest/'core/protocol.json') or corecfg['manifest_sha256']!=sha(root/'scoring_manifest.jsonl') or corecfg['model_card_sha256']!=sha(root/'model_card.json'):
            raise RuntimeError('FID provenance mismatch')
        if core['features_sha256']!=sha(dest/'core/features.npz') or corecfg['parent_metric_protocol_sha256']!=token:raise RuntimeError('FID features/protocol mismatch')
        if ext['identity']['core_summary_sha256']!=sha(dest/'core/summary.json') or ext['identity']['manifest_sha256']!=sha(root/'scoring_manifest.jsonl') or ext['identity']['clips_sha256']!=sha(OUT/'clips.jsonl'):
            raise RuntimeError('LPIPS/FVD provenance mismatch')
        for name,digest in ext['artifact_sha256'].items():
            if sha(dest/'extensions'/name)!=digest:raise RuntimeError('LPIPS/FVD artifact changed')
        f=np.load(dest/'extensions/fvd.npz');clips=lines(OUT/'clips.jsonl')
        if f['ids'].tolist()!=[c['id'] for c in clips] or f['features'].shape!=(144,3,400):raise RuntimeError('Wrong I3D feature/clip identity')
    native_count=0
    for split in ['val','test']:
        data=lines(RUN/f'data/{split}.jsonl')
        for method in ['A0','common','uniform8','uniform16','E0','E1']:
            out=RUN/f'native/{split}/{method}';identity=sha(out/'protocol.json')
            for row in data:
                r=read_json(out/'records'/f"{row['pair_id']}.json")
                if r['protocol_sha256']!=identity or r['input_sha256']!=row['files']['input']['sha256'] or r['gt_sha256']!=row['files']['gt']['sha256']:
                    raise RuntimeError('Native pair/provenance differs')
                event=r['event']
                if event['denoise_calls']!=1 or event['dit_calls']!=1 or event['timestep']!=250 or event['history_frames']!=0:raise RuntimeError('Native single-step invariant failed')
                if not np.isfinite(r['lpips']):raise RuntimeError('Invalid native score')
                if r['prediction'] and sha(r['prediction'])!=r['prediction_sha256']:raise RuntimeError('Native visual changed')
                native_count+=1
    for gate in ['audit/data_files.json','audit/routing_execution.json','seven/evaluation/reference_check.json','seven/evaluation/standard_recheck.json']:
        if read_json(RUN/gate)['status']!='passed':raise RuntimeError('Missing acceptance gate: '+gate)
    return {'shared_scored_rows_per_method':len(rows),'methods':len(METHODS),'native_frame_scores':native_count,'evaluation_protocol_sha256':token}

def main():
    p=argparse.ArgumentParser();p.add_argument('--training-only',action='store_true');args=p.parse_args()
    trained=training()
    if args.training_only:print('TRAINING_ANCESTRY_AUDIT_PASSED',flush=True);return
    evaluated=evaluation()
    save_json(RUN/'audit/computation_complete.json',{'status':'passed','training':trained,'evaluation':evaluated,
        'scientific_conclusion':'Requires review of final specialization matrix, route errors, visual improvements and regressions; computational completion alone does not establish expert benefit.'})
    print('SCENE_FULL_COMPUTATION_AUDIT_PASSED',flush=True)

if __name__=='__main__':main()
