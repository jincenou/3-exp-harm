"""Verify and reuse original U/A0 native scores, including fixed live parity witnesses."""
import json
from pathlib import Path
import lpips
import numpy as np
import torch
from PIL import Image
from .model import ROOT,CODE,build,read_rows,save_json,sha
from .adapters import enable_adapters,load_adapter
from .native_worker import picture,rgb_tensor,asset_box
from .trace import SingleStepTrace

LEGACY=Path('/mnt/ojc/workplace2/dh_scene')


def main():
    torch.set_num_threads(2)
    cfg=json.loads((CODE/'configs/static.json').read_text())
    model,_=build(cfg)
    load_adapter(model,torch.load(cfg['initial_adapter'],map_location='cpu',weights_only=False)['adapter'])
    model.eval().requires_grad_(False)
    metric=lpips.LPIPS(net='vgg',version='0.1').cuda().eval().requires_grad_(False)
    trace=SingleStepTrace(model);receipts=[]
    for split,old_method,method in [('val','G_continue','U'),('test','G_continue','U'),('test','B0','A0')]:
        manifest=ROOT/f'data/{split}.jsonl';rows=read_rows(manifest);lookup={r['pair_id']:r for r in rows}
        old=LEGACY/f'runs/evaluation/{split}/{old_method}';records={};sources={}
        for shard in sorted(old.glob('shard_*')):
            ident=json.loads((shard/'identity.json').read_text());status=json.loads((shard/'status.json').read_text())
            source=LEGACY/'code'/('evaluate.py' if split=='val' else 'evaluate_test.py')
            if status['status']!='complete' or status['max_dit_calls']!=1:raise RuntimeError('Legacy shard incomplete')
            if ident['manifest_sha256']!=sha(manifest) or ident['evaluator_sha256']!=sha(source):
                raise RuntimeError('Legacy evaluator or members changed')
            if ident['checkpoint_sha256']!=(cfg['initial_adapter_sha256'] if method=='U' else None):
                raise RuntimeError('Legacy model identity mismatch')
            for name,value in ident['implementation_sha256'].items():
                if sha(LEGACY/'code'/name)!=value:raise RuntimeError('Legacy implementation changed: '+name)
            if sha(ident['config_path'])!=ident['config_sha256']:raise RuntimeError('Legacy configuration changed')
            legacy_cfg=json.loads(Path(ident['config_path']).read_text())
            for key in ('checkpoint_sha256','resolution','timestep','history_frames','diffusion_forward_calls','rank','lora_alpha','layers','seed'):
                if legacy_cfg[key]!=cfg[key]:raise RuntimeError('Legacy native setting differs: '+key)
            sources[str(shard/'identity.json')]=sha(shard/'identity.json')
            for path in (shard/'records').glob('*.json'):
                row=json.loads(path.read_text());key=row['pair_id']
                if key in records or key not in lookup:raise RuntimeError('Legacy membership mismatch')
                original=lookup[key]
                if any(row[a]!=original[b] for a,b in [('scene','scene'),('log','log_token'),('camera','camera'),('exposure_key','exposure_key')]):
                    raise RuntimeError('Legacy row metadata differs')
                if row['dit_calls']!=1:raise RuntimeError('Legacy forward count invalid')
                if split=='test':
                    for role,entry in row['images'].items():
                        if sha(entry['path'])!=entry['sha256']:raise RuntimeError('Legacy exported pixels changed')
                records[key]=(row,path,sha(path))
        if set(records)!=set(lookup):raise RuntimeError('Legacy coverage incomplete')
        fixed=[r for scene in sorted({r['scene'] for r in rows}) for r in sorted((x for x in rows if x['scene']==scene),key=lambda x:x['pair_id'])[:2]]
        enable_adapters(model,method=='U');witnesses=[]
        with torch.inference_mode():
            for row in fixed:
                old_row=records[row['pair_id']][0]
                source=rgb_tensor(picture(row,'input'))[None].cuda().to(torch.bfloat16).unsqueeze(2)
                gt=rgb_tensor(picture(row,'gt'))[None].cuda();trace.reset()
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(source).squeeze(2).float().clamp(-1,1)
                event=trace.result();score=float(metric(pred,gt).mean())
                error=abs(score-old_row['lpips'])
                if error>2e-7:raise RuntimeError(f'Legacy LPIPS parity failed: {method} {split} {error}')
                roi=asset_box(picture(row,'mask'))
                if roi!=old_row['roi']:raise RuntimeError('Legacy asset crop changed')
                asset_error=0.
                if roi is not None:
                    x0,y0,x1,y1=roi
                    asset=float(metric(pred[:,:,y0:y1,x0:x1],gt[:,:,y0:y1,x0:x1]).mean())
                    asset_error=abs(asset-old_row['asset_lpips'])
                    if asset_error>2e-7:raise RuntimeError('Legacy asset LPIPS parity failed')
                if split=='test':
                    pixels=pred[0].add(1).mul(127.5).round().byte().permute(1,2,0).cpu().numpy()
                    with Image.open(old_row['images']['prediction']['path']) as p:np.testing.assert_array_equal(pixels,np.asarray(p))
                witnesses.append({'id':row['pair_id'],'lpips_error':error,'asset_lpips_error':asset_error,'event':event})
        out=ROOT/'native_1024'/split/method;out.mkdir(parents=True,exist_ok=True)
        identity={'method':method,'split':split,'reused_legacy':True,'records':len(rows),
            'manifest_sha256':sha(manifest),'base_sha256':cfg['checkpoint_sha256'],
            'adapter_sha256':cfg['initial_adapter_sha256'] if method=='U' else None,
            'size_wh':[1024,576],'metric':'native floating-output LPIPS-VGG v0.1',
            'legacy_sources':sources,'source_sha256':sha(__file__),'live_witnesses':witnesses,
            'prediction_storage':'all legacy test PNGs preserved; legacy validation has fixed preview PNGs only'}
        save_json(out/'protocol.json',identity);ph=sha(out/'protocol.json')
        for key,(record,path,expected) in records.items():
            r=lookup[key];prediction=None;prediction_sha=None
            if split=='test':prediction=record['images']['prediction']['path'];prediction_sha=record['images']['prediction']['sha256']
            note={'pair_id':key,'scene':r['scene'],'log_token':r['log_token'],'exposure_key':r['exposure_key'],'camera':r['camera'],
                'lpips':record['lpips'],'input_lpips':record['input_lpips'],'asset_lpips':record['asset_lpips'],'roi':record['roi'],
                'protocol_sha256':ph,'prediction':prediction,'prediction_sha256':prediction_sha,
                'reused_source':str(path),'reused_source_sha256':expected,'legacy_dit_calls':record['dit_calls'],
                'raw_denoise_hook_available_for_legacy_rows':False,'native_parity_verified_on_fixed_witnesses':True}
            save_json(out/'records'/f'{key}.json',note)
        receipt={'status':'complete','records':len(rows),'protocol_sha256':ph,'reused_legacy':True,
                 'full_id_and_source_checks':True,'live_witnesses':len(witnesses),'all_test_png_hashes_verified':split=='test'}
        save_json(out/'complete_0.json',receipt);receipts.append(dict(receipt,method=method,split=split))
        print('NATIVE_REFERENCE_REUSED',method,split,len(rows),flush=True)
    trace.close()
    save_json(ROOT/'audit/native_reference_reuse.json',{'status':'passed','families':receipts,'source_sha256':sha(__file__)})


if __name__=='__main__':main()
