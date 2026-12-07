"""Bind full outputs to frozen sources, members, weights and actual inference events."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from .freeze import BASE,RUN,read,sha

FILES={}
PIXELS={}
BOUND={}
LONG=BASE/'runs/shared_long_512x288_20261205'
EXT=BASE/'runs/shared_extensions_512x288_20261205'


def lines(path):return list(map(json.loads,Path(path).read_text().splitlines()))


def bind(path,expected=None):
    path=Path(path);actual=sha(path)
    if expected is not None:assert actual==expected,str(path)
    BOUND[str(path)]=actual
    return actual


def require(path,expected,size=None,rgb=None,resize=False):
    key=str(path)
    if key in FILES:assert FILES[key]==expected,key
    FILES[key]=expected
    if size is not None or rgb is not None:
        spec=(size,rgb,resize)
        if key in PIXELS:
            prior=PIXELS[key]
            assert prior[2]==resize and (prior[0] is None or size is None or prior[0]==size)
            assert prior[1] is None or rgb is None or prior[1]==rgb
            spec=(size or prior[0],rgb or prior[1],resize)
        PIXELS[key]=spec


def source_map(mapping,base):
    for name,expected in mapping.items():bind(Path(base)/name,expected)


def event_check(event,shared=False):
    assert event['dit_calls']==event['denoise_calls']==1
    assert event['timestep']==250 and event['sigma']==.25 and event['history_frames']==0
    assert event['latent_shape']==[1,16,1,36,64] if shared else event['latent_shape']==[1,16,1,72,128]
    if shared:
        assert event['input_shape']==[1,3,1,288,512] and event['trainable_parameters']==0
    else:assert event['grad_enabled'] is False


def native_check(split,method):
    root=RUN/f'native_1024/{split}/{method}'
    members=lines(RUN/f'data/{split}.jsonl');contract=read(root/'protocol.json');token=bind(root/'protocol.json')
    assert contract['method']==method and contract['split']==split and contract['size_wh']==[1024,576]
    assert contract['manifest_sha256']==sha(RUN/f'data/{split}.jsonl') and contract['records']==len(members)
    expected={r['pair_id'] for r in members}
    assert {p.stem for p in (root/'records').glob('*.json')}==expected
    reused=bool(contract.get('reused_legacy'))
    if reused:
        source_map(contract['legacy_sources'],'/')
        bind(BASE/'harmonizer_rank/reuse_native.py',contract['source_sha256'])
        assert len(contract['live_witnesses'])==2*len({r['scene'] for r in members})
        for witness in contract['live_witnesses']:
            assert witness['lpips_error']<=2e-7 and witness['asset_lpips_error']<=2e-7
            event_check(witness['event'])
    else:
        source_map(contract['source_sha256'],BASE/'harmonizer_rank')
        assert not contract['engineering_only']
    study=read(RUN/'protocol.json');cfg=study['methods']['static']
    assert contract['base_sha256']==cfg['checkpoint_sha256']
    weight=None if method=='A0' else cfg['initial_adapter'] if method=='U' else RUN/f'training/{method}/final.pt'
    assert contract['adapter_sha256']==(None if weight is None else bind(weight))
    identities={}
    for source in members:
        row=read(root/'records'/f"{source['pair_id']}.json")
        for key in ('pair_id','scene','log_token','camera','exposure_key'):assert row[key]==source[key]
        assert row['protocol_sha256']==token and math.isfinite(row['lpips'])
        assert (row['asset_lpips'] is None)==(row['roi'] is None)
        if row['asset_lpips'] is not None:assert math.isfinite(row['asset_lpips'])
        if reused:
            old=Path(row['reused_source']);require(old,row['reused_source_sha256']);legacy=read(old)
            ipath=old.parent.parent/'identity.json'
            if str(ipath) not in identities:
                ident=read(ipath);common={k:v for k,v in ident.items() if k!='shard'}
                identities[str(ipath)]=hashlib.sha256(json.dumps(common,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            assert legacy['run_identity_sha256']==identities[str(ipath)]
            for key in ('lpips','input_lpips','asset_lpips','roi'):assert row[key]==legacy[key]
            assert row['legacy_dit_calls']==legacy['dit_calls']==1
            assert row['raw_denoise_hook_available_for_legacy_rows'] is False
        else:
            event_check(row['event'])
            for role in ('input','gt'):assert row[role+'_sha256']==source['files'][role]['sha256']
        if split=='test' or not reused:require(row['prediction'],row['prediction_sha256'],(1024,576))
        else:assert row['prediction'] is None
    receipts=[read(p) for p in root.glob('complete_*.json')]
    assert sum(x['records'] for x in receipts)==len(members)
    assert all(x['status']=='complete' and x['protocol_sha256']==token for x in receipts)
    print('AUDIT_NATIVE',split,method,len(members),flush=True)
    return {'records':len(members),'reused':reused,'protocol_sha256':token}


def shared_check(method):
    study=read(RUN/'protocol.json');members=lines(study['shared_records']['path']);selected=[r for r in members if r['score']]
    old=method=='official_A0';root=LONG/'methods/official_A0' if old else RUN/'shared_512'/method
    extensions=EXT/'methods/official_A0' if old else root/'extensions'
    complete=read(root/'inference_complete.json');card=read(root/'model_card.json');card_sha=bind(root/'model_card.json')
    model_id=method if old else 'rankstudy_'+method
    assert complete['status']=='complete' and card['model_id']==model_id
    bind(root/'scoring_manifest.jsonl',complete['scoring_manifest_sha256'])
    bind(root/'predictions.jsonl',complete['predictions_manifest_sha256' if old else 'predictions_sha256'])
    for weight in card['checkpoints']:bind(weight['path'],weight['sha256'])
    if not old:
        source_map(card['source_sha256'],BASE/'harmonizer_rank')
        assert card['records_sha256']==study['shared_records']['sha256']
        assert card['training']['train_manifest_sha256']==study['data_sha256']['train.jsonl']
        assert card['training']['size_wh']==[1024,576]
        assert card['training']['extra_updates']==(0 if method=='U' else 3208)
    assert card['inference']['size_wh']==[512,288] and card['inference']['timestep']==250
    manifest=lines(root/'scoring_manifest.jsonl');notes=lines(root/'predictions.jsonl')
    assert len(manifest)==2732 and len(notes)==2780
    assert [r['id'] for r in manifest]==[r['id'] for r in selected]
    assert [r['id'] for r in notes]==[r['id'] for r in members]
    predictions={r['id']:r for r in notes}
    for row,source in zip(notes,members):
        assert row['model_id']==model_id and row['input_sha256']==source['sha256']['input']
        assert row['frame_index']==source['frame_index'] and row['timestamp_us']==source['timestamp_us']
        assert not row['history_ids'];event_check(row['event'],True)
        if old:assert row['protocol_sha256']==complete['protocol_sha256']==sha(LONG/'protocol.json')
        else:assert row['model_card_sha256']==card_sha and row['event']['adapter_sha256']==card['checkpoints'][1]['sha256']
        require(row['prediction_path'],row['prediction_sha256'],(512,288))
    for row,source in zip(manifest,selected):
        for key in ('id','scene','log_token','quality','cohort','box','common_box','asset_valid','timestamp_us','camera','sample_data_token','source_sequence','frame_index'):
            assert row[key]==source[key],(method,key,row['id'])
        for role in ('gt','input'):
            assert row['paths'][role]==source['paths'][role] and row['sha256'][role]==source['sha256'][role]
            require(row['paths'][role],row['sha256'][role])
        assert row['sha256']['prediction']==predictions[row['id']]['prediction_sha256']
    core=read(root/'scores/summary.json');cfg=read(root/'scores/protocol.json')
    assert core['status']=='complete' and core['model_id']==model_id
    bind(root/'scores/protocol.json',core['protocol_sha256']);bind(root/'scores/features.npz',core['features_sha256'])
    assert cfg['manifest_sha256']==sha(root/'scoring_manifest.jsonl') and cfg['model_card_sha256']==card_sha
    source_map(cfg['source_sha256'],BASE/'harmonizer_eval');source_map(cfg['metric_weights'],'/')
    with np.load(root/'scores/features.npz',allow_pickle=False) as features:
        assert features['ids'].tolist()==[r['id'] for r in manifest]
        assert features['features'].shape==(2732,3,2048) and np.isfinite(features['features']).all()
        rgb=features['rgb_sha256'].copy()
        for i,row in enumerate(manifest):
            for j,role in enumerate(('gt','input','prediction')):
                require(row['paths'][role],row['sha256'][role],(512,288) if role=='prediction' else None,str(rgb[i,j]),role!='prediction')
    extension=read(extensions/'summary.json');identity=extension['identity']
    assert extension['status']=='complete' and extension['model_id']==model_id
    bind(EXT/'protocol.json',identity['extension_protocol_sha256'])
    bind(root/'scoring_manifest.jsonl',identity['manifest_sha256']);bind(root/'scores/summary.json',identity['core_summary_sha256'])
    bind(EXT/'clips.jsonl',identity['clips_sha256']);source_map(extension['artifact_sha256'],extensions)
    proto=read(EXT/'protocol.json');source_map(proto['source_sha256'],BASE);source_map(proto['weights'],'/')
    with np.load(extensions/'fvd.npz',allow_pickle=False) as features:
        assert features['features'].shape==(144,3,400) and np.isfinite(features['features']).all()
        assert features['ids'].tolist()==[r['id'] for r in lines(EXT/'clips.jsonl')]
    expected_draws=np.stack([np.bincount(r,minlength=3) for r in np.random.default_rng(np.random.SeedSequence((20261203,0))).integers(3,size=(1000,3))])
    for group,g in core['groups'].items():
        e=extension['groups'][group]
        assert g['n']==683 and g['scenes']==g['logs']==3
        assert e['fvd']['clips']==36 and e['fvd']['frames']==16
        assert all(math.isfinite(v) for v in [g['fid'][1],e['fvd']['values'][1],e['lpips']['scene_equal_mean'][1]])
        bp=root/'scores'/g['bootstrap']['file'];ep=extensions/e['bootstrap_file'];bind(bp);bind(ep)
        with np.load(bp,allow_pickle=False) as b,np.load(ep,allow_pickle=False) as eb:
            np.testing.assert_array_equal(b['scene_draw_counts'],expected_draws)
            np.testing.assert_array_equal(b['scene_draw_counts'],eb['scene_draw_counts'])
            np.testing.assert_array_equal(b['scenes'],eb['scenes'])
            np.testing.assert_allclose(np.percentile(b['fids'],[2.5,97.5],axis=0),g['bootstrap']['fid_ci'],atol=1e-12)
            np.testing.assert_allclose(np.percentile(eb['fvd'],[2.5,97.5],axis=0),e['fvd']['ci'],atol=1e-12)
    bind(extensions/'summary.json');bind(root/'inference_complete.json')
    print('AUDIT_SHARED',method,flush=True)
    return {'predictions':2780,'scored_records':2732,'rgb_references':rgb[:,:2]}


def interventions_check():
    cal=read(RUN/'audit/intervention_calibration.json');bind(RUN/'audit/intervention_calibration.json')
    assert cal['status']=='passed' and not cal['engineering_only'] and not cal['selection_uses_validation_or_gt']
    assert cal['sample_ids']==[r['pair_id'] for r in lines(RUN/'data/ledger_uniform_02.jsonl')[:16]]
    bind(cal['checkpoint'],cal['checkpoint_sha256']);source_map(cal['source_sha256'],BASE/'harmonizer_rank')
    assert cal['checkpoint_sha256']==sha(RUN/'training/rank/final.pt')
    members=lines(RUN/'data/val.jsonl');expected={r['pair_id'] for r in members}
    cases=[('normal','all')]+[(m,l) for m in ('uniform','global','shift','matched_norm') for l in ('4','9','14','19','all')]
    for mode,layer in cases:
        name=mode if mode=='normal' else f'{mode}_{layer}';root=RUN/'interventions'/name;tokens=[]
        assert {p.stem for p in (root/'records').glob('*.json')}==expected
        for shard in range(8):
            identity=read(root/f'identity_{shard}.json');receipt=read(root/f'complete_{shard}.json')
            assert identity['checkpoint_sha256']==cal['checkpoint_sha256']
            assert identity['calibration_sha256']==sha(RUN/'audit/intervention_calibration.json')
            assert identity['validation_sha256']==sha(RUN/'data/val.jsonl') and identity['mode']==mode
            assert identity['layers']==([4,9,14,19] if layer=='all' else [int(layer)])
            source_map(identity['source_sha256'],BASE/'harmonizer_rank')
            token=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();tokens.append(token)
            assert receipt['status']=='complete' and receipt['identity']==token and receipt['records']==len(members[shard::8])
        assert len(set(tokens))==1
        for source in members:
            row=read(root/'records'/f"{source['pair_id']}.json")
            assert row['identity']==tokens[0] and math.isfinite(row['lpips'])
            for key in ('pair_id','scene','log_token','exposure_key'):assert row[key]==source[key]
            event_check(row['event']);assert set(row['layers'])=={'4','9','14','19'}
            if row.get('visual'):require(row['visual']['path'],row['visual']['sha256'],(1024,576))
            if mode=='normal':
                original=read(RUN/'native_1024/val/rank/records'/f"{source['pair_id']}.json")
                assert abs(original['lpips']-row['lpips'])<=2e-7 and original['roi']==row['roi']
            if mode=='matched_norm':
                for index in identity['layers']:
                    match=row['layers'][str(index)]['norm_match']
                    assert 0<=match['matched_within_1pct']<=match['matched_tokens']<=match['eligible_tokens']<=match['tokens']
        print('AUDIT_INTERVENTION',name,len(members),flush=True)
    return {'cases':21,'records_per_case':2810}


async def verify_files():
    limit=asyncio.Semaphore(6)
    def check(path,expected):
        assert sha(path)==expected,path
        if path in PIXELS:
            size,rgb,resize=PIXELS[path]
            with Image.open(path) as image:
                if size:assert image.size==size and image.mode=='RGB',(path,image.size)
                if rgb:
                    image=image.convert('RGB')
                    if resize:image=image.resize((512,288),Image.Resampling.LANCZOS)
                    assert hashlib.sha256(np.asarray(image).tobytes()).hexdigest()==rgb,path
    async def one(path,expected):
        async with limit:await asyncio.to_thread(check,path,expected)
    results=await asyncio.gather(*(one(p,h) for p,h in FILES.items()),return_exceptions=True)
    failures=[str(r) for r in results if isinstance(r,BaseException)]
    assert not failures,failures[:10]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--references-only',action='store_true');args=parser.parse_args()
    protocol=read(RUN/'protocol.json');bind(RUN/'protocol.json')
    source_map(protocol['training_source_sha256'],BASE/'harmonizer_rank');source_map(protocol['data_sha256'],RUN/'data')
    for key in ('shared_records','shared_clips'):bind(protocol[key]['path'],protocol[key]['sha256'])
    training=read(RUN/'audit/training_complete.json');assert training['status']=='passed'
    for row in training['methods'].values():bind(row['path'],row['sha256'])
    native={}
    for split in ('val','test'):
        methods=('U',) if args.references_only else ('U','static','strength','rank')
        if split=='test':methods=('A0',*methods)
        for method in methods:native[f'{split}/{method}']=native_check(split,method)
    shared={};reference=None
    for method in (('official_A0',) if args.references_only else ('official_A0','U','static','strength','rank')):
        result=shared_check(method);rgb=result.pop('rgb_references')
        if reference is None:reference=rgb
        else:np.testing.assert_array_equal(reference,rgb)
        shared[method]=result
    diagnostics=None
    if not args.references_only:
        plan=read(RUN/'evaluation_plan.json');source_map(plan['source_sha256'],BASE)
        diagnostics=interventions_check()
        for name in ('native.json','shared.json','interventions.json','visual_cases.json'):
            assert read(RUN/'reports'/name)['status']=='complete';bind(RUN/'reports'/name)
        cases=read(RUN/'reports/visual_cases.json');assert len(cases['cases'])==24 and not cases['human_preference_votes_collected']
        for case in cases['cases']:
            bind(case['panel']);bind(case['blind'])
            if case['asset_panel']:bind(case['asset_panel'])
    asyncio.run(verify_files())
    value={'status':'passed','scope':'computational_integrity','scientific_review':'pending',
        'native':native,'shared':shared,'interventions':diagnostics,'file_identities':FILES,'artifact_sha256':BOUND,
        'verified_files':len(FILES),'pixel_files':len(PIXELS),'source_sha256':sha(__file__),
        'legacy_native_limitation':'Stored DiT counts plus fixed live parity witnesses; no invented legacy per-row denoiser traces'}
    path=RUN/('audit/reference_final.json' if args.references_only else 'reports/completion.json')
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print('REFERENCE_AUDIT_PASSED' if args.references_only else 'COMPUTATIONAL_INTEGRITY_PASSED',flush=True)


if __name__=='__main__':main()
