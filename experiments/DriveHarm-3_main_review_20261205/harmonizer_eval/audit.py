"""Coverage, pairing and numerical integrity audit, with no model execution."""
import argparse
from collections import Counter, defaultdict
import numpy as np
from .common import *


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args()
    rows=lines(RUN/'manifests/records.jsonl');protocol=read_json(RUN/'protocol.json')
    protocol_hash=sha(RUN/'protocol.json')
    assert source_identity()==protocol['runtime_sources']
    assert sha(RUN/'manifests/records.jsonl')==protocol['records_sha256']
    for source in protocol['source_manifests'].values():assert sha(source['path'])==source['sha256']
    log_splits=defaultdict(set);pairs=defaultdict(list);by_id={r['id']:r for r in rows}
    assert len(by_id)==len(rows)
    for r in rows:
        if r['experiment'] in ('A','B'):log_splits[r['log_token']].add(r['split'])
        pairs[(r['experiment'],r['key'])].append(r)
        if r['asset_pair_valid']:
            for box in (r['box'],r['common_box']):
                x0,y0,x1,y1=box;assert 0<=x0<x1<=512 and 0<=y0<y1<=288
    assert all(len(v)==1 for v in log_splits.values()),'Log split leakage'
    for (experiment,_),members in pairs.items():
        if experiment!='next50':
            assert len(members)==2 and {r['quality'] for r in members}=={'production','5k'}
            assert len({r['sha256']['gt'] for r in members})==1
            assert members[0]['common_box']==members[1]['common_box']
            assert members[0]['asset_pair_valid']==members[1]['asset_pair_valid']
    seen=set();gt_hashes={};counts=Counter();calls=0;chunks=0;invalid=0
    for phase in ('val','rest'):
        for path in sorted((RUN/'features'/phase).glob('*.npz')):
            receipt=path.with_suffix('.json')
            if not receipt.exists():
                assert args.partial,f'Uncommitted block {path}';continue
            note=read_json(receipt)
            assert note['protocol_sha256']==protocol_hash and note['sha256']==sha(path)
            with np.load(path,allow_pickle=False) as archive:
                f={k:archive[k] for k in archive.files}
                assert list(f['ids'])==note['ids'];n=len(f['ids'])
                assert f['features'].shape==(n,8,2048) and np.isfinite(f['features']).all()
                assert f['dino'].shape==f['dino_common'].shape==(n,7,2)
                assert f['region'].shape==(n,5,2048) and f['rgb_sha256'].shape==(n,8)
                for j,index in enumerate(f['indices']):
                    index=int(index);assert index not in seen;seen.add(index)
                    row=rows[index];assert row['id']==f['ids'][j]
                    assert (row['split']=='val')==(phase=='val')
                    valid=row['asset_pair_valid'];invalid+=not valid
                    for name in ('dino','dino_common'):
                        value=f[name][j]
                        if valid:
                            assert np.isfinite(value).all() and (value>=0).all()
                            assert value[0,1]==0,'DINO input against itself must be zero'
                        else:assert np.isnan(value).all()
                    if row['experiment']=='B' and valid:assert np.isfinite(f['region'][j]).all()
                    else:assert np.isnan(f['region'][j]).all()
                    key=(row['experiment'],row['key']);h=str(f['rgb_sha256'][j,0])
                    if key in gt_hashes:assert gt_hashes[key]==h
                    else:gt_hashes[key]=h
                    counts[(row['experiment'],row['quality'],row['split'])]+=1
            assert note['actual_dit_calls']==note['logical_predictions']==n*6
            assert [x['timestep'] for x in note['events_first_record']]==list(GRID)
            assert all(x['dit_calls']==x['denoise_calls']==1 for x in note['events_first_record'])
            calls+=note['actual_dit_calls'];chunks+=1
    if not args.partial:
        assert seen==set(range(len(rows))) and calls==292200
        for path,expected in EXPECTED.items():assert sha(path)==expected,path
        analysis=read_json(RUN/'audit/analysis_execution_identity.json')
        for name,expected in analysis['sources'].items():assert sha(ROOT/'harmonizer_eval'/name)==expected,name
        lock=read_json(RUN/'audit/selection_lock.json')
        assert lock['protocol_sha256']==protocol_hash and lock['source_split']=='val'
        receipts={p.name:sha(p) for p in sorted((RUN/'features/val').glob('*.json'))}
        assert lock['validation_receipts_sha256']==digest(receipts)
        for name in ('A_all','B_all','next50_all','A_val','B_val','A_test','B_test','next50_independent','next50_overlap','A_on_B_all','A_on_B_val','A_on_B_test'):
            path=RUN/'bootstrap'/f'{name}.npz';note=read_json(path.with_suffix('.json'))
            assert note['sha256']==sha(path) and note['protocol_sha256']==protocol_hash
            with np.load(path,allow_pickle=False) as f:
                assert f['fids'].shape[0]==1000 and np.isfinite(f['fids']).all()
                assert np.all(f['scene_draw_counts'].sum(1)==len(f['scenes']))
        for name in ('point_curves.json','test_effects.json','t350_regions.json','scene_curves.json',
                     'A_on_B_paired_contrasts.json','semantic_sensitivity.json','fixed_choice_dino_effects.json','test_policy_diagnostics.json'):
            assert (RUN/'reports'/name).is_file(),name
    result={'status':'partial' if args.partial else 'passed','protocol_sha256':protocol_hash,
            'records':len(seen),'expected_records':len(rows),'chunks':chunks,'verified_dit_calls':calls,
            'invalid_asset_records_retained_for_full_fid':invalid,'log_split_leakage':False,
            'counts':{'/'.join(k):v for k,v in sorted(counts.items())},
            'runtime_sources_unchanged':True,'source_manifests_unchanged':True,
            'missing_indices':sorted(set(range(len(rows)))-seen) if not args.partial else len(rows)-len(seen)}
    save_json(RUN/'audit'/('partial_integrity.json' if args.partial else 'final_integrity.json'),result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
