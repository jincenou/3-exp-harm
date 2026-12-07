"""Require actual eight-device updates and a resumed complete engineering ledger."""
import json
import hashlib
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent.parent/'runs/rank_20261205'
    out=root/'training/engineering_rank'
    read=lambda p:json.loads(p.read_text())
    status=read(out/'status.json')
    if status['status']!='complete' or status['step']!=4 or status['samples_consumed']!=32 or not status['engineering']:
        raise RuntimeError('Engineering ledger did not finish')
    initial=[read(out/f'rank{i}.json') for i in range(8)]
    resumed=[read(out/f'resume_rank{i}.json') for i in range(8)]
    final=[read(out/f'final_rank{i}.json') for i in range(8)]
    if len({x['gpu_uuid'] for x in initial})!=8 or len({x['gpu_uuid'] for x in resumed})!=8:
        raise RuntimeError('Eight distinct GPUs were not used')
    if len({x['adapter_sha256'] for x in final})!=1 or len({x['frozen_sha256'] for x in final})!=1:
        raise RuntimeError('Distributed parameter identities disagree')
    if len({x['initial_adapter_sha256'] for x in initial})!=1:
        raise RuntimeError('Initial states differ')
    ledger=list(map(json.loads,(root/'audit/engineering_ledger.jsonl').read_text().splitlines()))
    for index in range(8):
        if initial[index]['sample_witness'][0]!=ledger[index]['pair_id']:
            raise RuntimeError('First batch does not match frozen sample order')
        if resumed[index]['sample_witness'][0]!=ledger[16+index]['pair_id']:
            raise RuntimeError('Resume consumed the wrong sample offset')
        for row in (initial[index],resumed[index]):
            event=row['actual_forward']
            if event['dit_calls']!=1 or event['denoise_calls']!=1 or event['sigma']!=0.25:
                raise RuntimeError('Single-step runtime proof failed')
            for head in ('.router.','.strength.'):
                if sum(v for k,v in row['gate_gradient_norms'].items() if head in k)<=0:
                    raise RuntimeError('Missing gate gradient')
        if not final[index]['single_dit_call'] or final[index]['samples_consumed']!=32:
            raise RuntimeError('Incomplete rank receipt')
    rows=list(map(json.loads,(out/'train.jsonl').read_text().splitlines()))
    if [r['step'] for r in rows]!=[1,2,3,4] or any(r['actual_batch_size']!=8 for r in rows):
        raise RuntimeError('Wrong update sequence')
    result={'status':'passed','mode':'rank','engineering_only':True,'replicas':8,
        'steps':4,'samples':32,'resume_after_step':2,'resume_offset_verified':16,
        'distinct_gpu_count':8,'first_batch_exact':True,'same_initial_adapter':True,
        'adapter_sha256':final[0]['adapter_sha256'],'frozen_sha256':final[0]['frozen_sha256'],
        'single_dit_and_denoise_all_ranks':True,'all_gate_gradients_nonzero':True,
        'training_code_sha256':read(out/'effective.json')['training_code_sha256'],
        'checkpoints_only_for_engineering':True}
    (root/'audit/ddp.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RANK_EIGHT_GPU_RESUME_PASSED',flush=True)


if __name__=='__main__':main()
