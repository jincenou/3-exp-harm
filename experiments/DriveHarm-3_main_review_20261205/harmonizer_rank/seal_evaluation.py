"""Freeze executable evaluation identity after existing reference checks pass."""
import ast
import json
from .freeze import BASE,RUN,read,sha


def main():
    for name in ('training_complete','reference_final','intervention_preflight','shared_preflight'):
        assert read(RUN/f'audit/{name}.json')['status']=='passed',name
    sources=list((BASE/'harmonizer_rank').rglob('*.py'))
    sources+=list((BASE/'harmonizer_rank/configs').glob('*.json'))
    sources+=list((BASE/'harmonizer_eval').glob('*.py'))
    sources+=[BASE/'run_rank.sh',BASE/'run_eval.sh',BASE/'vendor/existing_moe/adapter_autocast.py']
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text())
    hashes={str(p.relative_to(BASE)):sha(p) for p in sorted(set(sources))}
    plan={'schema':1,'command':['python','-u','-m','harmonizer_rank.evaluate'],
        'source_sha256':hashes,'training_protocol_sha256':sha(RUN/'protocol.json'),
        'final_checkpoints':{m:r['sha256'] for m,r in read(RUN/'audit/training_complete.json')['methods'].items()},
        'reference_audit_sha256':sha(RUN/'audit/reference_final.json'),
        'gpus':list(range(8)),'new_training':False,
        'native':{'methods':['U','static','strength','rank'],'val':2810,'test':2750,'size_wh':[1024,576]},
        'shared':{'methods':['official_A0','U','static','strength','rank'],'generated':2780,'scored':2732,'size_wh':[512,288]},
        'interventions':{'checkpoint':'rank_final3208','split':'val','records':2810,'cases':21,
            'modes':['normal','uniform','global','shift','matched_norm'],'layers':[4,9,14,19,'all']},
        'finish':'Computational completion is separate from visual and scientific review'}
    path=RUN/'evaluation_plan.json'
    if path.exists():assert read(path)==plan,'Refuse to change a sealed evaluation plan'
    else:path.write_text(json.dumps(plan,indent=2,allow_nan=False)+'\n')
    print('EVALUATION_PLAN_SEALED',sha(path),flush=True)


if __name__=='__main__':main()
