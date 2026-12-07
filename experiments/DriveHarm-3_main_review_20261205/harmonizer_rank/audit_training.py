"""Inspect actual final tensors and all-rank receipts, not merely queue status."""
import hashlib
import json
import math
from pathlib import Path
import torch
from .freeze import BASE,RUN,read,sha


def tensor_sha(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    protocol=read(RUN/'protocol.json');ledger=list(map(json.loads,(RUN/'data/ledger_uniform_02.jsonl').read_text().splitlines()))
    consumed=hashlib.sha256(''.join(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n' for x in ledger).encode()).hexdigest()
    initial=torch.load(protocol['methods']['static']['initial_adapter'],map_location='cpu',weights_only=False)['adapter']
    outputs={}
    for mode in ('static','strength','rank'):
        path=RUN/f'training/{mode}/final.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        status=read(path.parent/'status.json');identity=checkpoint['identity'];effective=read(path.parent/'effective.json')
        assert checkpoint['complete'] and status['status']=='complete'
        assert checkpoint['step']==status['step']==3208 and checkpoint['samples_consumed']==25664
        assert not identity['engineering'] and identity['routing_mode']==mode
        assert identity['config_sha256']==protocol['config_sha256'][mode]
        assert identity['manifest_sha256']==protocol['data_sha256']['train.jsonl']
        assert identity['ledger_sha256']==protocol['data_sha256']['ledger_uniform_02.jsonl']
        assert identity['training_code_sha256']==protocol['training_source_sha256']
        assert checkpoint['consumed_ledger_sha256']==status['consumed_ledger_sha256']==consumed
        assert math.isclose(checkpoint['sum_weights_consumed'],sum(x['weight'] for x in ledger),abs_tol=1e-8)
        tensors=checkpoint['adapter'];actual=tensor_sha(tensors)
        assert actual==checkpoint['adapter_sha256'] and all(torch.isfinite(v).all() for v in tensors.values())
        assert sum(v.numel() for v in tensors.values())==protocol['methods'][mode]['trainable_parameters']
        assert all(not torch.equal(tensors[k],v) for k,v in initial.items())
        receipts=[read(path.parent/f'final_rank{i}.json') for i in range(8)]
        first=[read(path.parent/f'rank{i}.json') for i in range(8)]
        assert len({x['gpu_uuid'] for x in first})==8
        assert all(x['adapter_sha256']==actual and x['frozen_sha256']==checkpoint['frozen_sha256'] and x['single_dit_call'] for x in receipts)
        assert checkpoint['frozen_sha256']==read(RUN/'audit/ddp.json')['frozen_sha256']
        logs=list(map(json.loads,(path.parent/'train.jsonl').read_text().splitlines()))
        assert [x['step'] for x in logs]==list(range(1,3209))
        assert all(x['actual_batch_size']==8 and x['world_size']==8 and math.isfinite(x['loss']) for x in logs)
        assert effective['optimizer_reset_at_branch'] and effective['seed']==42 and effective['resolution']==[576,1024]
        outputs[mode]={'path':str(path),'sha256':sha(path),'adapter_tensor_sha256':actual,'parameters':sum(v.numel() for v in tensors.values()),
            'steps':3208,'samples':25664,'all_eight_replicas_equal':True,'all_low_rank_factors_updated':True,
            'frozen_sha256':checkpoint['frozen_sha256'],'ledger_digest':consumed,'status_sha256':sha(path.parent/'status.json')}
    result={'status':'passed','methods':outputs,'protocol_sha256':sha(RUN/'protocol.json'),'source_sha256':sha(__file__)}
    (RUN/'audit/training_complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ALL_FORMAL_TRAINING_VERIFIED',flush=True)


if __name__=='__main__':main()
