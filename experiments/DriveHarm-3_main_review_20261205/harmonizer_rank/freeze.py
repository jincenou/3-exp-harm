"""Freeze the accepted recipe after real preflights and complete data auditing."""
import json
import hashlib
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
RUN=BASE/'runs/rank_20261205'


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def main():
    checks={name:read(RUN/f'audit/{name}.json') for name in ('check','ddp','data','shared_preflight')}
    if not checks['check']['passed'] or any(checks[name]['status']!='passed' for name in ('ddp','data','shared_preflight')):
        raise RuntimeError('A required engineering gate has not passed')
    for name,value in checks['ddp']['training_code_sha256'].items():
        if sha(BASE/'harmonizer_rank'/name)!=value:raise RuntimeError('Training source changed after DDP preflight: '+name)
    configs={mode:read(BASE/f'harmonizer_rank/configs/{mode}.json') for mode in ('static','strength','rank')}
    comparable=[{k:v for k,v in cfg.items() if k not in ('routing_mode','trainable_parameters')} for cfg in configs.values()]
    if any(cfg!=comparable[0] for cfg in comparable):raise RuntimeError('Training recipes are not matched')
    cfg=configs['static']
    for path,expected in ((cfg['checkpoint'],cfg['checkpoint_sha256']),(cfg['initial_adapter'],cfg['initial_adapter_sha256'])):
        if sha(path)!=expected:raise RuntimeError('Initialization identity changed')
    protocol={'schema':1,'scope':'Original native controlled rank study; separate common evaluation',
        'goal_document':{'path':str(BASE/'多专家实验目标与评测方案_20261205.md'),'sha256':sha(BASE/'多专家实验目标与评测方案_20261205.md')},
        'methods':configs,'training_source_sha256':checks['ddp']['training_code_sha256'],
        'config_sha256':{mode:sha(BASE/f'harmonizer_rank/configs/{mode}.json') for mode in configs},
        'data_sha256':checks['data']['manifest_sha256'],
        'engineering_sha256':{name:sha(RUN/f'audit/{name}.json') for name in checks},
        'shared_records':{'path':str(BASE/'runs/shared_moe_512x288_20261205/records.jsonl'),
                          'sha256':sha(BASE/'runs/shared_moe_512x288_20261205/records.jsonl')},
        'shared_clips':{'path':str(BASE/'runs/shared_extensions_512x288_20261205/clips.jsonl'),
                        'sha256':sha(BASE/'runs/shared_extensions_512x288_20261205/clips.jsonl')},
        'primary':'Native scene-equal LPIPS after averaging exposure variants',
        'comparisons':[['strength','static'],['rank','strength'],['rank','static']],
        'selection':'Fixed final at 3208; validation diagnostic only; no test-based selection',
        'training_gpus':list(range(8)),'seed':42,'ledger_seed':1042,
        'interventions':['uniform','global','shift','matched_norm'],
        'native_precision':'original global BF16 autocast; FP32 adapter and optimizer',
        'shared_precision':'common backbone; adapter-local BF16 autocast; router FP32; TF32 disabled',
        'near_zero_rule':'Freeze using training-only engineering measurements before intervention outcomes',
        'quality_claim':'No formal new training results available at protocol freeze'}
    path=RUN/'protocol.json'
    if path.exists():
        if read(path)!=protocol:raise RuntimeError('Refuse to overwrite a frozen protocol')
    else:path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    print('RANK_PROTOCOL_FROZEN',sha(path),flush=True)


if __name__=='__main__':main()
