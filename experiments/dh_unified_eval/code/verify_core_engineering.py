"""Check actual model feature artifacts and same-image score identities."""
import json
import numpy as np
from core_metrics import ROOT, imported, save, sha


def main():
    cfg=json.loads((ROOT/'configs/core_metrics_v1.json').read_text())
    values={}
    for metric,shape in [('fid',(16,2048)),('fvd',(2,400)),('lpips',(2,))]:
        directory=ROOT/'engineering/gt'/metric
        receipt=json.loads((directory/'receipt.json').read_text())
        assert receipt['status']=='complete' and receipt['runtime']['engineering']
        assert receipt['output_sha256']==sha(directory/'values.npz')
        assert receipt['identity']['protocol_sha256']==sha(ROOT/'configs/core_metrics_v1.json')
        with np.load(directory/'values.npz',allow_pickle=False) as arrays:
            value=arrays['values'];ids=arrays['ids']
        assert value.shape==shape and value.dtype==np.float32 and np.isfinite(value).all()
        assert len(set(ids.tolist()))==len(ids)
        values[metric]=value
    assert float(np.abs(values['lpips']).max())==0.0
    acfg=json.loads((ROOT/'configs/aggregation_v1.json').read_text())
    fid=imported(acfg['fid_implementation'],'existing_fid_analysis',acfg['fid_implementation_sha256'])
    fvd=imported(cfg['fvd']['implementation'],'existing_fvd_analysis',cfg['fvd']['implementation_sha256'])
    stats=fid.statistics(values['fid'])
    fid_self=fid.standard_fid(stats,stats)
    fvd_self=fvd.frechet(values['fvd'],values['fvd'])
    assert abs(fid_self['raw_fid'])<=0.001 and fvd_self<=1e-8
    out=dict(status='passed',scope='Actual Inception/I3D/VGG forwards on fixed GT engineering inputs; no model quality claim',
        fid_actual_shape=list(values['fid'].shape),fvd_actual_shape=list(values['fvd'].shape),
        lpips_self_values=values['lpips'].tolist(),fid_self=fid_self,fvd_self=fvd_self,
        seven_metric_protocol_complete=False,unresolved_metrics=cfg['unresolved_metrics'],
        protocol_sha256=sha(ROOT/'configs/core_metrics_v1.json'),code_sha256=sha(__file__))
    save(ROOT/'audit/core_engineering_verification_v1.json',out)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    main()
