"""Compare exact hashes of paired engineering paths; no blanket equivalence claim."""
from pathlib import Path
import json

RUN=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
results={p.parent.name:read(p) for p in sorted((RUN/'probes_v2').glob('*/result.json'))}
pairs={}
for branch in ['B1','B2']:
    left=RUN/'probes_v2'/f'{branch}_512_gpu';right=RUN/'probes_v2'/f'{branch}_512_cpu'
    if results.get(left.name,{}).get('status')!='passed' or results.get(right.name,{}).get('status')!='passed':
        pairs[branch]={'status':'not_comparable_both_updates_not_passed'};continue
    initial=read(left/'initial_parameter_hashes.json')==read(right/'initial_parameter_hashes.json')
    samples=read(left/'samples.json')==read(right/'samples.json')
    steps=[]
    for i in (1,2):
        a=read(left/f'update{i}_hashes.json');b=read(right/f'update{i}_hashes.json')
        ea=results[left.name]['updates'][i-1];eb=results[right.name]['updates'][i-1]
        mismatches={part:[n for n in a[part] if a[part][n]!=b[part].get(n)] for part in a}
        steps.append({'step':i,'outputs_bitwise_equal':all(x['output_hash']==y['output_hash'] for x,y in zip(ea['micros'],eb['micros'])),
           'losses_equal':all(all(x[k]==y[k] for k in ['loss','mse','lpips','temporal']) for x,y in zip(ea['micros'],eb['micros'])),
           'mismatch_counts':{k:len(v) for k,v in mismatches.items()},'mismatches':mismatches})
    exact=initial and samples and all(s['outputs_bitwise_equal'] and s['losses_equal'] and not any(s['mismatch_counts'].values()) for s in steps)
    pairs[branch]={'status':'bitwise_equal_on_tested_steps' if exact else 'numerical_difference_detected',
      'initial_parameters_equal':initial,'samples_equal':samples,'steps':steps,
      'scope':'Two optimizer updates with two real W9 supervised windows per update at512x288. This does not establish1024 baseline equivalence, DDP equivalence, long-training or final metric equivalence.'}
summary={'engineering_only':True,'formal_training_started':False,'cases':{},'paired_cpu_storage_comparison':pairs}
for name,r in results.items():
    record={'status':r['status'],'phase':r.get('phase'),'error':r.get('error')}
    if r['status']=='passed':
        record.update(updates=len(r['updates']),peak_allocated_gib=max(x['peak_allocated_bytes'] for x in r['updates'])/2**30,
                      peak_reserved_gib=max(x['peak_reserved_bytes'] for x in r['updates'])/2**30,
                      max_host_rss_gib=max(x['max_host_rss_bytes'] for x in r['updates'])/2**30,
                      mean_update_seconds_including_audit=sum(x['update_wall_seconds_including_audit'] for x in r['updates'])/len(r['updates']))
    else:record.update(completed_updates=r.get('completed_updates'),peak_allocated_gib=r.get('peak_allocated_bytes',0)/2**30)
    summary['cases'][name]=record
(RUN/'summary_v2.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='paired_cpu_storage_comparison'},ensure_ascii=False,indent=2))
print('PAIRS',json.dumps({k:v['status'] for k,v in pairs.items()}))
