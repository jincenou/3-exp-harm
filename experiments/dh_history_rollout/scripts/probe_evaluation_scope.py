#!/usr/bin/env python3
"""Actual frozen Predictions reader: global vs condition scopes on complete val."""
import json
from pathlib import Path
from evaluate import Sources, Predictions
from history_protocol import canonical_sha
from scope_evaluation import scoped_arguments
from metric_utils import sha256,save_json

root=Path(__file__).resolve().parents[1]
source=Sources(root/'audit/data_val_matched_frames.jsonl')
protocol=canonical_sha(json.loads((root/'configs/protocol_v1.json').read_text()))
global_index=Predictions(root/'runs/val_v1',source,protocol)
checks=[]
for group in sorted(source.groups):
    seq,step,edit=group
    args=['scripts/evaluate.py','--manifest','audit/data_val_matched_frames.jsonl','--predictions',str(root/'runs/val_v1'),
        '--sequence',seq,'--step',str(step),'--edit-mode',edit]
    scoped,receipt=scoped_arguments(args)
    index=Predictions(Path(receipt['selected_root']),source,protocol)
    records={k:v for k,v in global_index.rows.items() if k[:3]==group}
    headers={k:v for k,v in global_index.headers.items() if k[:3]==group}
    expected={k:v for k,v in global_index.expected.items() if k[:3]==group}
    assert records==index.rows,(group,'rows')
    assert headers==index.headers,(group,'headers')
    assert expected==index.expected,(group,'expected')
    assert scoped[scoped.index('--manifest')+1]=='audit/data_val_matched_frames.jsonl'
    checks.append({'group':group,'records':len(records),'branches':len(headers),'exact_equal':True})
save_json(root/'audit/evaluation_scope_equivalence.json',{'status':'passed','groups':checks,'total_records':sum(c['records'] for c in checks),
    'evaluate_sha256':sha256(root/'scripts/evaluate.py'),'metric_utils_sha256':sha256(root/'scripts/metric_utils.py'),
    'wrapper_sha256':sha256(root/'scripts/scope_evaluation.py'),'full_manifest_retained':True})
print(json.dumps({'status':'passed','groups':len(checks),'records':sum(c['records'] for c in checks)}))
