#!/usr/bin/env python3
"""Restrict journal discovery to one completed condition, retaining full manifest.

The frozen evaluator and metric implementation are executed unchanged. Absolute
prediction PNG paths and the set of rows used by the selected evaluation are
unchanged. This avoids reading other workers' still-appending journals.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]

def single(args,flag):
    positions=[i for i,x in enumerate(args) if x==flag]
    if len(positions)!=1:return None
    i=positions[0]
    return args[i+1] if i+1<len(args) else None

def scoped_arguments(args):
    updated=list(args)
    seq,step,edit=(single(args,k) for k in ['--sequence','--step','--edit-mode'])
    root=single(args,'--predictions')
    if not all([seq,step,edit,root]):return updated,None
    original=Path(root).resolve()
    if original not in [(ROOT/'runs/val_v1').resolve(),(ROOT/'runs/long_v1').resolve()]:return updated,None
    selected=original/seq/f'step{int(step)}'/edit
    if not selected.is_relative_to(original):raise ValueError('Foreign selected prediction directory')
    receipts=[]
    for branch in ['A0','A1','A2','A3','restart','clean','sham','perturb']:
        directory=selected/branch
        summary=json.loads((directory/'summary.json').read_text())
        header=json.loads((directory/'run.json').read_text())
        if not summary.get('complete',summary.get('status')=='complete'):
            raise ValueError(f'Incomplete selected branch {directory}')
        if header['key']!=[seq,int(step),edit] or header['branch']!=branch:
            raise ValueError(f'Selected branch identity mismatch {directory}')
        receipts.append({'branch':branch,'files':{name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
            for name in ['run.json','summary.json','predictions.jsonl']}})
    updated[updated.index('--predictions')+1]=str(selected)
    return updated,{'original_root':str(original),'selected_root':str(selected),'key':[seq,int(step),edit],
        'branches':receipts,'manifest_unchanged':single(args,'--manifest'),'evaluation_code_unchanged':True}

def main():
    args,receipt=scoped_arguments(sys.argv[1:])
    if receipt:
        receipt.update(time_utc=datetime.now(timezone.utc).isoformat(),wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            original_arguments=sys.argv[1:],scoped_arguments=args)
        folder=ROOT/'audit/evaluation_input_scopes';folder.mkdir(parents=True,exist_ok=True)
        name=hashlib.sha256(str(receipt['key']).encode()).hexdigest()[:16]+'.json'
        path=folder/name
        if path.exists():
            previous=json.loads(path.read_text())
            for k in ['original_root','selected_root','key','branches','manifest_unchanged','wrapper_sha256']:
                if previous[k]!=receipt[k]:raise ValueError(f'Evaluation scope changed: {path}')
        else:path.write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({'evaluation_journal_scope':receipt['selected_root'],'manifest':receipt['manifest_unchanged']}),flush=True)
    os.execv(sys.executable,[sys.executable,'-u','-B',*args])

if __name__=='__main__':main()
