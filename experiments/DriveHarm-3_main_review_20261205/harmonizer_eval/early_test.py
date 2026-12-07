"""Read completed test records while remaining descriptive cohorts continue."""
import numpy as np
import torch
from .common import *
from .analyze import load_arrays,curve


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rows,values=load_arrays();test=[r for r in rows if r['split']=='test']
    assert {r['index'] for r in test}<=set(values),'Test coverage incomplete'
    selection=read_json(RUN/'audit/selection_lock.json');result={}
    for ex in ('A','B'):
        data={q:curve([r for r in test if r['experiment']==ex and r['quality']==q],values) for q in ('production','5k')}
        choice=selection['experiments'][ex];order=['input',*GRID];a,b,c=[order.index(choice[k]) for k in ('a','b','c')]
        p=np.array(data['production']['fid']);k=np.array(data['5k']['fid'])
        result[ex]={'curves':data,'choices':{k:choice[k] for k in ('a','b','c')},
            'E_prod':float(p[b]-p[a]),'E_5k':float(k[a]-k[b]),
            'G_prod':float(p[c]-p[a]),'G_5k':float(k[c]-k[b]),'G_mean':float((p[c]-p[a]+k[c]-k[b])/2)}
    save_json(RUN/'reports/completed_test_preview.json',{'selection_lock_sha256':sha(RUN/'audit/selection_lock.json'),
        'status':'complete test coverage; full descriptive cohorts pending','results':result})
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
