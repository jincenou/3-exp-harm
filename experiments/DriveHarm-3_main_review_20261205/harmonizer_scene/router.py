"""Train-log grouped representation selection; locked input-only global classifier."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .prepare import RUN,sha,save

def features(stage):
    shards=sorted((RUN/f'features/{stage}').glob('shard_*'))
    if len(shards)!=8 or not all((p/'complete.json').exists() for p in shards):raise RuntimeError('All eight feature shards required')
    found={}
    for path in sorted((RUN/f'features/{stage}').glob('shard_*/chunk_*.npz')):
        with np.load(path) as z:
            for i,key in enumerate(z['ids'].tolist()):
                if key in found:raise RuntimeError('Duplicate feature ID')
                found[key]=(z['semantic'][i],z['degradation'][i])
    return found

def matrix(rows,found,mode):
    a=np.stack([found[r['pair_id']][0] for r in rows]);b=np.stack([found[r['pair_id']][1] for r in rows])
    return a if mode=='semantic' else b if mode=='degradation' else np.concatenate([a,b],axis=1)

def weights(rows):
    logs=sorted({r['log_token'] for r in rows});n={l:sum(r['log_token']==l for r in rows) for l in logs}
    labels={r['log_token']:r['environment_index'] for r in rows};counts={c:sum(v==c for v in labels.values()) for c in (0,1)}
    if not all(counts.values()):raise RuntimeError('Both classes required')
    w=np.array([1/(counts[r['environment_index']]*n[r['log_token']]) for r in rows]);return w/w.sum()*len(rows)

def score(rows,pred):
    actual=np.array([r['environment_index'] for r in rows]);out={}
    for log in sorted({r['log_token'] for r in rows}):
        mask=np.array([r['log_token']==log for r in rows]);out[log]={'class':int(actual[mask][0]),'accuracy':float((actual[mask]==pred[mask]).mean()),'pairs':int(mask.sum())}
    per_class={str(c):float(np.mean([x['accuracy'] for x in out.values() if x['class']==c])) for c in (0,1)}
    return {'log_balanced_balanced_accuracy':sum(per_class.values())/2,'per_class':per_class,'per_log':out}

def fit(x,rows,c):
    w=weights(rows);scaler=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=c,max_iter=2000,random_state=42,solver='lbfgs').fit(scaler.transform(x),[r['environment_index'] for r in rows],sample_weight=w)
    if max(model.n_iter_)>=2000:raise RuntimeError('Classifier failed to converge')
    return scaler,model

def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');a=p.parse_args()
    if a.test:
        lock=json.loads((RUN/'routing/lock.json').read_text());found=features('test');report={}
        with np.load(RUN/'routing/classifier.npz') as z:
            for split in ['test','night']:
                rows=list(map(json.loads,(RUN/f'data/{split}.jsonl').open()));x=matrix(rows,found,lock['representation']);logits=((x-z['mean'])/z['scale'])@z['coef'].T+z['intercept'];prob=1/(1+np.exp(-logits[:,0]));pred=(prob>=.5).astype(int)
                assignments=[{'pair_id':r['pair_id'],'expert':int(y),'rain_wet_probability':float(v),'environment':r['environment'],'log_token':r['log_token']} for r,y,v in zip(rows,pred,prob)]
                save(RUN/f'routing/{split}_assignments.json',assignments)
                if split=='test':report[split]=score(rows,pred)
                else:report[split]={'status':'unseen class for classifier; no night classification accuracy claim','predicted_wet':int(pred.sum()),'records':len(rows)}
        save(RUN/'routing/test_report.json',report);print(json.dumps(report,ensure_ascii=False));return
    if (RUN/'routing/lock.json').exists():raise RuntimeError('Router already locked')
    found=features('development');train=list(map(json.loads,(RUN/'data/train.jsonl').open()));val=list(map(json.loads,(RUN/'data/val.jsonl').open()))
    log_class={r['log_token']:r['environment_index'] for r in train};folds={}
    for c in (0,1):
        logs=sorted([l for l,v in log_class.items() if v==c],key=lambda l:hashlib.sha256(('42:'+l).encode()).hexdigest())
        folds.update({l:i%3 for i,l in enumerate(logs)})
    report={};fitted={}
    for mode in ['semantic','degradation','combined']:
        x=matrix(train,found,mode);xv=matrix(val,found,mode);candidates=[]
        for c in [.01,.1,1.,10.]:
            scores=[]
            for fold in range(3):
                tr=np.array([folds[r['log_token']]!=fold for r in train]);va=~tr
                tr_rows=[r for r,m in zip(train,tr) if m];va_rows=[r for r,m in zip(train,va) if m]
                scaler,model=fit(x[tr],tr_rows,c);scores.append(score(va_rows,model.predict(scaler.transform(x[va]))))
            candidates.append({'C':c,'folds':scores,'mean':float(np.mean([s['log_balanced_balanced_accuracy'] for s in scores]))})
        best=max(candidates,key=lambda q:q['mean']);scaler,model=fit(x,train,best['C']);pred=model.predict(scaler.transform(xv))
        report[mode]={'cross_validation':candidates,'C':best['C'],'validation':score(val,pred)};fitted[mode]=(scaler,model)
    selected=max(report,key=lambda m:report[m]['validation']['log_balanced_balanced_accuracy']);scaler,model=fitted[selected]
    out=RUN/'routing';out.mkdir(exist_ok=True)
    np.savez(out/'classifier.npz',mean=scaler.mean_,scale=scaler.scale_,coef=model.coef_,intercept=model.intercept_)
    save(out/'development_report.json',report)
    save(out/'lock.json',{'representation':selected,'C':report[selected]['C'],'classes':['day_ordinary','day_rain_wet'],
         'classifier_sha256':sha(out/'classifier.npz'),'protocol_sha256':sha(RUN/'protocol.json'),
         'source_sha256':{'router.py':sha(__file__),'features.py':sha(Path(__file__).with_name('features.py'))},
         'validation_log_balanced_balanced_accuracy':report[selected]['validation']['log_balanced_balanced_accuracy'],
         'test_used_for_selection':False,'tie_rule':'semantic before degradation before combined; lower C first',
         'classifier_training_logs':sorted(log_class)})
    x=matrix(val,found,selected);prob=model.predict_proba(scaler.transform(x))[:,1]
    save(out/'val_assignments.json',[{'pair_id':r['pair_id'],'expert':int(v>=.5),'rain_wet_probability':float(v)} for r,v in zip(val,prob)])
    print('ROUTER_LOCKED',selected,report[selected]['validation']['log_balanced_balanced_accuracy'],flush=True)

if __name__=='__main__':main()
