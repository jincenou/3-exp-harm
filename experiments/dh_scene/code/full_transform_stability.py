"""Additional log bootstrap refitting normalization, PCA and all candidate centers."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from cluster import (ROOT,PROTOCOL,read_rows,load_features,balanced_weights,
                     fit_representation,balanced_diagnostic_indices,save_json,sha)

ADDITIONAL={
    'scope':'refit mean,scale,PCA and KMeans under resampled training logs',
    'registered_after':'methodological blind review of fixed-transform bootstrap',
    'uses_new_restoration_results':False,'uses_test':False,
    'seed':20261203,'replicates':12,'k':[2,3,4],
    'train_and_val_median_ari_min':0.8,
    'interpretation':'additional sensitivity gate; original screening remains required',
}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--daclip-features',default=str(ROOT/'features/daclip'))
    parser.add_argument('--out',default=str(ROOT/'features/selection'))
    parser.add_argument('--receipt',default=str(ROOT/'audit/features_full_transform_stability.json'))
    parser.add_argument('--backends',nargs='+',choices=['harmonizer','daclip'],default=['harmonizer','daclip'])
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    protocol=ROOT/'configs/full_transform_stability.json'
    if protocol.exists() and json.loads(protocol.read_text())!=ADDITIONAL:
        raise RuntimeError('Additional stability protocol changed')
    save_json(protocol,ADDITIONAL)
    train_rows=read_rows(ROOT/'data/train.jsonl');val_rows=read_rows(ROOT/'data/val.jsonl')
    weights=balanced_weights(train_rows)
    train_logs=np.asarray([row['log'] for row in train_rows]);logs=np.unique(train_logs)
    train_indices=balanced_diagnostic_indices(train_rows);val_indices=balanced_diagnostic_indices(val_rows)
    rng=np.random.default_rng(ADDITIONAL['seed'])
    draws=[Counter(rng.choice(logs,len(logs),replace=True).tolist()) for _ in range(ADDITIONAL['replicates'])]
    result=[]
    for backend in args.backends:
        feature_path=Path(args.daclip_features) if backend=='daclip' else ROOT/'features/harmonizer'
        raw,_=load_features(feature_path,train_rows+val_rows)
        raw_train=raw[:len(train_rows)];raw_val=raw[len(train_rows):]
        mean,scale,components,_=fit_representation(raw_train,weights,PROTOCOL['pca_dimensions'])
        train=((raw_train-mean)/scale)@components.T;val=((raw_val-mean)/scale)@components.T
        base={k:KMeans(n_clusters=k,n_init=PROTOCOL['kmeans_n_init'],random_state=PROTOCOL['seed']).fit(train,sample_weight=weights) for k in ADDITIONAL['k']}
        reference={k:(model.predict(train[train_indices]),model.predict(val[val_indices])) for k,model in base.items()}
        all_records={k:[] for k in ADDITIONAL['k']}
        for iteration,counts in enumerate(draws):
            resampled=weights*np.asarray([counts[log] for log in train_logs]);resampled/=resampled.sum()
            mean,scale,components,_=fit_representation(raw_train,resampled,PROTOCOL['pca_dimensions'])
            train=((raw_train-mean)/scale)@components.T;val=((raw_val-mean)/scale)@components.T
            for k in ADDITIONAL['k']:
                fitted=KMeans(n_clusters=k,n_init=20,random_state=1000+k*100+iteration).fit(train,sample_weight=resampled)
                record={'iteration':iteration,'train_ari':float(adjusted_rand_score(reference[k][0],fitted.predict(train[train_indices]))),'val_ari':float(adjusted_rand_score(reference[k][1],fitted.predict(val[val_indices]))),'sampled_log_counts':dict(counts)}
                all_records[k].append(record)
            print(json.dumps({'backend':backend,'replicate':iteration+1,'total':len(draws)}),flush=True)
        for k,records in all_records.items():
            a=float(np.median([r['train_ari'] for r in records]));b=float(np.median([r['val_ari'] for r in records]))
            item={'backend':backend,'k':k,'median_train_ari':a,'median_val_ari':b,'passed':min(a,b)>=ADDITIONAL['train_and_val_median_ari_min'],'records':records}
            result.append(item)
            save_json(out/f'full_{backend}_k{k}.json',item)
            print(json.dumps({key:value for key,value in item.items() if key!='records'}),flush=True)
    save_json(args.receipt,{'status':'completed','scope':ADDITIONAL,'protocol_sha256':sha(protocol),'code_sha256':sha(__file__),'base_cluster_code_sha256':sha(ROOT/'code/cluster.py'),'train_sha256':sha(ROOT/'data/train.jsonl'),'val_sha256':sha(ROOT/'data/val.jsonl'),'daclip_feature_path':str(Path(args.daclip_features)),'results':result})

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
