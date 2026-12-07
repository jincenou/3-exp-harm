"""Training-only balanced representation fitting and log-supported K selection."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

ROOT=Path('/mnt/ojc/workplace2/dh_scene')
PROTOCOL={
    'seed':42,'pca_dimensions':32,'candidate_k':[2,3,4],'kmeans_n_init':20,
    'log_bootstraps':12,'median_ari_min':0.80,'train_group_weight_min':0.10,
    'val_group_weight_min':0.05,'log_group_fraction_min':0.05,
    'train_log_support_min':3,'val_log_support_min':2,
    'largest_log_fraction_max':0.50,'camera_or_location_weighted_nmi_max':0.65,
    'selection_order':['smallest K','highest minimum train/val bootstrap median ARI','lowest maximum camera/location NMI','backend name'],
    'test_data_used':False,
}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def read_rows(path):
    return list(map(json.loads,Path(path).read_text().splitlines()))

def balanced_weights(rows):
    """Equal logs, equal scenes within log, equal cameras within scene, then exposure."""
    scene_keys=defaultdict(set); camera_keys=defaultdict(set); totals=defaultdict(float)
    for row in rows:
        scene_keys[row['log']].add(row['scene'])
        camera_keys[(row['log'],row['scene'])].add(row['camera'])
        totals[(row['log'],row['scene'],row['camera'])]+=row['exposure_weight']
    values=np.asarray([row['exposure_weight']/totals[(row['log'],row['scene'],row['camera'])]/len(camera_keys[(row['log'],row['scene'])])/len(scene_keys[row['log']])/len(scene_keys) for row in rows],dtype=np.float64)
    assert abs(values.sum()-1)<1e-9
    return values

def load_features(path,rows):
    path=Path(path); chunks=sorted(path.glob('shard_*/chunk_*.npz'))
    if not chunks:
        raise RuntimeError(f'No feature chunks at {path}')
    shards=sorted(path.glob('shard_*'))
    receipts=[]
    for shard in shards:
        receipt=json.loads((shard/'receipt.json').read_text())
        if receipt['status']!='passed':
            raise RuntimeError(f'Incomplete shard {shard}')
        receipts.append(receipt)
    original_manifests={path:digest for receipt in receipts for path,digest in receipt['manifests'].items()}
    original_rows=[]
    for manifest,digest in original_manifests.items():
        if sha(manifest)!=digest:
            raise RuntimeError('Extraction source manifest changed')
        original_rows.extend(read_rows(manifest))
    original_lookup={row['id']:row for row in original_rows}
    for row in rows:
        prior=original_lookup[row['id']]
        if row['input']!=prior['input'] or row['files']['input']['sha256']!=prior['files']['input']['sha256']:
            raise RuntimeError('Frozen data input differs from extracted input')
    ids=[]; vectors=[]
    for file in chunks:
        with np.load(file,allow_pickle=False) as data:
            ids.extend(data['ids'].tolist()); vectors.append(data['features'].astype(np.float32,copy=False))
    if len(ids)!=len(set(ids)):
        raise RuntimeError('Duplicate feature IDs')
    lookup={identity:index for index,identity in enumerate(ids)}
    if set(lookup)!=set(row['id'] for row in rows):
        raise RuntimeError('Feature/member set differs from train+val manifests')
    vectors=np.concatenate(vectors,axis=0)
    ordered=vectors[np.asarray([lookup[row['id']] for row in rows])]
    if not np.isfinite(ordered).all():
        raise RuntimeError('Non-finite features')
    return ordered, receipts

def fit_representation(train,weights,dimensions):
    mean=np.sum(train*weights[:,None],axis=0,dtype=np.float64).astype(np.float32)
    variance=np.sum((train-mean).astype(np.float64)**2*weights[:,None],axis=0)
    scale=np.maximum(np.sqrt(variance),1e-6).astype(np.float32)
    standardized=((train-mean)/scale).astype(np.float32)
    weighted=standardized*np.sqrt(weights*len(weights)).astype(np.float32)[:,None]
    _,singular,components=randomized_svd(weighted,n_components=min(dimensions,min(weighted.shape)-1),n_iter=5,random_state=PROTOCOL['seed'])
    components=components.astype(np.float32)
    retained=float(np.square(singular).sum()/np.square(weighted.astype(np.float64)).sum())
    return mean,scale,components,retained

def weighted_nmi(labels,values,weights):
    values=np.asarray(values).astype(str)
    _,columns=np.unique(values,return_inverse=True)
    table=np.zeros((int(labels.max())+1,int(columns.max())+1),dtype=np.float64)
    np.add.at(table,(labels,columns),weights)
    table/=table.sum()
    left=table.sum(1); right=table.sum(0)
    expected=left[:,None]*right[None,:]
    active=table>0
    mi=float(np.sum(table[active]*np.log(table[active]/expected[active])))
    hl=-np.sum(left[left>0]*np.log(left[left>0])); hr=-np.sum(right[right>0]*np.log(right[right>0]))
    return float(mi/np.sqrt(hl*hr)) if hl*hr>0 else 0.0

def coverage(rows,labels,weights,k):
    logs=np.asarray([row['log'] for row in rows])
    unique=np.unique(logs)
    log_total={log:float(weights[logs==log].sum()) for log in unique}
    output=[]
    for group in range(k):
        mask=labels==group; mass=float(weights[mask].sum())
        amounts={log:float(weights[mask&(logs==log)].sum()) for log in unique}
        supported=[log for log,value in amounts.items() if value/log_total[log]>=PROTOCOL['log_group_fraction_min']]
        output.append({'group':group,'pairs':int(mask.sum()),'weight_fraction':mass,'support_logs':supported,'support_log_count':len(supported),'largest_log_fraction':max(amounts.values())/mass if mass else 1.0,'per_log_weight':amounts})
    return output

def balanced_diagnostic_indices(rows,seed=42,per_log=160):
    rng=np.random.default_rng(seed); groups=defaultdict(list)
    for index,row in enumerate(rows):groups[row['log']].append(index)
    return np.concatenate([rng.choice(indices,min(per_log,len(indices)),replace=False) for _,indices in sorted(groups.items())])

def stability(train,val,train_rows,val_rows,weights,base,centers,k):
    train_logs=np.asarray([row['log'] for row in train_rows]); logs=np.unique(train_logs)
    train_indices=balanced_diagnostic_indices(train_rows); val_indices=balanced_diagnostic_indices(val_rows)
    val_base=np.argmin(cdist(val,centers,'sqeuclidean'),axis=1)
    rng=np.random.default_rng(PROTOCOL['seed']+k)
    records=[]
    for iteration in range(PROTOCOL['log_bootstraps']):
        counts=Counter(rng.choice(logs,len(logs),replace=True).tolist())
        sample_weight=weights*np.asarray([counts[log] for log in train_logs])
        sample_weight/=sample_weight.sum()
        fitted=KMeans(n_clusters=k,n_init=10,random_state=1000+k*100+iteration).fit(train,sample_weight=sample_weight)
        a,b=linear_sum_assignment(cdist(centers,fitted.cluster_centers_))
        drift=float(np.mean(np.linalg.norm(centers[a]-fitted.cluster_centers_[b],axis=1)))
        records.append({'iteration':iteration,'sampled_log_counts':dict(counts),'train_ari':float(adjusted_rand_score(base[train_indices],fitted.predict(train[train_indices]))),'val_ari':float(adjusted_rand_score(val_base[val_indices],fitted.predict(val[val_indices]))),'matched_center_drift':drift})
    return {'median_train_ari':float(np.median([v['train_ari'] for v in records])),'median_val_ari':float(np.median([v['val_ari'] for v in records])),'records':records}

def check_candidate(backend,train,val,train_rows,val_rows,weights,val_weights,k):
    model=KMeans(n_clusters=k,n_init=PROTOCOL['kmeans_n_init'],random_state=PROTOCOL['seed']).fit(train,sample_weight=weights)
    labels=model.labels_; val_labels=model.predict(val)
    train_coverage=coverage(train_rows,labels,weights,k); val_coverage=coverage(val_rows,val_labels,val_weights,k)
    association={split:{field:weighted_nmi(assignment,[row[field] for row in rows],ws) for field in ('log','scene','camera','location','source_version','condition_label')} for split,assignment,rows,ws in [('train',labels,train_rows,weights),('val',val_labels,val_rows,val_weights)]}
    stable=stability(train,val,train_rows,val_rows,weights,labels,model.cluster_centers_,k)
    issues=[]
    if min(stable['median_train_ari'],stable['median_val_ari'])<PROTOCOL['median_ari_min']:issues.append('log_bootstrap_unstable')
    for split,groups in [('train',train_coverage),('val',val_coverage)]:
        for group in groups:
            if group['weight_fraction']<PROTOCOL[f'{split}_group_weight_min']:issues.append(f'{split}_group_{group["group"]}_small')
            if group['support_log_count']<PROTOCOL[f'{split}_log_support_min']:issues.append(f'{split}_group_{group["group"]}_log_support')
            if group['largest_log_fraction']>PROTOCOL['largest_log_fraction_max']:issues.append(f'{split}_group_{group["group"]}_log_dominated')
        for field in ('camera','location'):
            if association[split][field]>=PROTOCOL['camera_or_location_weighted_nmi_max']:issues.append(f'{split}_{field}_confounded')
    indices=balanced_diagnostic_indices(train_rows,per_log=100)
    silhouette=float(silhouette_score(train[indices],labels[indices])) if len(np.unique(labels[indices]))>1 else None
    result={'backend':backend,'k':k,'passed':not issues,'reasons':issues,'train_coverage':train_coverage,'val_coverage':val_coverage,'weighted_nmi':association,'stability':stable,'diagnostic_train_silhouette':silhouette}
    return result,model.cluster_centers_.astype(np.float32),labels,val_labels

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',default=str(ROOT/'data/train.jsonl'))
    parser.add_argument('--val',default=str(ROOT/'data/val.jsonl'))
    parser.add_argument('--features',nargs='+',required=True,help='backend=/absolute/features/path')
    parser.add_argument('--out',default=str(ROOT/'features/selection'))
    parser.add_argument('--register-only',action='store_true')
    parser.add_argument('--reuse-failed-decision',help='Reuse unchanged failed candidates with identical train/val/protocol identities')
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    registered=ROOT/'configs/features_protocol.json'
    if registered.exists() and json.loads(registered.read_text())!=PROTOCOL:
        raise RuntimeError('Registered feature protocol changed')
    save_json(registered,PROTOCOL)
    if args.register_only:
        print(json.dumps({'status':'registered','path':str(registered)}));return
    if any('test' in Path(p).stem for p in (args.train,args.val)):
        raise ValueError('No test manifest is accepted during model selection')
    train_rows=read_rows(args.train);val_rows=read_rows(args.val)
    if set(r['log'] for r in train_rows)&set(r['log'] for r in val_rows):
        raise ValueError('Training/development log overlap')
    weights=balanced_weights(train_rows);val_weights=balanced_weights(val_rows)
    candidates=[];parameter_sets={};assignments={};source_receipts={}
    reused=None
    if args.reuse_failed_decision:
        previous=json.loads(Path(args.reuse_failed_decision).read_text())
        if previous['train_sha256']!=sha(args.train) or previous['val_sha256']!=sha(args.val) or previous['protocol_sha256']!=sha(registered):
            raise RuntimeError('Reused candidate data/protocol identity changed')
        current_backends={descriptor.split('=',1)[0] for descriptor in args.features}
        unchanged=[item for item in previous['candidates'] if item['backend'] not in current_backends]
        if not unchanged or any(item['passed'] for item in unchanged):
            raise RuntimeError('Only unchanged failed candidates can be reused without their fitted router arrays')
        candidates.extend(unchanged)
        for item in unchanged:save_json(out/f'{item["backend"]}_k{item["k"]}.json',item)
        reused={'path':str(Path(args.reuse_failed_decision).resolve()),'sha256':sha(args.reuse_failed_decision),'candidates':[(item['backend'],item['k']) for item in unchanged]}
    for descriptor in args.features:
        backend,path=descriptor.split('=',1)
        vectors,receipts=load_features(path,train_rows+val_rows)
        source_receipts[backend]=receipts
        train=vectors[:len(train_rows)];val=vectors[len(train_rows):]
        mean,scale,components,retained=fit_representation(train,weights,PROTOCOL['pca_dimensions'])
        train=((train-mean)/scale)@components.T; val=((val-mean)/scale)@components.T
        for k in PROTOCOL['candidate_k']:
            result,centers,labels,val_labels=check_candidate(backend,train,val,train_rows,val_rows,weights,val_weights,k)
            result['weighted_pca_variance_retained']=retained
            candidates.append(result)
            parameter_sets[(backend,k)]={'mean':mean,'scale':scale,'components':components,'centers':centers}
            assignments[(backend,k)]=(labels,val_labels)
            save_json(out/f'{backend}_k{k}.json',result)
            print(json.dumps({'backend':backend,'k':k,'passed':result['passed'],'reasons':result['reasons'],'train_ari':result['stability']['median_train_ari'],'val_ari':result['stability']['median_val_ari']}),flush=True)
    eligible=[item for item in candidates if item['passed']]
    identity={'train_sha256':sha(args.train),'val_sha256':sha(args.val),'protocol_sha256':sha(registered),'code_sha256':sha(__file__),'test_used':False,'reused_failed_candidates':reused}
    if not eligible:
        save_json(out/'decision.json',dict(identity,status='no_supported_partition',candidates=candidates))
        print(json.dumps({'status':'no_supported_partition'}),flush=True);return
    def order(item):
        score=min(item['stability']['median_train_ari'],item['stability']['median_val_ari'])
        confound=max(item['weighted_nmi'][split][field] for split in ('train','val') for field in ('camera','location'))
        return item['k'],-score,confound,item['backend']
    selected=min(eligible,key=order);key=selected['backend'],selected['k']
    np.savez(out/'router.npz',**parameter_sets[key])
    combined=[]
    for split,rows,labels in [('train',train_rows,assignments[key][0]),('val',val_rows,assignments[key][1])]:
        output=[{'id':row['id'],'pair_id':row['id'],'split':split,'group':int(group),'scene':row['scene'],'log':row['log'],'camera':row['camera']} for row,group in zip(rows,labels)]
        (out/f'{split}_assignments.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in output))
        combined.extend(output)
    (out/'assignments.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in combined))
    selected_source=dict(descriptor.split('=',1) for descriptor in args.features)[key[0]]
    metadata=dict(identity,backend=key[0],k=key[1],representation_dimensions=int(parameter_sets[key]['mean'].size),projection_dimensions=int(parameter_sets[key]['components'].shape[0]),distance='squared_euclidean',transform='((features-mean)/scale) @ components.T',router_sha256=sha(out/'router.npz'),source_feature_directory=selected_source,image_batch=source_receipts[key[0]][0].get('image_batch'),source_receipts=source_receipts[key[0]],precision='float32')
    save_json(out/'router.json',metadata)
    save_json(out/'decision.json',dict(identity,status='selected_pending_visual_confound_review',selected=selected,candidates=candidates,router_sha256=sha(out/'router.npz')))
    print(json.dumps({'status':'selected_pending_visual_confound_review','backend':key[0],'k':key[1]}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
