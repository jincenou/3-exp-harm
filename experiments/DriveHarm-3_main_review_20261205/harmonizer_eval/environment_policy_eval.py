"""Validation-locked three-class environment policies on existing exact six-timestep features."""
import argparse
from datetime import datetime, timezone
import time
import numpy as np
import torch
from .common import ROOT, RUN, GRID, lines, read_json, save_json, sha, digest
from .analyze import load_arrays
from .statistics import fid, select, SceneMoments, reference_sqrt, from_moments, scene_weights, interval

VERSION = ROOT / 'runs/scene_type_512x288_20261205/versions/environment_conditions_v1'
CLASSES = ('day_ordinary', 'day_rain_wet', 'night')
OUT = VERSION / 'analysis'
POLICIES = ('global', 'quality', 'class', 'quality_class')
JOBS = ('A_test', 'B_test', 'A_on_B_test', 'next50_test')


def contract():
    protocol = read_json(VERSION / 'protocol.json')
    for p, expected in protocol['source_sha256'].items(): assert sha(p) == expected, p
    for p, expected in protocol['code_sha256'].items(): assert sha(ROOT / p) == expected, p
    for p, expected in protocol['artifact_sha256'].items(): assert sha(VERSION / p) == expected, p
    audit = read_json(VERSION / 'integrity.json')
    assert audit['status'] == 'passed' and audit['protocol_sha256'] == sha(VERSION / 'protocol.json')
    OUT.mkdir(parents=True, exist_ok=True)
    identity = {'protocol_sha256': sha(VERSION / 'protocol.json'),
                'code_sha256': {n: sha(ROOT / 'harmonizer_eval' / n) for n in ['environment_policy_eval.py','statistics.py','analyze.py']}}
    p = OUT / 'analysis_contract.json'
    if p.exists(): assert read_json(p)['identity'] == identity
    else: save_json(p, {'identity': identity, 'created_utc': datetime.now(timezone.utc).isoformat(),
                        'policies': list(POLICIES), 'jobs': list(JOBS), 'bootstrap_seed_group_rule': '5000 + 2*job_index + (unit==log)',
                        'reference': 'production GT features used for both paired qualities; GT RGB hashes must match and feature difference <=2e-5',
                        'scope': 'exploratory follow-up; main per-scene results previously inspected; no new neural inference/training'})
    return digest(identity)


def data():
    original, values = load_arrays()
    assert len(original) == len(values) == 48700
    rows = lines(VERSION / 'main_feature_bindings.jsonl')
    for r in rows:
        assert original[r['main_index']]['id'] == r['id']
        r['index'] = r['main_index']
    return rows, values


def curves(rows, values, device):
    a = np.stack([values[r['index']]['features'] for r in rows])
    result = {'n': len(rows), 'scenes': len({r['scene'] for r in rows}), 'logs': len({r['log_token'] for r in rows}),
              'order': ['input', *GRID], 'fid': fid(a[:,0], a[:,1:].transpose(1,0,2), device=device).tolist()}
    result['minimum_timestep_descriptive'] = select(result['fid'][1:])
    for field in ('dino', 'dino_common'):
        ds = np.stack([values[r['index']][field] for r in rows])
        valid = np.isfinite(ds).all(axis=(1,2))
        result[field] = {'valid_n': int(valid.sum()), 'distances': ds[valid].mean(0).tolist() if valid.any() else None}
    return result


def select_validation(device):
    identity = contract(); path = OUT / 'selection_lock.json'
    if path.exists():
        assert read_json(path)['analysis_identity'] == identity
        print('SCENE_SELECTION_EXISTING_LOCK_PRESERVED', sha(path), flush=True); return
    rows, values = data(); support = read_json(VERSION / 'coverage.json')['class_selection_eligible']
    result = {'analysis_identity': identity, 'source_split': 'val', 'test_reselection': False,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'experiments': {}}
    for ex in ('A', 'B'):
        rs = [r for r in rows if r['experiment'] == ex and r['split'] == 'val']
        tables = {}
        for cls in ('all', *CLASSES):
            tables[cls] = {}
            for q in ('production', '5k'):
                subset = [r for r in rs if r['quality'] == q and (cls == 'all' or r['class_id'] == cls)]
                tables[cls][q] = curves(subset, values, device) if subset else None
        a = {q: np.array(tables['all'][q]['fid'][1:]) for q in ('production', '5k')}
        choice = {'global': select((a['production']+a['5k'])/2),
                  'quality': {q: select(a[q]) for q in a}, 'class': {}, 'quality_class': {q: {} for q in a}}
        for cls in CLASSES:
            if support[ex][cls]:
                v = {q: np.array(tables[cls][q]['fid'][1:]) for q in a}
                choice['class'][cls] = select((v['production']+v['5k'])/2)
                for q in a: choice['quality_class'][q][cls] = select(v[q])
            else:
                choice['class'][cls] = choice['global']
                for q in a: choice['quality_class'][q][cls] = choice['global']
        result['experiments'][ex] = {'choices': choice, 'validation_curves': tables,
            'member_ids_sha256': digest(sorted(r['id'] for r in rs)), 'class_eligible': support[ex]}
        print('SCENE_VALIDATION_SELECTION', ex, choice, flush=True)
    save_json(path, result)
    print('SCENE_SELECTION_LOCKED', sha(path), flush=True)


def timestep(choice, policy, quality, cls):
    if policy == 'global': return choice['global']
    if policy == 'quality': return choice['quality'][quality]
    if cls not in CLASSES: return choice['global']
    if policy == 'class': return choice['class'][cls]
    return choice['quality_class'][quality][cls]


def prepare_job(job, rows, values, lock, location=None):
    ex = 'B' if job == 'A_on_B_test' else job.removesuffix('_test')
    select_ex = 'A' if job in ('A_on_B_test', 'next50_test') else ex
    choice = lock['experiments'][select_ex]['choices']
    rs = [r for r in rows if r['experiment'] == ex and r['split'] == 'test' and (location is None or r['location']==location)]
    qualities = [q for q in ('production', '5k') if any(r['quality'] == q for r in rs)]
    members = {q: sorted([r for r in rs if r['quality'] == q], key=lambda r: r['key']) for q in qualities}
    base = members[qualities[0]]; gt = np.stack([values[r['index']]['features'][0] for r in base])
    candidates, dino, common, indices = {}, {}, {}, {}
    for q, qs in members.items():
        assert [r['key'] for r in qs] == [r['key'] for r in base]
        assert np.max(np.abs(np.stack([values[r['index']]['features'][0] for r in qs])-gt)) <= 2e-5
        assert [values[r['index']]['rgb_sha256'][0] for r in qs] == [values[r['index']]['rgb_sha256'][0] for r in base]
        picks = np.array([[1+list(GRID).index(timestep(choice, p, q, r['class_id'])) for r in qs] for p in POLICIES])
        indices[q] = picks
        # dino col0=input; feature col0=GT and col1=input.
        candidates[q] = np.stack([[values[r['index']]['features'][k+1] for r,k in zip(qs, pick)] for pick in picks])
        dino[q] = np.stack([[values[r['index']]['dino'][k] for r,k in zip(qs, pick)] for pick in picks])
        common[q] = np.stack([[values[r['index']]['dino_common'][k] for r,k in zip(qs, pick)] for pick in picks])
    return base, members, gt, candidates, dino, common, indices


def lock_read(identity):
    lock = read_json(OUT / 'selection_lock.json')
    assert lock['analysis_identity'] == identity
    return lock


def points(device):
    identity = contract(); lock = lock_read(identity)
    completion = OUT / 'points_complete.json'
    if completion.exists():
        note = read_json(completion)
        assert note['analysis_identity'] == identity and note['selection_sha256'] == sha(OUT / 'selection_lock.json')
        for name, expected in note['artifacts'].items(): assert sha(OUT / name) == expected
        print('SCENE_POLICY_POINTS_EXISTING_PRESERVED', flush=True); return
    rows, values = data()
    results = {'analysis_identity': identity, 'selection_sha256': sha(OUT / 'selection_lock.json'), 'jobs': {}}
    for job in JOBS:
        results['jobs'][job] = {}
        for subset_label,location in (('primary',None),('boston_fixed_policy_sensitivity','boston-seaport')):
            if not any(r['experiment']==('B' if job=='A_on_B_test' else job.removesuffix('_test')) and r['split']=='test' and (location is None or r['location']==location) for r in rows):continue
            base, members, gt, candidates, dino, common, picks = prepare_job(job, rows, values, lock, location)
            entry = {'n_per_quality': len(base), 'scenes': len({r['scene'] for r in base}), 'logs': len({r['log_token'] for r in base}), 'qualities': {}}
            for q in members:
                f = fid(gt, candidates[q], device=device)
                valid = np.isfinite(dino[q]).all(axis=(0,2))
                entry['qualities'][q] = {'policies': list(POLICIES), 'fid': f.tolist(), 'gain_vs_global': (f[0]-f).tolist(),
                    'dino_valid_n': int(valid.sum()), 'dino': dino[q][:,valid].mean(1).tolist() if valid.any() else None,
                    'dino_common': common[q][:,valid].mean(1).tolist() if valid.any() else None,
                    'selected_timestep_counts': {p: {str(t): int((picks[q][i] == 1+list(GRID).index(t)).sum()) for t in GRID} for i,p in enumerate(POLICIES)}}
            gains = np.array([v['gain_vs_global'] for v in entry['qualities'].values()])
            entry['equal_quality_mean_gain'] = gains.mean(0).tolist()
            results['jobs'][job][subset_label] = entry
            save_json(OUT / 'test_policies.json', results)
            print('ENVIRONMENT_POLICY_POINTS', job, subset_label, entry['equal_quality_mean_gain'], flush=True)
    tables = {}
    for ex in ('A', 'B', 'next50'):
        tables[ex] = {}
        for cls in ('all', *CLASSES):
            tables[ex][cls] = {}
            for q in ('production', '5k'):
                rs = [r for r in rows if r['experiment'] == ex and r['split'] == 'test' and r['quality'] == q and (cls == 'all' or r['class_id'] == cls)]
                if rs: tables[ex][cls][q] = curves(rs, values, device)
        save_json(OUT / 'test_curves_descriptive.json', {'analysis_identity': identity, 'selection_sha256': results['selection_sha256'], 'groups': tables})
    night={}
    for ex in ('A','B'):
        night[ex]={}
        for q in ('production','5k'):
            rs=[r for r in rows if r['experiment']==ex and r['quality']==q and r['split']=='descriptive' and r['class_id']=='night']
            if rs:night[ex][q]=curves(rs,values,device)
    save_json(OUT/'night_descriptive_curves.json',{'analysis_identity':identity,'selection_sha256':results['selection_sha256'],
        'scope':'Single night/rain Holland Village log. Curves and minima descriptive only; no independent night validation/test or learned night-category policy.',
        'groups':night,'daytime_locked_choices':{ex:lock['experiments'][ex]['choices'] for ex in ('A','B')}})
    save_json(completion, {'analysis_identity': identity, 'selection_sha256': sha(OUT / 'selection_lock.json'),
        'artifacts': {n: sha(OUT / n) for n in ['test_policies.json','test_curves_descriptive.json','night_descriptive_curves.json']}})
    print('SCENE_POLICY_POINTS_COMPLETE', flush=True)


def bootstrap(job, unit, device):
    identity = contract(); lock = lock_read(identity)
    import fcntl
    out = OUT / 'bootstrap'; out.mkdir(exist_ok=True)
    name = f'{job}_{unit}'; path = out / f'{name}.npz'; receipt = path.with_suffix('.json')
    stream = (out / f'{name}.lock').open('w'); fcntl.flock(stream, fcntl.LOCK_EX)
    if receipt.exists():
        note = read_json(receipt); assert note['analysis_identity'] == identity and note['sha256'] == sha(path)
        print('SCENE_POLICY_BOOTSTRAP_EXISTING', name, flush=True); return
    rows, values = data()
    base, members, gt, candidates, ds, cs, picks = prepare_job(job, rows, values, lock)
    qualities = list(members); field = 'scene' if unit == 'scene' else 'log_token'
    units = sorted({r[field] for r in base}); codes = np.array([units.index(r[field]) for r in base])
    draws = scene_weights(len(units), 5000+2*JOBS.index(job)+(unit=='log'))
    unique, inverse = np.unique(draws, axis=0, return_inverse=True)
    x = SceneMoments(gt, codes, device=device); moments, equivalent = {}, {}
    hashes = [{values[r['index']]['rgb_sha256'][0] for r in base if r[field] == u} for u in units]
    for q in qualities:
        signatures = [tuple(a.tolist()) for a in picks[q]]
        keys = list(dict.fromkeys(signatures)); equivalent[q] = [keys.index(k) for k in signatures]
        moments[q] = [SceneMoments(candidates[q][signatures.index(k)], codes, device=device) for k in keys]
    del values, candidates, gt
    fids = np.full((len(unique),len(qualities),len(POLICIES)),np.nan)
    dino = np.full((*fids.shape,2),np.nan); common = np.full_like(dino,np.nan)
    checkpoint = out / f'{name}.progress.npz'; completed = 0
    checkpoint_id = digest({'analysis':identity,'selection':sha(OUT/'selection_lock.json'),'name':name})
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as s:
            assert str(s['identity']) == checkpoint_id and np.array_equal(s['unique'],unique)
            completed=int(s['completed']);fids[:completed]=s['fids'][:completed];dino[:completed]=s['dino'][:completed];common[:completed]=s['common'][:completed]
    started=time.monotonic()
    print('SCENE_POLICY_BOOTSTRAP_READY',name,len(units),len(unique),{q:len(v) for q,v in moments.items()},flush=True)
    for j,w in enumerate(unique):
        if j<completed:continue
        xm,xc=x.moments(w);distinct=set().union(*(hashes[i] for i,c in enumerate(w) if c))
        root=reference_sqrt(xc,min(2048,len(distinct)-1));record_weights=w[codes]
        for k,q in enumerate(qualities):
            scores=[from_moments(xm,xc,root,*m.moments(w)) for m in moments[q]]
            fids[j,k]=[scores[i] for i in equivalent[q]]
            valid=np.isfinite(ds[q]).all(axis=(0,2));weights=record_weights[valid]
            if weights.sum():
                dino[j,k]=(ds[q][:,valid]*weights[None,:,None]).sum(1)/weights.sum()
                common[j,k]=(cs[q][:,valid]*weights[None,:,None]).sum(1)/weights.sum()
        if (j+1)%10==0 or j==len(unique)-1:print('SCENE_POLICY_BOOTSTRAP_PROGRESS',name,j+1,len(unique),time.monotonic()-started,flush=True)
        if (j+1)%25==0 or j==len(unique)-1:
            temp=checkpoint.with_suffix('.part')
            with temp.open('wb') as f:np.savez_compressed(f,identity=np.asarray(checkpoint_id),unique=unique,completed=np.asarray(j+1),fids=fids,dino=dino,common=common)
            temp.replace(checkpoint)
    fids=fids[inverse];dino=dino[inverse];common=common[inverse]
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,draws=draws,units=np.asarray(units),qualities=np.asarray(qualities),policies=np.asarray(POLICIES),fids=fids,dino=dino,dino_common=common)
    temp.replace(path);gains=fids[:,:,:1]-fids
    def finite_json(v):
        if isinstance(v, list): return [finite_json(x) for x in v]
        return v if np.isfinite(v) else None
    result={'analysis_identity':identity,'selection_sha256':sha(OUT/'selection_lock.json'),'sha256':sha(path),
        'job':job,'unit':unit,'unit_count':len(units),'n_per_quality':len(base),'repeats':1000,'unique_draws':len(unique),
        'policies':list(POLICIES),'qualities':qualities,'fid_ci':interval(fids),'gain_vs_global_ci':interval(gains),
        'equal_quality_mean_gain_ci':interval(gains.mean(1)),
        'dino_ci':finite_json(np.nanpercentile(dino,[2.5,97.5],axis=0).tolist()),
        'dino_common_ci':finite_json(np.nanpercentile(common,[2.5,97.5],axis=0).tolist()),
        'dino_valid_repeats':np.isfinite(dino[:,:,:,0]).sum(0).tolist(),
        'interpretation':'Fixed validation policies; exploratory paired intervals, not adjusted for multiple comparisons. Input-reference DINO measures change, not restoration quality.'}
    save_json(receipt,result);print('SCENE_POLICY_BOOTSTRAP_COMPLETE',name,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['select','points','bootstrap']);p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--job',choices=JOBS);p.add_argument('--unit',choices=['scene','log']);a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.mode=='select':select_validation(a.device)
    elif a.mode=='points':points(a.device)
    else:
        assert a.job and a.unit
        bootstrap(a.job,a.unit,a.device)


if __name__=='__main__':main()
