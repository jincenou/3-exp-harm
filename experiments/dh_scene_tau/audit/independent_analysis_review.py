"""Independent hand-calculated synthetic checks. Never reads/writes formal metrics."""
from pathlib import Path
import importlib.util,json,tempfile,math,hashlib
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
spec=importlib.util.spec_from_file_location('subject_analysis',ROOT/'code/analyze.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
GRID=[100,175,250,350,400]

def main():
    checks=[];findings=[]
    with tempfile.TemporaryDirectory(prefix='independent_scene_tau_audit_') as tmp:
        tmp=Path(tmp)
        meta=[];rows=[]
        def scene(name,log,description):
            meta.append(dict(name=name,log_token=log,description=description))
        def add(exp,name,log,exposure,key,values,version='production',edited=True,**extra):
            for tau,loss in zip(GRID,values):
                rows.append(dict(experiment=exp,scene=name,log_token=log,split='synthetic_only',
                                 exposure_token=exposure,key=key,version=version,tau=tau,
                                 lpips=loss,psnr=21.,ssim=.8,edited=edited,**extra))
        scene('s1','L1','Night, rain')
        # Three variants at one exposure, one at the other: a frame mean is wrong.
        add('next50','s1','L1','e1','v11',[0,.8,.6,.5,.9])
        add('next50','s1','L1','e1','v12',[.9,.1,.6,.5,.9])
        add('next50','s1','L1','e1','v13',[.9,.1,.6,.5,.9])
        add('next50','s1','L1','e2','v2',[.8,.7,.2,.8,.9],edited=False)
        scene('s2','L1','Rain')
        # Same log has a very strong opposing preference: must also be held out.
        add('next50','s2','L1','e3','v3',[0,10,10,10,10])
        scene('s3','L2','Rain, intersection');add('next50','s3','L2','e4','v4',[1,1,.8,.1,.8])
        scene('s4','L3','Rain');add('next50','s4','L3','e5','v5',[1,1,.9,.2,.9])
        for i in range(7):
            name=f'splain{i}';scene(name,'L4','Ordinary road')
            add('next50',name,'L4',f'p{i}',f'vp{i}',[1,1,.9,.9,0],edited=False)
        # Extreme related-view scores in A/B and the other version must not enter Next50 CV.
        for exp in ['A','B']:
            for version in ['production','5k']:
                add(exp,'s3','L2','e4',exp+'_related',[0,9,9,9,9],version,
                    edited=(exp=='B'),b_visible_exposure=True,visibility_class='both_visible')
        def run(data):
            (tmp/'scene.json').write_text(json.dumps(meta))
            (tmp/'synthetic.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in data))
            return M.load_table(tmp/'synthetic.jsonl',tmp/'scene.json')
        units,counts,pools=run(rows)
        u=next(x for x in units if x['experiment']=='next50' and x['scene']=='s1')
        # E1 mean tau100=.6, E2=.8 -> .7; tau175=(1/3+.7)/2=31/60.
        assert math.isclose(u['curves'][100]['lpips'],.7)
        assert math.isclose(u['curves'][175]['lpips'],31/60)
        assert math.isclose(u['curves'][250]['lpips'],.4)
        assert math.isclose(u['per_exposure_oracle_lpips'],4/15)
        assert u['n_exposures']==2 and u['n_variants']==4
        checks.append('Unequal variants: exposure-balanced curve and oracle-after-variant-mean match hand calculations.')
        built=M.build_results(units)
        rain=next(x for x in built['summaries'] if x['experiment']=='next50' and x['category']=='rain')
        # Four rain scenes, not weighted by exposures or log: tau100=(.7+0+1+1)/4.
        assert math.isclose(rain['curves'][100]['lpips'],.675)
        cv=rain['cross_validation'];fold=next(x for x in cv['folds'] if x['heldout_log']=='L1')
        assert fold['n_train_scenes']==9 and fold['n_tag_train_logs']==2
        assert fold['global_selected_tau']==400 and fold['tag_selected_tau']==350
        assert fold['n_test_scenes']==2
        # Heldout L1 scenes both scored; global (.9+10)/2=5.45, tag (.65+10)/2=5.325.
        assert math.isclose(fold['heldout_metrics']['metrics']['global_selected']['lpips'],5.45)
        assert math.isclose(fold['heldout_metrics']['tag_gain_vs_global']['absolute'],.125)
        checks.append('Whole log excluded; independent global/type donors; heldout loss and scene-equal weighting verified.')
        no_related,_,_=run([r for r in rows if r['experiment']=='next50'])
        clean=M.build_results(no_related)
        cleanrain=next(x for x in clean['summaries'] if x['category']=='rain')
        assert cleanrain['cross_validation']==cv
        checks.append('Adding extreme A/B and 5k related-view metrics does not change Next50 selected tau or scores.')
        night=next(x for x in built['summaries'] if x['experiment']=='next50' and x['category']=='night')
        assert night['cross_validation']['n_tag_eligible_scenes']==0
        assert night['cross_validation']['n_fallback_scenes']==1
        assert night['cross_validation']['eligible_tag_scenes_only'] is None
        assert 's1' in rain['scenes'] and night['scenes']==['s1']
        intersection=next(x for x in built['summaries'] if x['experiment']=='next50' and x['category']=='intersection')
        assert intersection['cross_validation']['n_tag_eligible_scenes']==0
        checks.append('Overlapping labels remain separate; one-log tags use explicitly unsupported global fallback.')
        reduced=[r for r in rows if r['scene']!='s4']
        small,_,_=run(reduced)
        smallrain=next(x for x in M.build_results(small)['summaries'] if x['experiment']=='next50' and x['category']=='rain')
        assert smallrain['cross_validation']['n_tag_eligible_scenes']==0
        checks.append('Only one other same-tag log is insufficient, even when it has multiple scenes.')
        assert pools['A_on_B_visible'][0]['n_exposures']==1
        t=next(x for x in pools['next50_edited_true'] if x['scene']=='s1')
        f=next(x for x in pools['next50_edited_false'] if x['scene']=='s1')
        assert t['n_exposures']==1 and t['n_variants']==3 and math.isclose(t['curves'][100]['lpips'],.6)
        assert f['n_exposures']==1 and f['n_variants']==1 and math.isclose(f['curves'][100]['lpips'],.8)
        checks.append('A-on-B and Next50 edited stratification operate before exposure aggregation; main pool remains intact.')
        # A separate boundary fixture exercises <=.001 and nonzero D_s.
        scene('near','LN','Construction')
        near=[]
        for tau,value in zip(GRID,[.2,.201,.205,.2,.2009]):
            near.append(dict(experiment='next50',scene='near',log_token='LN',split='synthetic_only',
                             exposure_token='ne',key='nv',version='production',tau=tau,lpips=value,psnr=20.,ssim=.7))
        nearunits,_,_=run(near);n=nearunits[0]
        assert n['best_tau']==350 and n['near_optimal_tau']==[100,175,350,400]
        assert math.isclose(n['oracle_gap_D_s'],.005)
        checks.append('Near-optimal includes exact .001 boundary, uses deterministic nearest-250 tie, and D_s=.005.')
        for bad,label in [([r for r in near if r['tau']!=400],'missing400'),(near+[near[0]],'duplicate')]:
            try:run(bad)
            except ValueError:pass
            else:raise AssertionError('Accepted '+label)
        checks.append('Missing400 and duplicate rows rejected; no fabricated formal candidates are needed to test code.')
        regional=[dict(r,asset_lpips=.3,asset_psnr=20.,asset_ssim=.7) for r in near]
        regional[3]['asset_lpips']=None;regional[3]['asset_psnr']=None;regional[3]['asset_ssim']=None
        try:run(regional)
        except ValueError:checks.append('Regional availability changing across tau rejected.')
        else:findings.append({'severity':'guardrail','finding':'Regional support may change across tau without rejection; optional_mean silently averages different supports. Current principal full-image LPIPS unaffected; require constant per-job ROI availability or explicit common-support counts before interpreting regional curves.'})
        independent=[dict(r,log_independent_of_main34=(r['log_token']!='L2')) for r in rows]
        _,_,indp=run(independent)
        independent_names=[name for name in indp if 'independent' in name]
        if not independent_names:findings.append({'severity':'required','finding':'Protocol-locked Next50 main-log-independent sensitivity pool missing.'})
        else:
            assert sum(s['n_exposures'] for name in independent_names for s in indp[name])==11
            checks.append('Main-log-independent sensitivity follows metadata support and excludes shared L2.')
            wrong=[dict(r,log_independent_of_main34=True) if r['experiment']=='next50' and r['log_token']=='L2' else r for r in independent]
            try:run(wrong)
            except ValueError:checks.append('Incorrect declared log independence rejected against A/B log support.')
            else:findings.append({'severity':'required','finding':'Incorrect declared log independence accepted.'})
    report=dict(status='changes_requested' if any(x['severity']=='required' for x in findings) else ('passed_with_guardrails' if findings else 'passed'),
                role='Independent synthetic fixtures only. No formal400 scores were created or formal analysis executed.',
                subject=str(ROOT/'code/analyze.py'),subject_sha256=hashlib.sha256((ROOT/'code/analyze.py').read_bytes()).hexdigest(),
                checks=checks,findings=findings)
    (ROOT/'audit/analysis_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
