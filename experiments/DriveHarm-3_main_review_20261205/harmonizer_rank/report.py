"""Full precision, paired summaries; native and shared definitions stay separate."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .freeze import BASE,RUN,read,sha

METHODS=('U','static','strength','rank')
PAIRS=(('static','U'),('strength','static'),('rank','strength'),('rank','static'))
OUT=RUN/'reports'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def load_records(directory,split):
    members=list(map(json.loads,(RUN/f'data/{split}.jsonl').read_text().splitlines()))
    result=[read(directory/'records'/f"{r['pair_id']}.json") for r in members]
    for source,row in zip(members,result):
        for key in ('pair_id','scene','log_token','exposure_key'):assert source[key]==row[key]
        assert np.isfinite(row['lpips'])
    return result


def aggregate(rows,metric):
    exposures=defaultdict(list);scene_logs={};counts=defaultdict(int)
    for row in rows:
        scene_logs[row['scene']]=row['log_token']
        if row[metric] is not None:
            exposures[(row['scene'],row['exposure_key'])].append(float(row[metric]));counts[row['scene']]+=1
    scenes=defaultdict(list)
    for (scene,_),values in exposures.items():scenes[scene].append(float(np.mean(values)))
    scene_means={s:float(np.mean(v)) for s,v in sorted(scenes.items())}
    log_means=defaultdict(list)
    for scene,value in scene_means.items():log_means[scene_logs[scene]].append(value)
    logs=sorted(log_means);codes=np.array([logs.index(scene_logs[s]) for s in scene_means])
    draws=np.random.default_rng(0).multinomial(len(logs),np.ones(len(logs))/len(logs),size=1000)
    weights=draws[:,codes];values=np.array(list(scene_means.values()))
    boot=(weights*values).sum(1)/weights.sum(1)
    return {'mean':float(values.mean()),'per_scene':scene_means,'per_log':{k:float(np.mean(v)) for k,v in log_means.items()},
        'records':sum(counts.values()),'exposures':len(exposures),'logs':logs,'ci95':np.percentile(boot,[2.5,97.5]).tolist()},boot


def contrast(a,b,ba,bb,candidate,reference,metric):
    assert a['logs']==b['logs'] and set(a['per_scene'])==set(b['per_scene'])
    delta=a['mean']-b['mean'];ci=np.percentile(ba-bb,[2.5,97.5]).tolist()
    return {'candidate':candidate,'reference':reference,'metric':metric,'difference':delta,
        'relative_percent':100*delta/b['mean'] if b['mean']!=0 else None,'ci95':ci,
        'per_scene_difference':{s:a['per_scene'][s]-b['per_scene'][s] for s in a['per_scene']},
        'per_log_difference':{s:a['per_log'][s]-b['per_log'][s] for s in a['per_log']},
        'improved_logs':sum(a['per_log'][s]<b['per_log'][s] for s in a['per_log']),
        'sign':'negative improves LPIPS','interval_unit':'1000 paired acquisition-log resamples retaining scene weights'}


def native():
    summaries={};differences={}
    for split in ('val','test'):
        stats={};boot={};methods=METHODS if split=='val' else ('A0',*METHODS)
        for method in methods:
            rows=load_records(RUN/f'native_1024/{split}/{method}',split);stats[method]={};boot[method]={}
            for metric in ('lpips','asset_lpips'):
                stats[method][metric],boot[method][metric]=aggregate(rows,metric)
            # Preserve full-precision per-pair data in a single portable table.
            OUT.mkdir(exist_ok=True)
            with (OUT/f'native_{split}_{method}.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=['pair_id','scene','log_token','exposure_key','lpips','asset_lpips'])
                writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
        comparisons=[]
        for candidate,reference in PAIRS:
            for metric in ('lpips','asset_lpips'):
                comparisons.append(contrast(stats[candidate][metric],stats[reference][metric],boot[candidate][metric],boot[reference][metric],candidate,reference,metric))
        summaries[split]=stats;differences[split]=comparisons
    result={'status':'complete','size_wh':[1024,576],'methods':summaries,'contrasts':differences,
        'aggregation':'variant mean within exposure; exposure mean within scene; equal scene mean',
        'metric':'native floating-output LPIPS-VGG v0.1, unclamped metric; not shared PNG LPIPS',
        'training_seeds':1,'test_scenes':6,'test_logs':4,'historical_test_viewing_retained':True}
    save(OUT/'native.json',result)
    return result


def shared():
    methods=('official_A0','U','static','strength','rank');summaries={};boots={};rgb_reference=None
    for method in methods:
        dest=BASE/'runs/shared_long_512x288_20261205/methods/official_A0' if method=='official_A0' else RUN/'shared_512'/method
        ext=BASE/'runs/shared_extensions_512x288_20261205/methods/official_A0' if method=='official_A0' else dest/'extensions'
        core=read(dest/'scores/summary.json');extension=read(ext/'summary.json')
        assert core['status']==extension['status']=='complete'
        with np.load(dest/'scores/features.npz',allow_pickle=False) as f:
            rgb=f['rgb_sha256'][:,:2].copy()
            if rgb_reference is None:rgb_reference=rgb
            else:np.testing.assert_array_equal(rgb_reference,rgb)
        summaries[method]={};boots[method]={}
        for group,g in core['groups'].items():
            e=extension['groups'][group]
            assert g['n']==683 and e['fvd']['clips']==36 and e['fvd']['frames']==16
            values={'fid':g['fid'][1],'fvd':e['fvd']['values'][1],'lpips':e['lpips']['scene_equal_mean'][1],
                    'dino_gt':g['dino'][1][0] if g['dino'] else None,
                    'dino_input':g['dino'][1][1] if g['dino'] else None,
                    'dino_common_gt':g['dino_common'][1][0] if g['dino_common'] else None}
            summaries[method][group]={'metrics':values,'records':683,'asset_records':g['asset_n'],
                'lpips_record_mean':e['lpips']['record_mean'][1],'per_scene_lpips':{s:v[1] for s,v in e['lpips']['per_scene'].items()}}
            with np.load(dest/'scores'/g['bootstrap']['file'],allow_pickle=False) as b,np.load(ext/e['bootstrap_file'],allow_pickle=False) as eb:
                np.testing.assert_array_equal(b['scene_draw_counts'],eb['scene_draw_counts']);np.testing.assert_array_equal(b['scenes'],eb['scenes'])
                boots[method][group]={'scenes':b['scenes'].copy(),'draws':b['scene_draw_counts'].copy(),
                    'fid':b['fids'][:,1].copy(),'dino_gt':b['dino'][:,1,0].copy(),'dino_input':b['dino'][:,1,1].copy(),
                    'dino_common_gt':b['dino_common'][:,1,0].copy(),'fvd':eb['fvd'][:,1].copy(),'lpips':eb['lpips_scene_equal'][:,1].copy()}
    differences=[]
    for candidate,reference in (*PAIRS,('U','official_A0'),('rank','official_A0')):
        for group,entry in summaries[candidate].items():
            a,b=boots[candidate][group],boots[reference][group]
            np.testing.assert_array_equal(a['draws'],b['draws']);np.testing.assert_array_equal(a['scenes'],b['scenes'])
            for metric,value in entry['metrics'].items():
                baseline=summaries[reference][group]['metrics'][metric]
                if value is None or baseline is None:continue
                vals=a[metric]-b[metric];valid=vals[np.isfinite(vals)];assert len(valid)>0
                differences.append({'candidate':candidate,'reference':reference,'group':group,'metric':metric,
                    'difference':value-baseline,'relative_percent':100*(value-baseline)/baseline if baseline else None,
                    'ci95':np.percentile(valid,[2.5,97.5]).tolist(),'valid_repeats':len(valid),
                    'direction':'change magnitude only' if metric=='dino_input' else 'negative improves'})
    result={'status':'complete','size_wh':[512,288],'methods':summaries,'contrasts':differences,
            'scope':'Fixed three-scene/three-log common continuous set; scene paired bootstrap; historical test viewing retained'}
    save(OUT/'shared.json',result)
    with (OUT/'shared_scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','condition','metric','value'])
        for m,groups in summaries.items():
            for g,r in groups.items():
                for k,v in r['metrics'].items():w.writerow([m,g,k,v])
    return result


def interventions(native_result):
    rows=load_records(RUN/'interventions/normal','val')
    original=load_records(RUN/'native_1024/val/rank','val')
    for a,b in zip(rows,original):
        assert a['pair_id']==b['pair_id'] and abs(a['lpips']-b['lpips'])<=2e-7
        assert a['roi']==b['roi']
        if a['asset_lpips'] is not None:assert abs(a['asset_lpips']-b['asset_lpips'])<=2e-7
    base={};baseboot={}
    for metric in ('lpips','asset_lpips'):base[metric],baseboot[metric]=aggregate(rows,metric)
    results={}
    for mode in ('uniform','global','shift','matched_norm'):
        for layer in ('4','9','14','19','all'):
            name=f'{mode}_{layer}';records=load_records(RUN/'interventions'/name,'val');stats={};differences=[]
            for metric in ('lpips','asset_lpips'):
                stats[metric],boot=aggregate(records,metric)
                differences.append(contrast(stats[metric],base[metric],boot,baseboot[metric],name,'normal',metric))
            matches=[]
            for row in records:
                for value in row['layers'].values():
                    if 'norm_match' in value:matches.append(value['norm_match'])
            match=None
            if matches:
                eligible=sum(x['eligible_tokens'] for x in matches);matched=sum(x['matched_tokens'] for x in matches);tokens=sum(x['tokens'] for x in matches)
                match={'total_tokens':tokens,'eligible_tokens':eligible,'matched_tokens':matched,
                    'coverage':matched/tokens,'within_1pct':sum(x['matched_within_1pct'] for x in matches)/matched if matched else None,
                    'worst_relative_norm_error':max(x['post_quantization_relative_norm_error_max'] or 0 for x in matches),
                    'near_zero_tokens':sum(x['near_zero_direction_tokens'] for x in matches),
                    'zero_actual_increment_tokens':sum(x['zero_actual_increment_tokens'] for x in matches),
                    'unbracketed_tokens':sum(x['unbracketed_tokens'] for x in matches)}
            results[name]={'metrics':stats,'contrasts':differences,'norm_matching':match}
    # Route summaries are measured from the unmodified trained model only.
    routing={}
    for layer in ('4','9','14','19'):
        values=[r['layers'][layer] for r in rows]
        routing[layer]={'strength_mean':float(np.mean([v['strength_mean'] for v in values])),
            'relative_mean':np.mean([v['relative_mean'] for v in values],axis=0).tolist(),
            'relative_spatial_std':np.mean([v['relative_spatial_std'] for v in values],axis=0).tolist(),
            'component_injection_norm_mean':np.mean([v['component_injection_norm_mean'] for v in values],axis=0).tolist()}
    result={'status':'complete','validation_records':2810,'normal_matches_native_rank':True,'interventions':results,'normal_routing':routing,
        'causal_limit':'Post-training interventions; same-input BF16 c=1 direction and local strength retained; approximate norm match must be judged with coverage/error',
        'single_layers_precede_joint':True,'training_checkpoint_frozen':True}
    save(OUT/'interventions.json',result)
    return result


def visuals():
    members=list(map(json.loads,(RUN/'data/test.jsonl').read_text().splitlines()));lookup={r['pair_id']:r for r in members}
    method_rows={m:{r['pair_id']:r for r in load_records(RUN/f'native_1024/test/{m}','test')} for m in METHODS}
    cases=[]
    for scene in sorted({r['scene'] for r in members}):
        ids=sorted(r['pair_id'] for r in members if r['scene']==scene)
        gain=sorted(ids,key=lambda k:method_rows['rank'][k]['lpips']-method_rows['strength'][k]['lpips'])
        first=method_rows['rank'][gain[0]]['lpips']-method_rows['strength'][gain[0]]['lpips']
        last=method_rows['rank'][gain[-1]]['lpips']-method_rows['strength'][gain[-1]]['lpips']
        cases.extend((k,scene,tag) for k,tag in [(ids[0],'fixed'),(ids[1],'fixed'),
            (gain[0],'largest_gain' if first<0 else 'smallest_regression'),
            (gain[-1],'largest_regression' if last>0 else 'smallest_gain')])
    dest=OUT/'visuals';dest.mkdir(exist_ok=True);records=[]
    rng=np.random.default_rng(42)
    for index,(key,scene,selection) in enumerate(cases):
        source=lookup[key];paths=[source['input'],source['gt']]+[method_rows[m][key]['prediction'] for m in METHODS]
        names=['Input','GT',*METHODS];canvas=Image.new('RGB',(6*512,318),'white');draw=ImageDraw.Draw(canvas)
        for column,(label,path) in enumerate(zip(names,paths)):
            with Image.open(path) as im:canvas.paste(im.convert('RGB').resize((512,288),Image.Resampling.LANCZOS),(column*512,30))
            draw.text((column*512+6,8),label,fill='black')
        path=dest/f'{index:02d}_{scene}_{selection}.png';canvas.save(path)
        order=['strength','rank'] if rng.integers(2)==0 else ['rank','strength']
        blind=Image.new('RGB',(1024,318),'white');d=ImageDraw.Draw(blind)
        for column,m in enumerate(order):
            with Image.open(method_rows[m][key]['prediction']) as im:blind.paste(im.resize((512,288),Image.Resampling.LANCZOS),(column*512,30))
            d.text((column*512+6,8),'A' if column==0 else 'B',fill='black')
        blind_path=dest/f'{index:02d}_blind.png';blind.save(blind_path)
        roi=method_rows['rank'][key]['roi'];roi_path=None
        if roi:
            roi_canvas=Image.new('RGB',(6*320,350),'white');d=ImageDraw.Draw(roi_canvas)
            for column,(label,p) in enumerate(zip(names,paths)):
                with Image.open(p) as im:
                    full=im.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
                    crop=full.crop(roi);crop.thumbnail((320,320));roi_canvas.paste(crop,(column*320,30))
                d.text((column*320+6,8),label,fill='black')
            roi_path=dest/f'{index:02d}_asset.png';roi_canvas.save(roi_path)
        records.append({'id':key,'scene':scene,'selection':selection,'panel':str(path),'blind':str(blind_path),'blind_A':order[0],'blind_B':order[1],
                        'asset_panel':str(roi_path) if roi_path else None,'rank_minus_strength_lpips':method_rows['rank'][key]['lpips']-method_rows['strength'][key]['lpips']})
    save(OUT/'visual_cases.json',{'status':'complete','cases':records,'human_preference_votes_collected':False,
                                'selection':'fixed first2 plus largest LPIPS gain/regression per scene; selection types retained'})


def write_report(n,s=None,d=None):
    text=['# 空间条件化低秩适配实验结果','',
        '三组从相同 U 出发，在原 12,832 对 production 上各追加 3,208 步；1024×576、τ250、h0、有效 batch8，官方主干冻结。单训练种子。原生与公共结果分表，不将尺寸、像素路径或聚合不同的数值混合。','',
        '**原生 1024×576 完整测试**：2,750 对、6 场景、4 log。先平均同曝光变体，再计算场景均值并对场景等权。资产 LPIPS 为原 ROI 诊断。','',
        '| 方法 | 全图 LPIPS ↓ | 资产 LPIPS ↓ |','|---|---:|---:|']
    for m,g in n['methods']['test'].items():text.append(f"| {m} | {g['lpips']['mean']:.5f} | {g['asset_lpips']['mean']:.5f} |")
    text+=['','| 对照 | 全图差值 | 95% 配对 log 区间 | 改善 log |','|---|---:|---|---:|']
    for v in n['contrasts']['test']:
        if v['metric']=='lpips':text.append(f"| {v['candidate']} − {v['reference']} | {v['difference']:.8f} | [{v['ci95'][0]:.8f}, {v['ci95'][1]:.8f}] | {v['improved_logs']}/4 |")
    central=next(v for v in n['contrasts']['test'] if v['candidate']=='rank' and v['reference']=='strength' and v['metric']=='lpips')
    text+=['',f"原生主对照 rank−strength={central['difference']:.8f}。"+('区间低于零，支持本集合上的 LPIPS 改善。' if central['ci95'][1]<0 else '区间高于零，当前 LPIPS 支持退化。' if central['ci95'][0]>0 else '区间跨零，当前证据不能明确区分两者。'),
           '这不是新盲测集，也不能把单种子和少量独立 log 的结果推广为一般性结论。完整逐图、逐场景、逐 log 数据在 native.json 和 CSV。','']
    if s:
        text+=['**公共 512×288 真实重推结果**：每方法 2,780 次单步预测、2,732 条共同评分；每条件 683 帧、36 个不重叠 16 帧片段。资产 DINO 是结构距离，对输入的距离仅表示改动量。','']
        for group in sorted(s['methods']['U']):
            text += [f'**条件：{group}**','','| 方法 | FID ↓ | FVD ↓ | LPIPS ↓ | DINO / GT ↓ | DINO / input |','|---|---:|---:|---:|---:|---:|']
            for m,groups in s['methods'].items():
                values=groups[group]['metrics'];cells=[]
                for metric in ('fid','fvd','lpips','dino_gt','dino_input'):
                    v=values[metric]
                    if v is None:cells.append('—');continue
                    formatted=f'{v:.2f}' if metric in ('fid','fvd') else f'{v:.5f}'
                    available=[g[group]['metrics'][metric] for g in s['methods'].values() if g[group]['metrics'][metric] is not None]
                    cells.append('**'+formatted+'**' if metric!='dino_input' and v==min(available) else formatted)
                text.append('| '+m+' | '+' | '.join(cells)+' |')
            text.append('')
        text+=['公共四条件的配对差值和 95% 场景区间保存在 shared.json；三个 log 不因重复重采样而变成大量独立场景。FID/FVD、LPIPS、资产结构的取舍须分别解释，不只选最有利的一列。','']
    if d:
        text+=['**完整验证集干预**：2,810 对。下表为干预减正常 rank，正值表示移除该机制后 LPIPS 变差；先执行单层，再执行四层联合。','',
               '| 干预 | LPIPS 差值 | 95% 配对 log 区间 | 范数匹配 ≤1% 的位置比例 |','|---|---:|---|---:|']
        for name,v in d['interventions'].items():
            c=v['contrasts'][0];match=v['norm_matching'];valid='—' if match is None or match['within_1pct'] is None else f"{match['within_1pct']:.2%}"
            text.append(f"| {name} | {c['difference']:.8f} | [{c['ci95'][0]:.8f}, {c['ci95'][1]:.8f}] | {valid} |")
        text+=['','范数诊断采用同输入下真实 BF16 的 c=1 分支方向，保留局部 s，并匹配实际注入范数；近零、零增量和量化误差单列。工程中已验证 uniform 路由的空干预逐像素不变。范数误差或覆盖不足时不能将该项当作严格方向因果证据。单层结论与联合干预分开看，联合干预会改变下游输入。',
               'rank 胜过 strength 首先支持更丰富的局部条件化；输入子空间、门控参数量和幅度范围仍可能影响效果，不自动赋予分量“资产专家/背景专家”的语义。','',
               '**视觉材料与交付**：visual_cases.json 保留固定案例、改善与退化案例及盲排映射；visuals/ 为对应图像。没有收集人工投票，不给出偏好胜率。训练、清单、权重、逐帧事件、完整精度分数与指标权重均保留。']
    text+=['','本报告由实际结果生成。自动完整性检查与人工科学解读分别记录，不能把脚本成功退出当作视觉结论已经审阅。','']
    (OUT/'实验结果报告.md').write_text('\n'.join(text))


def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['native','all'],required=True);a=p.parse_args()
    OUT.mkdir(exist_ok=True);n=native()
    if a.part=='native':write_report(n)
    else:
        s=shared();d=interventions(n);visuals();write_report(n,s,d)
    print('RANK_REPORT_COMPLETE',a.part,flush=True)


if __name__=='__main__':main()
