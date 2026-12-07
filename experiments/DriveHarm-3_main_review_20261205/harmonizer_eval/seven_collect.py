"""Assemble exactly seven metrics, paired deltas, and existing LPIPS time trends."""
import csv
from collections import defaultdict
import numpy as np
from .common import ROOT, sha, lines, read_json, save_json
from .seven_metrics import RUN, OUT, configure
from .seven_worker import verify_protocol
from .statistics import fid

METRICS=['FID','FVD','FID-A*','LPIPS','DINO','Temporal','Geometry']
DIGITS=[2,2,2,5,5,5,3]
LABELS={'Input':'Input','official_A0':'Original DH · A0','official_A1':'Original DH · A1 (oracle)',
    'official_A2':'Original DH · A2','official_A3':'Original DH · A3',
    'trained3000_A0':'Fine-tuned DH · A0','trained3000_A1':'Fine-tuned DH · A1 (oracle)',
    'trained3000_A2':'Fine-tuned DH · A2','trained3000_A3':'Fine-tuned DH · A3',
    'moe_B1':'MoE · 固定等权双专家','moe_B2':'MoE · 共享门控双专家','moe_B3':'MoE · 独立门控双专家','rankstudy_U':'低秩共同起点 U',
    'rankstudy_static':'固定低秩适配 static','rankstudy_strength':'空间强度门控 strength','rankstudy_rank':'空间分量门控 rank'}


def feature_cache(method,token):
    p=RUN/'methods'/method;r=read_json(p/'complete.json');assert r['status']=='complete' and r['protocol_sha256']==token
    for name,expected in r['artifacts'].items():assert sha(p/name)==expected
    return np.load(p/'features.npz',allow_pickle=False)


def scene_mean(values,selected,rows):
    scenes=sorted({rows[i]['scene'] for i in selected})
    return float(np.mean([np.asarray([values[i] for i in selected if rows[i]['scene']==s],np.float64).mean() for s in scenes]))


def table(results,methods):
    header='| Method | FID ↓ | FVD ↓ | FID-A* ↓ | LPIPS ↓ | DINO ↑ | Temporal ↑ | Geometry ↓ |\n'
    header+='|---|---:|---:|---:|---:|---:|---:|---:|\n'
    eligible=[m for m in methods if m!='Input' and not m.endswith('_A1')]
    best={key:(min if key not in ('DINO','Temporal') else max)(results[m][key] for m in eligible if results[m][key] is not None)
        for key in METRICS if any(results[m][key] is not None for m in eligible)}
    for m in methods:
        cells=[]
        for key,digit in zip(METRICS,DIGITS):
            v=results[m][key];value='N/A' if v is None else f'{v:.{digit}f}'
            if m in eligible and v is not None and abs(v-best[key])<1e-12:value='**'+value+'**'
            cells.append(value)
        header+='| '+LABELS[m]+' | '+' | '.join(cells)+' |\n'
    return header


def main():
    configure();token=verify_protocol();rows=lines(OUT/'evaluation_manifest.jsonl');assets=lines(OUT/'assets.jsonl');clips=lines(OUT/'clips.jsonl')
    registry=read_json(OUT/'methods.json');methods=['Input']+[r['model_id'] for r in registry];lookup={r['model_id']:r for r in registry}
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups['/'.join((r['cohort'],r['split'],r['quality']))].append(i)
    inp=feature_cache('Input',token);gt=feature_cache('GT',token)
    input_dino=inp['dino_features'].astype(np.float64);input_dino/=np.linalg.norm(input_dino,axis=1,keepdims=True)
    result={k:{} for k in groups};raw={};cache_audit={};sources={}
    for method in methods:
        c=feature_cache(method,token)
        assert c['ids'].tolist()==[r['id'] for r in rows] and c['asset_ids'].tolist()==[a['id'] for a in assets]
        assert c['clip_ids'].tolist()==[v['id'] for v in clips]
        dino=c['dino_features'].astype(np.float64);dino/=np.linalg.norm(dino,axis=1,keepdims=True)
        cosine=np.clip((dino*input_dino).sum(1),-1,1)
        reg=lookup['official_A0'] if method=='Input' else lookup[method]
        core=read_json(reg['core']+'/summary.json');ext=read_json(reg['extensions']+'/summary.json')
        assert sha(reg['core']+'/summary.json')==reg['core_summary_sha256']
        assert sha(reg['extensions']+'/summary.json')==reg['extensions_summary_sha256']
        assert sha(reg['extensions']+'/lpips.npz')==reg['lpips_sha256']
        assert sha(reg['extensions']+'/fvd.npz')==reg['fvd_sha256']
        lp=np.load(reg['extensions']+'/lpips.npz',allow_pickle=False)
        assert lp['ids'].tolist()==[r['id'] for r in rows]
        column=0 if method=='Input' else 1;values=lp['distances'][:,column].astype(np.float64)
        distances=read_json(RUN/'methods'/method/'asset_fid.json')
        assert distances['status']=='complete' and distances['identity']['protocol_sha256']==token
        assert distances['identity']['candidate_features_sha256']==sha(RUN/'methods'/method/'features.npz')
        assert distances['identity']['reference_features_sha256']==sha(RUN/'methods/GT/features.npz')
        assert distances['identity']['aggregation_source_sha256']==sha(ROOT/'harmonizer_eval/seven_asset_distance.py')
        raw[method]={'dino':cosine,'lpips':values,'geometry_iou':c['geometry_iou'].copy(),'temporal':c['temporal'].copy()}
        for name,selected in groups.items():
            cohort,split,quality=name.split('/')
            crop_indices=[i for i,a in enumerate(assets) if a['quality']==quality] if cohort=='long_multi' else []
            geom_indices=[i for i in crop_indices if assets[i]['geometry_valid']]
            clip_indices=[i for i,v in enumerate(clips) if '/'.join((v['cohort'],v['split'],v['quality']))==name]
            assert len(selected)==683 and len(clip_indices)==36
            lpips=scene_mean(values,selected,rows)
            assert abs(lpips-ext['groups'][name]['lpips']['scene_equal_mean'][column])<1e-12
            fid_a=distances['values'][quality]['FID-A*'] if crop_indices else None
            if crop_indices:assert distances['values'][quality]['n']==len(crop_indices)
            score={'FID':float(core['groups'][name]['fid'][column]),'FVD':float(ext['groups'][name]['fvd']['values'][column]),
                'FID-A*':fid_a,'LPIPS':lpips,'DINO':scene_mean(cosine,selected,rows),
                'Temporal':float(np.mean(c['temporal'][clip_indices],dtype=np.float64)),
                'Geometry':float(100*(1-np.mean(c['geometry_iou'][geom_indices],dtype=np.float64))) if geom_indices else None}
            assert all(v is None or np.isfinite(v) for v in score.values());result[name][method]=score
            print('COLLECTED',name,method,score,flush=True)
        cache_audit[method]={'feature_receipt_sha256':sha(RUN/'methods'/method/'complete.json'),
            'asset_fid_sha256':sha(RUN/'methods'/method/'asset_fid.json'),
            'core_summary_sha256':reg['core_summary_sha256'],'extensions_summary_sha256':reg['extensions_summary_sha256']}
        c.close()
    # Save full precision separately; display rounding never feeds deltas or rankings.
    save_json(OUT/'metrics_summary.json',{'status':'complete','protocol_sha256':token,'metrics':METRICS,'methods':methods,'groups':result,
        'counts':{'frames_per_condition':683,'clips_per_condition':36,'asset_crops_per_multi_condition':2053,'geometry_refs_per_multi_condition':1533},
        'provenance':cache_audit})
    primary='long_multi/test/30k'
    with (OUT/'metrics_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['Method']+METRICS)
        for m in methods:writer.writerow([LABELS[m]]+[('N/A' if result[primary][m][k] is None else f'{result[primary][m][k]:.{d}f}') for k,d in zip(METRICS,DIGITS)])
    with (OUT/'all_conditions_full_precision.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['condition','method_id']+METRICS)
        for name in groups:
            for m in methods:writer.writerow([name,m]+[result[name][m][k] for k in METRICS])
    deltas={}
    for name,res in result.items():
        deltas[name]={}
        for m in methods:
            history=lookup[m]['model_card']['inference']['history_length'] if m in lookup else 0
            baseline='trained3000_A0' if history==0 else 'trained3000_A3'
            diff=lambda b:{k:None if res[m][k] is None or res[b][k] is None else res[m][k]-res[b][k] for k in METRICS}
            deltas[name][m]={'minus_finetuned_A3':diff('trained3000_A3'),'history_matched_baseline':baseline,'minus_history_matched':diff(baseline)}
        for prefix in ('official','trained3000'):
            deltas[name][prefix+'_A3_minus_A0']={k:None if res[prefix+'_A3'][k] is None else res[prefix+'_A3'][k]-res[prefix+'_A0'][k] for k in METRICS}
    save_json(OUT/'metric_deltas.json',deltas)
    with (OUT/'metric_deltas.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['condition','method_id','baseline_id']+METRICS)
        for name in groups:
            for m in methods:
                writer.writerow([name,m,'trained3000_A3']+[deltas[name][m]['minus_finetuned_A3'][k] for k in METRICS])
    trend=[]
    lengths={'scene-0018':231,'scene-0103':229,'scene-0637':235}
    for prefix in ('official','trained3000'):
        for name,selected in groups.items():
            difference=raw[prefix+'_A3']['lpips']-raw[prefix+'_A0']['lpips']
            for scene in lengths:
                for part in range(3):
                    ids=[i for i in selected if rows[i]['scene']==scene and (3*(rows[i]['frame_index']-4)//(lengths[scene]-4))==part]
                    trend.append({'weights':prefix,'condition':name,'scene':scene,'third':part+1,'n':len(ids),
                                  'lpips_A3_minus_A0':float(difference[ids].mean())})
    save_json(OUT/'time_trends.json',trend)
    with (OUT/'per_frame_scores.jsonl').open('w') as stream:
        import json
        for m in methods:
            for i,r in enumerate(rows):stream.write(json.dumps({'method':m,'record_id':r['id'],'LPIPS':float(raw[m]['lpips'][i]),'DINO':float(raw[m]['dino'][i])})+'\n')
    # GT detector behavior is a diagnostic of the chosen metric, not an eighth main metric.
    gi=gt['geometry_iou'];valid=np.isfinite(gi)
    save_json(RUN/'audit/gt_detector_behavior.json',{'eligible_refs':int(valid.sum()),'unmatched_refs':int((gi[valid]==0).sum()),
        'note':'Actual real-image detection failures and silhouette/3D box differences must qualify Geometry interpretation.',
        'raw_iou_features':str(RUN/'methods/GT/features.npz')})
    report='**统一七指标评测：长序列共同基准**\n\n'
    report+='主条件为 30k＋多对象回插。三个场景、683 张评分图、36 个十六帧片段、2,053 个独立资产裁剪、1,533 个车辆框参考。所有方法共用成员和参考。\n\n'
    report+='粗体仅在可部署方法行中比较；Input 和 A1 真实历史 oracle 为参考行。所有表中 A1 均使用过去实拍，不能与自身历史部署能力混为一谈。\n\n'
    report+=table(result[primary],methods)
    report+='\n**结果说明**\n\n'
    for prefix,label in (('official','官方'),('trained3000','已有微调')):
        d=deltas[primary][prefix+'_A3_minus_A0']
        report+=f'{label}同权重 A3−A0：FID {d["FID"]:+.2f}，FVD {d["FVD"]:+.2f}，FID-A* {d["FID-A*"]:+.2f}，LPIPS {d["LPIPS"]:+.5f}，DINO {d["DINO"]:+.5f}，Temporal {d["Temporal"]:+.5f}，Geometry {d["Geometry"]:+.3f}。这是历史输入策略差异，不是重新训练带来的差异。\n\n'
    report+='官方自身历史在主条件下整图FID/FVD/LPIPS较差，同时资产FID和Temporal较好；指标之间存在取舍。已有微调A3与自身A0的整图点估计差异较小，不能仅凭这一张表宣称历史普遍有益或有害。\n\n'
    report+='三个双专家方法的资产FID约42，低于已有微调A0的55.43，车辆框Geometry也较低；但LPIPS高于已有微调A0。它们的底座、训练内容和预算与model_3000不同，这只能说明这些已完成方法在共同测试集上的表现，不能把跨训练设置的全部差值归因于门控架构。双专家行的B1/B2命名与Self-Rollout B1/B2无关。\n\n'
    report+='同预算rank-study中，static/strength/rank的整体FID和LPIPS接近；rank相对strength的改善幅度较小，DINO内容保持略降。应结合各方法的原训练对照和干预证据理解，不据本次七指标表新增“空间专家分工有效”的结论。所有新增指标比较均为点估计，未加入重训随机性。\n\n'
    for prefix,label in (('official','官方'),('trained3000','已有微调')):
        pairs={}
        for t in trend:
            if t['weights']==prefix:pairs.setdefault((t['condition'],t['scene']),{})[t['third']]=t['lpips_A3_minus_A0']
        smaller=sum(v[3]<v[1] for v in pairs.values())
        report+=f'{label}的12个场景×条件组合中，{smaller}个组合的末段A3−A0 LPIPS差距小于前段。这是512协议的时间趋势，仍不支持普遍持续扩大；原1024重启与扰动证据单独保留。\n\n'
    for name in groups:
        if name!=primary:report+='\n**'+name+'**\n\n'+table(result[name],methods)
    report+='\n**指标、来源与复用**\n\n'
    report+='FID/FVD/LPIPS 复用既有同像素缓存，原始 summary、特征及清单 SHA 已核对。FID 为 Inception Pool3 2048 维集合距离；FVD 为固定 I3D 400 维、16 帧、36 段集合距离；LPIPS 为 VGG v0.1，对实拍 GT 逐帧评分后场景等权。\n\n'
    report+='FID-A* 是本项目新冻结的逐资产裁剪协议：可见 alpha>=128、单资产两质量共同框、各边15%外扩；每质量2,053个裁剪，共同GT裁剪集合。不是旧多对象联合ROI，也未宣称复现历史星号。DINO 为 DINOv2 ViT-B/14 全图224×224 CLS余弦相似度，参考未修复输入，场景等权；不是旧DINO-struct距离。\n\n'
    report+='Temporal=1−相邻RGB像素绝对差均值（RGB在[0,1]），按公共16帧片段计算并片段等权。它受到正常驾驶运动影响，且平滑也可能提高分数。Geometry=100×(1−平均匹配IoU)：三维原车辆框投影，固定Faster R-CNN车辆检测，按类别一对一最大总IoU匹配，漏检0；只统计固定可见性规则下的插入车辆。无回插时资产与车辆项不适用。\n\n'
    report+=f'在实拍 GT 的 {int(valid.sum())} 个几何参考中，固定检测器也有 {int((gi[valid]==0).sum())} 个未匹配。Geometry 包含检测器误差及完整三维投影框与可见二维轮廓之间的差别，不能全部归因于修复的几何错误。\n\n'
    report+='完整公式、权重SHA、预处理、阈值、源码和环境见 protocol.yaml；逐帧/逐资产原始量、检测框和匹配均保留。差值见 metric_deltas.json，三段趋势见 time_trends.json。有限的3个场景和36个视频片段不能支持广泛泛化结论；没有用测试成绩调整配置。\n\n'
    report+='**原研究与未完成任务**\n\n原1024×576的重启/扰动证据与本512表分开保存。本次没有重跑Harmonizer、修改权重或开展训练；未把512平均表现当作512传播干预结果。严格Self-Rollout B1/B2仍需共同单帧初始化、独立验证和原配置训练资源，当前评分完成不等于训练研究完成。\n'
    (OUT/'evaluation_report.md').write_text(report)
    save_json(RUN/'audit/collection.json',{'status':'complete','protocol_sha256':token,'methods':len(methods),'conditions':4,
        'source_sha256':sha(ROOT/'harmonizer_eval/seven_collect.py'),
        'artifacts':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name in ('metrics_summary.json','metrics_summary.csv','metric_deltas.json','metric_deltas.csv','time_trends.json','per_frame_scores.jsonl','evaluation_report.md')}})
    print('SEVEN_METRICS_COLLECTED',flush=True)


if __name__=='__main__':main()
