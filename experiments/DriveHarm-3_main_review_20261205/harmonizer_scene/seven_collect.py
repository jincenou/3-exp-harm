"""Collect the seven frozen metrics and separate mechanism/external-baseline deltas."""
import csv
import json
import numpy as np
from harmonizer_eval.common import lines,read_json,save_json,sha
from harmonizer_eval.seven_collect import scene_mean,METRICS,DIGITS
from .seven import RUN,SEVEN,OUT,STANDARD,PARENT_SHA,METHODS,verify_parent

LABELS={'A0':'官方 Harmonizer A0','common':'新共同适配起点','uniform8':'统一 LoRA rank-8','uniform16':'统一 LoRA rank-16',
        'E0':'固定日间常规专家','E1':'固定雨湿专家','known':'环境标签选专家（诊断）','predicted':'输入预测场景选专家','swapped':'交换环境标签（诊断）',
        'Input':'未修复 Input','trained3000_A0':'既有微调 A0（公共参照）'}

def main():
    verify_parent();rows=lines(OUT/'evaluation_manifest.jsonl');assets=lines(OUT/'assets.jsonl');clips=lines(OUT/'clips.jsonl');token=sha(OUT/'protocol.yaml')
    parent=read_json(STANDARD/'metrics_summary.json');groups={}
    for i,r in enumerate(rows):groups.setdefault('/'.join((r['cohort'],r['split'],r['quality'])),[]).append(i)
    inp=np.load(SEVEN/'methods/Input/features.npz');di=inp['dino_features'].astype(np.float64);di/=np.linalg.norm(di,axis=1,keepdims=True)
    result={k:{m:parent['groups'][k][m] for m in ['Input','trained3000_A0']} for k in groups};raw=[];provenance={}
    for method in METHODS:
        directory=SEVEN/f'methods/scene_{method}';receipt=read_json(directory/'complete.json')
        if receipt['protocol_sha256']!=token:raise RuntimeError('Wrong seven-metric identity')
        for name,digest in receipt['artifacts'].items():
            if sha(directory/name)!=digest:raise RuntimeError('Feature artifact changed')
        c=np.load(directory/'features.npz');lp=np.load(directory/'extensions/lpips.npz');core=read_json(directory/'core/summary.json');ext=read_json(directory/'extensions/summary.json');asset=read_json(directory/'asset_fid.json')
        if c['ids'].tolist()!=[r['id'] for r in rows] or lp['ids'].tolist()!=[r['id'] for r in rows]:raise RuntimeError('Frame members changed')
        if c['asset_ids'].tolist()!=[r['id'] for r in assets] or c['clip_ids'].tolist()!=[r['id'] for r in clips]:raise RuntimeError('Asset/video members changed')
        if asset['identity']['protocol_sha256']!=token or asset['identity']['candidate_features_sha256']!=sha(directory/'features.npz'):raise RuntimeError('Asset FID identity changed')
        d=c['dino_features'].astype(np.float64);d/=np.linalg.norm(d,axis=1,keepdims=True);cos=np.clip((d*di).sum(1),-1,1);values=lp['distances'][:,1].astype(np.float64)
        for key,selected in groups.items():
            cohort,_,quality=key.split('/');cs=[i for i,v in enumerate(clips) if '/'.join((v['cohort'],v['split'],v['quality']))==key]
            aa=[i for i,v in enumerate(assets) if v['quality']==quality] if cohort=='long_multi' else [];gg=[i for i in aa if assets[i]['geometry_valid']]
            if len(selected)!=683 or len(cs)!=36 or (aa and (len(aa)!=2053 or len(gg)!=1533)):raise RuntimeError('Frozen counts mismatch')
            score={'FID':float(core['groups'][key]['fid'][1]),'FVD':float(ext['groups'][key]['fvd']['values'][1]),
                   'FID-A*':asset['values'][quality]['FID-A*'] if aa else None,'LPIPS':scene_mean(values,selected,rows),
                   'DINO':scene_mean(cos,selected,rows),'Temporal':float(np.mean(c['temporal'][cs],dtype=np.float64)),
                   'Geometry':float(100*(1-np.mean(c['geometry_iou'][gg],dtype=np.float64))) if gg else None}
            if abs(score['LPIPS']-ext['groups'][key]['lpips']['scene_equal_mean'][1])>1e-12:raise RuntimeError('LPIPS aggregation differs')
            if not all(v is None or np.isfinite(v) for v in score.values()):raise RuntimeError('Invalid metric')
            result[key][method]=score
        raw.extend({'method':method,'record_id':r['id'],'LPIPS':float(values[i]),'DINO':float(cos[i])} for i,r in enumerate(rows))
        provenance[method]={'features_sha256':sha(directory/'features.npz'),'core_sha256':sha(directory/'core/summary.json'),
                            'extensions_sha256':sha(directory/'extensions/summary.json'),'asset_fid_sha256':sha(directory/'asset_fid.json')}
    # Exact same old A0 pixels must reproduce the standard within predeclared numerical tolerances.
    tolerances={'FID':.001,'FVD':.001,'FID-A*':.001,'LPIPS':1e-6,'DINO':1e-6,'Temporal':1e-12,'Geometry':1e-6};recheck={}
    for key in groups:
        recheck[key]={m:None if result[key]['A0'][m] is None else result[key]['A0'][m]-parent['groups'][key]['official_A0'][m] for m in METRICS}
        if any(v is not None and abs(v)>tolerances[m] for m,v in recheck[key].items()):raise RuntimeError('A0 standard numerical recheck failed: '+str(recheck[key]))
    save_json(OUT/'standard_recheck.json',{'status':'passed','parent_protocol_sha256':PARENT_SHA,'full_precision_errors':recheck,'absolute_tolerances':tolerances})
    save_json(OUT/'metrics_summary.json',{'status':'complete','protocol_sha256':token,'parent_protocol_sha256':PARENT_SHA,'groups':result,'provenance':provenance})
    order=['Input','trained3000_A0',*METHODS];delta={k:{m:{b:{metric:None if scores[m][metric] is None or scores[b][metric] is None else scores[m][metric]-scores[b][metric]
                    for metric in METRICS} for b in ['uniform8','trained3000_A0']} for m in METHODS} for k,scores in result.items()}
    save_json(OUT/'metric_deltas.json',delta)
    with (OUT/'all_conditions_full_precision.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition','method_id',*METRICS])
        for k,scores in result.items():
            for m in order:w.writerow([k,m,*[scores[m][v] for v in METRICS]])
    (OUT/'per_frame_scores.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in raw))
    text='**整图场景专家：统一七指标**\n\n主条件为30k＋多对象回插。共同测试为3个场景、683帧、36个十六帧片段，资产项使用2,053个裁剪和1,533个参考。\n\n'
    text+='主机制对照是输入路由对统一rank-8；rank-16用于容量对照。既有微调A0为历史设置匹配的公共参照，其训练来源不同，差值不能全部归给专家。已知标签与交换标签为诊断行，不参加最优值标粗。\n\n'
    for key in ['long_multi/test/30k',*sorted(k for k in groups if k!='long_multi/test/30k')]:
        scores=result[key];eligible=[m for m in order if m not in ['Input','known','swapped']]
        best={v:(max if v in ['DINO','Temporal'] else min)(scores[m][v] for m in eligible if scores[m][v] is not None) for v in METRICS if any(scores[m][v] is not None for m in eligible)}
        text+=f'**{key}**\n\n| Method | FID ↓ | FVD ↓ | FID-A* ↓ | LPIPS ↓ | DINO ↑ | Temporal ↑ | Geometry ↓ |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
        for m in order:
            cells=[]
            for metric,digits in zip(METRICS,DIGITS):
                value=scores[m][metric];s='N/A' if value is None else f'{value:.{digits}f}'
                if m in eligible and value is not None and abs(value-best[metric])<1e-12:s='**'+s+'**'
                cells.append(s)
            text+='| '+LABELS[m]+' | '+' | '.join(cells)+' |\n'
        text+='\n'
    text+='DINO为对同帧Input的相似度；Temporal包含真实运动且受平滑影响；Geometry为固定车辆检测器与三维投影参考的匹配误差，包含检测器误差。完整精度和两种基线差值分别保留。\n'
    text+='原生测试只有一个雨湿测试log，夜间只有一个训练来源log而未纳入正式实验。公共基准三场景不能证明广泛环境泛化。rank-16扩维矩阵相同，但公共BF16路径存在记录在shared_preflight中的初始像素舍入差异；双专家与rank-8的起点逐像素一致。\n'
    (OUT/'evaluation_report.md').write_text(text)
    print('SCENE_SEVEN_METRICS_COMPLETE',flush=True)

if __name__=='__main__':main()
