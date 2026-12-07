"""Paired cross-method results with full prediction/history identity verification."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import csv
import numpy as np
from .common import ROOT, Path, read_json, lines, sha, save_json, image
from .statistics import interval, scene_weights

LONG=ROOT/'runs/shared_long_512x288_20261205'
EXT=ROOT/'runs/shared_extensions_512x288_20261205'
MOE=ROOT/'runs/shared_moe_512x288_20261205'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['long','moe'],required=True)
    parser.add_argument('--core-only',action='store_true');a=parser.parse_args()
    root=LONG if a.family=='long' else MOE
    protocol=read_json(root/'protocol.json')
    for name,expected in protocol['source_sha256'].items():assert sha(ROOT/name)==expected
    assert sha(root/'records.jsonl')==protocol['records_sha256']
    records=lines(root/'records.jsonl');scores_expected=[r for r in records if r['score']]
    by_sequence=defaultdict(list)
    for r in records:by_sequence[r['sequence']].append(r)
    methods=([m+'_'+b for m in ('official','trained3000') for b in ('A0','A1','A2','A3')]
             if a.family=='long' else ['official_A0','moe_B1','moe_B2','moe_B3'])
    summaries={};boots={};file_identities={};artifacts={};source_identities={};predictions={};paths={}
    def remember(path):
        path=Path(path);source_identities[str(path)]=sha(path)
    def require_file(path,expected):
        path=str(path)
        if path in file_identities:assert file_identities[path]==expected
        file_identities[path]=expected
    for method in methods:
        dest=(LONG if method.startswith(('official','trained3000')) else MOE)/'methods'/method
        epath=EXT/'methods'/method if method.startswith(('official','trained3000')) else dest/'extensions'
        paths[method]=(dest,epath)
        done=read_json(dest/'inference_complete.json');assert done['status']=='complete' and done['model_id']==method
        src_protocol=LONG/'protocol.json' if method.startswith(('official','trained3000')) else MOE/'protocol.json'
        assert done['protocol_sha256']==sha(src_protocol)
        assert sha(dest/'predictions.jsonl')==done['predictions_manifest_sha256']
        assert sha(dest/'scoring_manifest.jsonl')==done['scoring_manifest_sha256']
        manifest=lines(dest/'scoring_manifest.jsonl');pred=lines(dest/'predictions.jsonl');predictions[method]={r['id']:r for r in pred}
        assert len(pred)==len(predictions[method])==2780 and len(manifest)==2732
        assert [r['id'] for r in manifest]==[r['id'] for r in scores_expected]
        assert [r['id'] for r in pred]==[r['id'] for r in records]
        for x,r in zip(manifest,scores_expected):
            for key in ('id','scene','log_token','quality','cohort','box','common_box','asset_valid','timestamp_us','camera','sample_data_token'):
                assert x[key]==r[key],(method,key,r['id'])
            for role in ('gt','input'):
                assert x['paths'][role]==r['paths'][role] and x['sha256'][role]==r['sha256'][role]
            assert x['sha256']['prediction']==predictions[method][r['id']]['prediction_sha256']
        for x,r in zip(pred,records):
            assert x['model_id']==method and x['protocol_sha256']==done['protocol_sha256']
            assert x['input_sha256']==r['sha256']['input']
            event=x['event'];assert event['dit_calls']==event['denoise_calls']==1 and event['timestep']==250
            assert event['trainable_parameters']==0
            require_file(x['prediction_path'],x['prediction_sha256'])
            for role in ('gt','input'):require_file(r['paths'][role],r['sha256'][role])
        core=read_json(dest/'scores/summary.json');cfg=read_json(dest/'scores/protocol.json')
        assert core['status']=='complete' and core['model_id']==method
        assert core['protocol_sha256']==sha(dest/'scores/protocol.json')
        assert core['features_sha256']==sha(dest/'scores/features.npz')
        assert cfg['manifest_sha256']==sha(dest/'scoring_manifest.jsonl')
        assert cfg['model_card_sha256']==sha(dest/'model_card.json')
        for name,expected in cfg['source_sha256'].items():assert sha(ROOT/'harmonizer_eval'/name)==expected
        with np.load(dest/'scores/features.npz',allow_pickle=False) as raw:
            assert raw['ids'].tolist()==[r['id'] for r in manifest]
            rgb=raw['rgb_sha256'].copy()
            assert raw['features'].shape==(2732,3,2048) and np.isfinite(raw['features']).all()
        if method==methods[0]:reference_rgb=rgb[:,:2]
        else:np.testing.assert_array_equal(rgb[:,:2],reference_rgb)
        summary={};boot={}
        for name,g in core['groups'].items():
            assert g['n']==683 and g['scenes']==g['logs']==3
            values={'fid':g['fid'][1],'dino_gt':g['dino'][1][0] if g['dino'] else None,
                'dino_input':g['dino'][1][1] if g['dino'] else None,
                'dino_common_gt':g['dino_common'][1][0] if g['dino_common'] else None}
            inputs={'fid':g['fid'][0],'dino_gt':g['dino'][0][0] if g['dino'] else None}
            bpath=dest/'scores'/g['bootstrap']['file'];remember(bpath)
            with np.load(bpath,allow_pickle=False) as b:
                draws=b['scene_draw_counts'].copy();scenes=b['scenes'].tolist()
                np.testing.assert_array_equal(draws,scene_weights(3,0))
                assert scenes==sorted({r['scene'] for r in records})
                np.testing.assert_allclose(interval(b['fids']),g['bootstrap']['fid_ci'],atol=1e-12)
                arrays={'fid':b['fids'][:,1].copy(),'dino_gt':b['dino'][:,1,0].copy(),
                    'dino_input':b['dino'][:,1,1].copy(),'dino_common_gt':b['dino_common'][:,1,0].copy()}
            summary[name]={'n':683,'scenes':3,'logs':3,'asset_n':g['asset_n'],'metrics':values,'input':inputs}
            boot[name]={'scenes':scenes,'draws':draws,'metrics':arrays}
        if not a.core_only:
            ext=read_json(epath/'summary.json');assert ext['status']=='complete' and ext['model_id']==method
            assert ext['identity']['extension_protocol_sha256']==sha(EXT/'protocol.json')
            assert ext['identity']['manifest_sha256']==sha(dest/'scoring_manifest.jsonl')
            assert ext['identity']['core_summary_sha256']==sha(dest/'scores/summary.json')
            assert ext['identity']['clips_sha256']==sha(EXT/'clips.jsonl')
            for name,expected in ext['artifact_sha256'].items():assert sha(epath/name)==expected
            for name,g in ext['groups'].items():
                v=summary[name];v['metrics'].update(lpips_scene_equal=g['lpips']['scene_equal_mean'][1],
                    lpips_record=g['lpips']['record_mean'][1],fvd=g['fvd']['values'][1])
                v['input'].update(lpips_scene_equal=g['lpips']['scene_equal_mean'][0],
                    lpips_record=g['lpips']['record_mean'][0],fvd=g['fvd']['values'][0])
                with np.load(epath/g['bootstrap_file'],allow_pickle=False) as b:
                    np.testing.assert_array_equal(b['scene_draw_counts'],boot[name]['draws'])
                    assert b['scenes'].tolist()==boot[name]['scenes']
                    np.testing.assert_allclose(interval(b['fvd']),g['fvd']['ci'],atol=1e-12)
                    np.testing.assert_allclose(interval(b['lpips_scene_equal']),g['lpips']['scene_equal_ci'],atol=1e-12)
                    boot[name]['metrics'].update(fvd=b['fvd'][:,1].copy(),lpips_scene_equal=b['lpips_scene_equal'][:,1].copy(),lpips_record=b['lpips_record'][:,1].copy())
            remember(epath/'summary.json')
        summaries[method]=summary;boots[method]=boot
        for p in [dest/'inference_complete.json',dest/'predictions.jsonl',dest/'scoring_manifest.jsonl',dest/'model_card.json',dest/'scores/summary.json',dest/'scores/protocol.json']:
            remember(p)
        print('SHARED_COMPARISON_METHOD_BOUND',method,flush=True)
    # Verify every frozen raw and predicted file once, rather than trusting manifests alone.
    def verify(item):
        p,h=item;assert sha(p)==h,p;return p
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(verify,file_identities.items()):pass
    # Validate actual history IDs, ordering and every referenced RGB hash.
    pixel_cache={}
    def pixel_hash(path):
        if path not in pixel_cache:
            pixel_cache[path]=hashlib.sha256(np.asarray(image(path)).tobytes()).hexdigest()
        return pixel_cache[path]
    for method in methods:
        branch=method.rsplit('_',1)[-1] if not method.startswith('moe_') else 'A0'
        notes=predictions[method]
        for rs in by_sequence.values():
            for i,r in enumerate(rs):
                expected=list(reversed(rs[i-4:i])) if i>=4 and branch!='A0' else []
                note=notes[r['id']]
                assert note['history_ids']==[s['id'] for s in expected]
                assert note['event']['history_frames']==len(expected)
                assert note['event']['input_shape']==[1,3,1+len(expected),288,512]
                if expected:
                    history_paths=[(s['paths']['gt'] if branch=='A1' else s['paths']['input'] if branch=='A2' else notes[s['id']]['prediction_path']) for s in expected]
                    assert note['history_rgb_sha256']==[pixel_hash(p) for p in history_paths]
                    assert all(s['timestamp_us']<r['timestamp_us'] and s['camera']==r['camera'] and s['scene']==r['scene'] for s in expected)
        print('SHARED_COMPARISON_HISTORY_VERIFIED',method,flush=True)
    contrasts=[]
    if a.family=='long':
        contrasts += [('trained3000_'+b,'official_'+b) for b in ('A0','A1','A2','A3')]
        contrasts += [(m+'_'+b,m+'_A0') for m in ('official','trained3000') for b in ('A1','A2','A3')]
    else:
        contrasts += [(m,'official_A0') for m in methods[1:]]
        contrasts += [('moe_B2','moe_B1'),('moe_B3','moe_B2'),('moe_B3','moe_B1')]
    paired=[]
    for candidate,reference in contrasts:
        for group in summaries[reference]:
            cb=boots[candidate][group];rb=boots[reference][group]
            assert cb['scenes']==rb['scenes'];np.testing.assert_array_equal(cb['draws'],rb['draws'])
            for metric,point in summaries[candidate][group]['metrics'].items():
                baseline=summaries[reference][group]['metrics'][metric]
                if point is None or baseline is None:continue
                values=cb['metrics'][metric]-rb['metrics'][metric];valid=np.isfinite(values)
                assert valid.any()
                ci=interval(values[valid]);diff=point-baseline
                paired.append({'candidate':candidate,'reference':reference,'group':group,'metric':metric,
                    'candidate_minus_reference':diff,'ci95':ci,'valid_repeats':int(valid.sum()),
                    'direction':'negative favors candidate' if metric!='dino_input' else 'change magnitude only'})
    reportdir=root/('reports_core' if a.core_only else 'reports');reportdir.mkdir(exist_ok=True)
    save_json(reportdir/'comparison.json',{'status':'core_only' if a.core_only else 'all_metrics_compared',
        'methods':summaries,'contrasts':paired,'sign':'candidate minus reference; negative improves distance except input-DINO change magnitude',
        'scope':'Three scenes and three acquisition logs; paired exploratory intervals, no multiple-comparison adjustment or test selection'})
    with (reportdir/'scores.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['method','group','n','asset_n','metric','value'])
        for method,groups in summaries.items():
            for group,g in groups.items():
                for metric,v in g['metrics'].items():writer.writerow([method,group,g['n'],g['asset_n'],metric,v])
    with (reportdir/'paired_differences.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['candidate','reference','group','metric','difference','ci_low','ci_high','valid_repeats'])
        for p in paired:writer.writerow([p['candidate'],p['reference'],p['group'],p['metric'],p['candidate_minus_reference'],*p['ci95'],p['valid_repeats']])
    text=['# '+('长序列与混合微调权重' if a.family=='long' else '多专家')+'统一基准结果','',
        '本报告使用同一套新版多对象连续测试成员、官方基座、512×288 原图重推、固定 t=250 和统一指标。三个场景分别来自三个采集 log，每条件评分 683 帧；不是全量 nuScenes 泛化结论。所有表格按质量和编辑条件分别计算，不跨不同测试集作绝对分数排名。','',
        '**状态：'+('本版本仅汇总核心 FID/DINO；LPIPS/FVD 待完整版本。' if a.core_only else '核心及扩展指标已收齐，完成配对比较、文件身份与历史链核验。')+'**','',
        '## 方法与数据资格','',
        'official 为原官方冻结权重；trained3000 为既有混合微调权重，不能改称严格两阶段模型。A0 无历史，A1 为过去四张真实 GT 的 oracle 参考，A2 为过去四张原始输入，A3 为过去四张本方法量化预测。MoE B1/B2/B3 均为官方基座加原 final1500 适配器，无历史。所有模型本轮均冻结，无训练。','',
        '三场景为 scene-0018、scene-0103、scene-0637；未命中已审计本地模型训练/开发 log，但历史测试查看保留，官方预训练接触未知。30k 与 5k 是连续集合的重建版本，30k 不直接重命名为六档主实验 production。none 为未编辑，multi 为多对象配置；资产可见性仍由 mask 判定。','',
        '每方法生成 2,780 帧，四条件各 695 帧；共同评分排除每序列前四帧，保留 2,732 帧。历史只在同一源序列、同相机、同场景内使用，顺序最近到更早，严格早于当前。A3 使用自身已保存的 512×288 PNG，无未来帧。','',
        '## 同成员分数','',
        '| 条件 | 方法 | FID↓ | 资产 DINO 对 GT↓ | LPIPS 场景等权↓ | FVD↓ |','|---|---|---:|---:|---:|---:|']
    def fmt(v):return '缺失/未计算' if v is None else f'{v:.6f}'
    for group in sorted(summaries[methods[0]]):
        for method in methods:
            g=summaries[method][group]['metrics'];text.append('| '+' | '.join([group,method,*[fmt(g.get(k)) for k in ('fid','dino_gt','lpips_scene_equal','fvd')]])+' |')
    text += ['', '整图 FID 为集合距离；资产 DINO 有效数见 scores.csv，none 无资产值不填零。LPIPS 主列为场景等权均值，记录加权值独立保存在 JSON/CSV。FVD 每条件采用相同 36 个不重叠 16 帧片段、400 维 I3D 特征，仅覆盖固定 576 帧。样本数较小的 FID/FVD 值对集合组成敏感。', '',
        '## 配对差值','',
        '下面差值为候选减对照，FID、DINO 对 GT、LPIPS、FVD 的负值表示改善。各方法使用同一批 1,000 次场景抽样，保留原场景帧权重；不以独立误差条相减代替配对区间。DINO 对输入仅表示改动幅度，其差值另存完整结果。', '',
        '| 条件 | 候选 − 对照 | 指标 | 差值 | 95% 配对区间 |','|---|---|---|---:|---|']
    for p in paired:
        if p['metric'] in ('dino_input','dino_common_gt','lpips_record'):continue
        lo,hi=p['ci95'];text.append(f"| {p['group']} | {p['candidate']} − {p['reference']} | {p['metric']} | {p['candidate_minus_reference']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    text += ['', '这些区间为三场景小样本探索性区间，没有多重比较校正。历史 GT 方法是参考上界；不同训练数据、预算、训练分辨率和损失仍是模型间混杂因素，不能单凭当前差异归因为架构或历史机制。表格中的测试分数没有用于重新挑时间步或检查点。', '',
        '## 复核依据','',
        '- `comparison.json`：全部精度分数与配对差值。',
        '- `scores.csv`、`paired_differences.csv`：长表。',
        '- `integrity.json`：来源哈希、逐文件核验数量、完整历史链核验、全部配对抽样一致性。',
        '- 各方法目录：逐帧事件、预测 PNG、评分清单、模型卡、核心与扩展评分。','',
        '【终端执行】从仓库根目录复核此报告：','',
        '```bash','DH_EVAL_GPU=4 bash run_eval.sh --score -m harmonizer_eval.shared_comparison --family '+a.family+(' --core-only' if a.core_only else ''),'```','',
        '成功标志为 `SHARED_COMPARISON_COMPLETE`。入口会重新核对全部绑定预测文件，因此需要读取数 GB 文件；已有计算分数不会被修改。','']
    (reportdir/'基准结果报告.md').write_text('\n'.join(text))
    remember(root/'protocol.json');remember(root/'records.jsonl')
    save_json(reportdir/'integrity.json',{'status':'passed','scope':'core_only' if a.core_only else 'core_and_extensions',
        'checked_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'sources':source_identities,'methods':methods,'verified_unique_image_files':len(file_identities),
        'predictions_per_method':2780,'scoring_records_per_method':2732,'actual_dit_events_per_method':2780,
        'history_chains_verified':True,'paired_bootstrap_draws_verified':True,'reports':{p.name:sha(p) for p in reportdir.iterdir() if p.is_file() and p.name!='integrity.json'}})
    print('SHARED_COMPARISON_COMPLETE',a.family,'core_only' if a.core_only else 'all_metrics',reportdir,flush=True)


if __name__=='__main__':main()
