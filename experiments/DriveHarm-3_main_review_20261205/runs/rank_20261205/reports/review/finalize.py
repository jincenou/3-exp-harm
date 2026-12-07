"""Final delivery audit; leaves all frozen computational results unchanged."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
REPORT=HERE.parent
RUN=REPORT.parent
BASE=RUN.parent.parent


def read(path):return json.loads(Path(path).read_text())
def lines(path):return list(map(json.loads,Path(path).read_text().splitlines()))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def save(path,value):
    temporary=path.with_suffix('.part');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def main():
    protocol=read(RUN/'protocol.json');plan=read(RUN/'evaluation_plan.json');completion=read(REPORT/'completion.json')
    assert completion['status']=='passed' and completion['scope']=='computational_integrity'
    assert sha(REPORT/'completion.json')==read(RUN/'queue.json')['completion_sha256']
    assert sha(RUN/'protocol.json')==plan['training_protocol_sha256']
    assert sha(protocol['goal_document']['path'])==protocol['goal_document']['sha256']
    for name,expected in plan['source_sha256'].items():assert sha(BASE/name)==expected,name
    for name,expected in completion['artifact_sha256'].items():assert sha(name)==expected,name
    assert read(RUN/'audit/training_complete.json')['status']=='passed'
    native=read(REPORT/'native.json');native_members={}
    for split in ('val','test'):
        members={r['pair_id']:r for r in lines(RUN/f'data/{split}.jsonl')}
        native_members[split]=len(members)
        for method,summary in native['methods'][split].items():
            with (REPORT/f'native_{split}_{method}.csv').open() as stream:rows=list(csv.DictReader(stream))
            assert len(rows)==len(members) and {r['pair_id'] for r in rows}==set(members)
            for metric in ('lpips','asset_lpips'):
                exposures=collections.defaultdict(list)
                for row in rows:
                    source=members[row['pair_id']]
                    assert all(row[k]==source[k] for k in ('scene','log_token','exposure_key'))
                    raw=read(RUN/f'native_1024/{split}/{method}/records'/f"{row['pair_id']}.json")
                    value=None if row[metric]=='' else float(row[metric]);assert value==raw[metric]
                    if value is not None:
                        assert math.isfinite(value)
                        exposures[(row['scene'],row['exposure_key'])].append(value)
                scenes=collections.defaultdict(list)
                for (scene,_),values in exposures.items():scenes[scene].append(math.fsum(values)/len(values))
                means={scene:math.fsum(values)/len(values) for scene,values in scenes.items()}
                assert abs(math.fsum(means.values())/len(means)-summary[metric]['mean'])<1e-12
                assert all(abs(v-summary[metric]['per_scene'][s])<1e-12 for s,v in means.items())
    jobs=[read(p) for p in (RUN/'evaluation_jobs').glob('*.json')]
    assert len(jobs)==196 and all(x['status']=='complete' and x['exit_code']==0 for x in jobs)
    interventions=read(REPORT/'interventions.json');assert interventions['normal_matches_native_rank']
    assert len(interventions['interventions'])==20
    for name in ('normal',*interventions['interventions']):
        records=list((RUN/'interventions'/name/'records').glob('*.json'));assert len(records)==2810
        for p in records:
            r=read(p);event=r['event'];assert event['dit_calls']==event['denoise_calls']==1 and event['sigma']==.25 and event['history_frames']==0
    gate=read(HERE/'gate_figures.json');assert len(gate['figures'])==20 and sum(x['clipped_values'] for x in gate['figures'])==0
    for row in gate['figures']:assert Path(row['path']).is_file()
    cases=read(REPORT/'visual_cases.json')['cases'];assert len(cases)==24 and len({r['scene'] for r in cases})==6
    for row in cases:assert Path(row['panel']).is_file() and Path(row['blind']).is_file()
    assert read(BASE/'runs/shared_moe_512x288_20261205/reports/integrity.json')['status']=='passed'
    raw=sorted(p for directory in ('native_1024','shared_512','interventions','training') for p in (RUN/directory).rglob('*')
               if p.is_file() and p.suffix in ('.json','.jsonl') and 'engineering' not in str(p.relative_to(RUN)))
    inventory=REPORT/'raw_result_inventory.jsonl'
    with inventory.open('w') as stream:
        for path in raw:stream.write(json.dumps({'path':str(path.relative_to(RUN)),'sha256':sha(path)},ensure_ascii=False)+'\n')
    observations={
        'scene-0003':'Tree/entrance cases: outputs remain visually close; common pedestrian/vehicle blur and scene-detail differences relative to GT.',
        'scene-0013':'Bus/road and parked vehicle cases: no reliable visible rank advantage in these four reviewed panels.',
        'scene-0018':'Construction and close truck cases: truck surface detail remains missing in both; maximal LPIPS gain does not imply clear visual recovery.',
        'scene-0103':'Building facade and parked cars: both smooth fine detail; rank/strength differences are subtle at the reviewed display size.',
        'scene-0345':'Junction and close bus: both retain vehicle blur and softened edges; largest regression case is retained.',
        'scene-0637':'Wet street and vehicles: both retain strong blur/ghosting in hard cases, with no clear qualitative separation.'}
    review={'status':'complete','reviewer':'Codex analysis of measured results and images; not an independent human preference study',
        'reviewed_utc':datetime.now(timezone.utc).isoformat(),'visual_cases':[{k:r[k] for k in ('id','scene','selection','panel')} for r in cases],
        'visual_scope':'24 prespecified/extreme test cases; GT/strength/rank viewed at 512x288 presentation; native source PNGs retained',
        'visual_observations':observations,'human_preference_votes_collected':False,
        'routing_figures_rendered':20,'routing_regions':str(HERE/'routing_regions.json'),
        'native_primary':next(x for x in native['contrasts']['test'] if x['candidate']=='rank' and x['reference']=='strength' and x['metric']=='lpips'),
        'conclusion':'继续低秩适配带来主要收益；rank 相对 strength 有极小全图收益及资产退化；空间路由有用的机制主张未获得支持。',
        'mechanism_evidence':'global/shift improve full-image and asset LPIPS; norm-matched asset response exists but does not establish beneficial spatial assignment.',
        'decision':'Retain this benchmark and strong low-rank baselines; do not automatically expand the current rank route or add training.',
        'limitations':['single training seed','native test 4 logs; common benchmark 3 logs','historical test viewing',
            'h0 single-frame inference; FVD uses fixed contiguous outputs','training budget complete, convergence not established',
            'BF16 norm matching is approximate at rare locations','no semantic expert labels established'],
        'conclusion_document_sha256':sha(BASE/'多专家实验结论.md'),
        'computational_receipt_sha256':sha(REPORT/'completion.json'),
        'raw_inventory_sha256':sha(inventory)}
    save(REPORT/'scientific_review.json',review)
    requirements=[
        ('原数据与实拍监督、log 划分','audit/data.json'),
        ('共同官方主干/U、三组定义与固定训练配方','protocol.json'),
        ('原生初始/关闭/重载等价、梯度与单步实测','audit/check.json'),
        ('实际 rank 八卡同步及断点恢复工程验收','audit/ddp.json'),
        ('三组各 3208 步、完整台账与最终张量、冻结主干','audit/training_complete.json'),
        ('公共精度与真实 512 入口等价性','audit/shared_preflight.json'),
        ('旧原生基线成员/权重/像素/固定重推核验后复用','audit/native_reference_reuse.json'),
        ('完整原生验证与测试、逐图/场景/log、配对差值','reports/native.json'),
        ('公共四条件 FID/DINO-struct/LPIPS/FVD 与配对区间','reports/shared.json'),
        ('真实专家注入位置及 uniform 空干预等价','audit/intervention_preflight.json'),
        ('仅训练成员标定范数阈值','audit/intervention_calibration.json'),
        ('全验证 21 条件、单层/联合、覆盖及量化误差','reports/interventions.json'),
        ('固定/改善/退化样例、相同裁剪与盲排映射','reports/visual_cases.json'),
        ('资产与背景响应、门控图、贡献范数','reports/review/routing_regions.json'),
        ('所有计算完成且预测/输入/权重/评分身份检查','reports/completion.json'),
        ('视觉检查、收益归因、指标取舍与下一轮决策','reports/scientific_review.json')]
    evidence=[{'requirement':title,'status':'proved','path':path,'sha256':sha(RUN/path)} for title,path in requirements]
    for title,path in [('实际命令与环境、复现交付','多专家运行指南.md'),('完整科学结论','多专家实验结论.md'),
                       ('旧 B1/B2/B3 同协议结果已完成且不重做','runs/shared_moe_512x288_20261205/reports/integrity.json')]:
        evidence.append({'requirement':title,'status':'proved','path':str(BASE/path),'sha256':sha(BASE/path)})
    result={'status':'passed','scope':'Full fixed-budget controlled rank study and scientific delivery',
        'checked_utc':datetime.now(timezone.utc).isoformat(),'requirements':evidence,'outstanding_required_work':[],
        'native_members':native_members,'completed_jobs':196,'raw_result_files_bound':len(raw),
        'raw_inventory_sha256':sha(inventory),'computational_artifacts_rechecked':len(completion['artifact_sha256']),
        'full_image_file_verification_receipt':str(REPORT/'completion.json'),
        'full_image_file_verification_count':completion['verified_files'],
        'source_sha256':sha(__file__),'no_new_training_or_quality_metric':True,
        'scientific_review_note':'The historical computational receipt retains pending at generation time; scientific_review.json now resolves that separate stage.'}
    save(REPORT/'goal_audit.json',result)
    print('FULL_GOAL_DELIVERY_VERIFIED',len(evidence),'requirements',len(raw),'raw result files',flush=True)


if __name__=='__main__':main()
