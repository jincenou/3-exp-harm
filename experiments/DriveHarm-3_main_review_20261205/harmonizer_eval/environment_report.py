"""Audit frozen environment results and render a reproducible scientific report."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT, GRID, read_json, save_json, lines, sha
from .environment_policy_eval import VERSION, OUT, POLICIES, JOBS, contract, timestep
from .statistics import scene_weights, interval, select

NAMES = {'global': '统一固定', 'quality': '仅按质量', 'class': '仅按环境', 'quality_class': '质量与环境'}
CLASSES = {'day_ordinary': '日间常规', 'day_rain_wet': '日间雨湿', 'night': '夜间'}


def main():
    identity = contract()
    selection = read_json(OUT / 'selection_lock.json')
    selection_hash = sha(OUT / 'selection_lock.json')
    assert selection['analysis_identity'] == identity and selection['test_reselection'] is False
    completion = read_json(OUT / 'points_complete.json')
    assert completion['analysis_identity'] == identity and completion['selection_sha256'] == selection_hash
    for name, expected in completion['artifacts'].items():
        assert sha(OUT / name) == expected
    parity = read_json(VERSION / 'engineering/policy_parity.json')
    assert parity['status'] == 'passed'
    for name, expected in parity['sources'].items():
        assert sha(ROOT / 'harmonizer_eval' / name) == expected
    rows = lines(VERSION / 'main_feature_bindings.jsonl')
    exposures = lines(VERSION / 'memberships.jsonl')
    log_splits = read_json(VERSION / 'log_splits.json')
    assert len(rows) == len({r['id'] for r in rows}) == 48700
    assert len(exposures) == len({r['exposure_token'] for r in exposures}) == 19752
    by_token = {r['exposure_token']: r for r in exposures}
    by_log = {r['log_token']: r for r in log_splits}
    assert len(by_log) == len(log_splits) == 25
    for r in [*exposures, *rows]:
        assert r['split'] == by_log[r['log_token']]['split']
        assert r['class_id'] == by_log[r['log_token']]['class_id']
        assert r['class_id'] in CLASSES
        if r['class_id'] == 'night':
            assert r['split'] == 'descriptive'
    for r in rows:
        assert all(r[k] == by_token[r['exposure_token']][k] for k in ('scene','log_token','class_id','split','camera','timestamp_us'))
    points = read_json(OUT / 'test_policies.json')['jobs']
    tables = read_json(OUT / 'test_curves_descriptive.json')['groups']
    night = read_json(OUT / 'night_descriptive_curves.json')['groups']
    coverage = read_json(VERSION / 'coverage.json')
    # Re-evaluate the choice rule on the frozen validation tables only.
    for ex, record in selection['experiments'].items():
        v = record['validation_curves']; c = record['choices']
        assert c['global'] == select(np.mean([v['all'][q]['fid'][1:] for q in ('production','5k')], axis=0))
        for q in ('production','5k'):
            assert c['quality'][q] == select(v['all'][q]['fid'][1:])
        for cls in CLASSES:
            if record['class_eligible'][cls]:
                assert c['class'][cls] == select(np.mean([v[cls][q]['fid'][1:] for q in ('production','5k')], axis=0))
                for q in ('production','5k'):
                    assert c['quality_class'][q][cls] == select(v[cls][q]['fid'][1:])
            else:
                assert c['class'][cls] == c['global']
                assert all(c['quality_class'][q][cls] == c['global'] for q in ('production','5k'))
    boots = {}
    bootstrap_evidence = {}
    for j, job in enumerate(JOBS):
        ex = 'B' if job == 'A_on_B_test' else job.removesuffix('_test')
        source = 'A' if job in ('A_on_B_test','next50_test') else ex
        choice = selection['experiments'][source]['choices']
        for subset, result in points[job].items():
            rs = [r for r in rows if r['experiment'] == ex and r['split'] == 'test' and
                  (subset == 'primary' or r['location'] == 'boston-seaport')]
            computed_gains = []
            for q, entry in result['qualities'].items():
                qr = [r for r in rs if r['quality'] == q]
                assert len(qr) == result['n_per_quality']
                for policy in POLICIES:
                    counts = Counter(str(timestep(choice, policy, q, r['class_id'])) for r in qr)
                    assert entry['selected_timestep_counts'][policy] == {str(t): counts[str(t)] for t in GRID}
                f = np.asarray(entry['fid']); gains = f[0] - f
                np.testing.assert_allclose(gains, entry['gain_vs_global'], atol=1e-12)
                computed_gains.append(gains)
                if subset == 'primary':
                    ref = tables[ex]['all'][q]['fid']
                    for i, policy in enumerate(('global','quality')):
                        t = timestep(choice, policy, q, 'day_ordinary')
                        np.testing.assert_allclose(f[i], ref[1+list(GRID).index(t)], atol=3e-5, rtol=0)
                assert entry['dino_valid_n'] <= len(qr)
                if not entry['dino_valid_n']:
                    assert entry['dino'] is None
            np.testing.assert_allclose(np.mean(computed_gains,axis=0), result['equal_quality_mean_gain'], atol=1e-12)
        for unit in ('scene','log'):
            path = OUT / 'bootstrap' / f'{job}_{unit}.json'
            b = read_json(path); raw_path = path.with_suffix('.npz')
            assert b['sha256'] == sha(raw_path)
            assert b['analysis_identity'] == identity and b['selection_sha256'] == selection_hash
            assert b['repeats'] == 1000 and b['policies'] == list(POLICIES)
            with np.load(raw_path, allow_pickle=False) as raw:
                assert raw['policies'].tolist() == list(POLICIES)
                assert raw['qualities'].tolist() == b['qualities']
                draws = scene_weights(b['unit_count'], 5000+2*j+(unit=='log'))
                np.testing.assert_array_equal(raw['draws'], draws)
                f = raw['fids']; gains = f[:,:,:1]-f
                assert f.shape == (1000,len(b['qualities']),4) and np.isfinite(f).all()
                np.testing.assert_allclose(interval(f), b['fid_ci'], atol=1e-12)
                np.testing.assert_allclose(interval(gains), b['gain_vs_global_ci'], atol=1e-12)
                np.testing.assert_allclose(interval(gains.mean(1)), b['equal_quality_mean_gain_ci'], atol=1e-12)
                np.testing.assert_array_equal(np.isfinite(raw['dino'][:,:,:,0]).sum(0), b['dino_valid_repeats'])
                for metric in ('dino','dino_common'):
                    values = raw[metric]
                    expected = np.asarray(b[metric+'_ci'], dtype=float)
                    if np.isfinite(values).any():
                        actual = np.nanpercentile(values,[2.5,97.5],axis=0)
                        np.testing.assert_allclose(actual,expected,atol=1e-12,equal_nan=True)
                    else:
                        assert np.isnan(expected).all()
            boots[job,unit] = b
            bootstrap_evidence[path.stem] = {'receipt_sha256':sha(path),'arrays_sha256':sha(raw_path),'repeats':1000}
    reports = VERSION / 'reports'; figures = reports / 'figures'
    figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig, name):
        fig.tight_layout(pad=1.6)
        fig.savefig(figures/(name+'.png'),dpi=170,bbox_inches='tight')
        fig.savefig(figures/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    # All plots use already frozen choices; no post-hoc category or split changes.
    colors = {'production':'#2166ac','5k':'#b2182b'}
    english = {'day_ordinary':'Ordinary daytime','day_rain_wet':'Rain/wet daytime'}
    for split in ('val','test'):
        fig,axes = plt.subplots(2,2,figsize=(12,8))
        for i,ex in enumerate(('A','B')):
            table = selection['experiments'][ex]['validation_curves'] if split=='val' else tables[ex]
            for j,cls in enumerate(english):
                ax=axes[i,j]
                for q in colors:
                    data=table[cls][q]
                    ax.plot(GRID,data['fid'][1:],'o-',color=colors[q],label=q)
                ax.set_title(f'{ex} / {english[cls]} / {split}')
                ax.set_xlabel('Timestep');ax.set_ylabel('Full-image FID (lower is better)')
                ax.set_xticks(GRID);ax.grid(alpha=.2);ax.legend()
        save(fig,'environment_curves_'+split)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,ex in zip(axes,('A','B')):
        for q in colors:ax.plot(GRID,night[ex][q]['fid'][1:],'o-',label=q,color=colors[q])
        ax.set_title(f'{ex} / Night: one scene, one log only');ax.set_xlabel('Timestep');ax.set_ylabel('Full-image FID')
        ax.set_xticks(GRID);ax.grid(alpha=.2);ax.legend()
    save(fig,'night_descriptive')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,job in zip(axes,JOBS[:3]):
        for i,unit in enumerate(('scene','log')):
            ci=np.asarray(boots[job,unit]['equal_quality_mean_gain_ci'])[:,1:]
            values=np.asarray(points[job]['primary']['equal_quality_mean_gain'])[1:]
            y=np.arange(3)+(i-.5)*.16
            ax.hlines(y,ci[0],ci[1],color=['#2166ac','#b2182b'][i],label=unit+' bootstrap')
            ax.scatter(values,y,color=['#2166ac','#b2182b'][i],s=25)
        ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(3),['Quality','Environment','Quality + environment'])
        ax.set_ylim(-.35,2.65)
        ax.set_title(job);ax.set_xlabel('FID gain vs global (positive is better)');ax.legend(fontsize=8,loc='upper left')
    save(fig,'fixed_policy_gains')
    with (reports/'policy_scores.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['job','subset','quality','policy','fid','gain_vs_global','dino_gt','dino_input','valid_assets'])
        for job,subsets in points.items():
            for subset,result in subsets.items():
                for q,v in result['qualities'].items():
                    for i,policy in enumerate(POLICIES):
                        ds=v['dino'][i] if v['dino'] else ['','']
                        writer.writerow([job,subset,q,policy,v['fid'][i],v['gain_vs_global'][i],*ds,v['dino_valid_n']])
    text=['# 三类环境与时间步偏好：正式结果报告','',
          '本报告使用官方冻结权重、512×288、无历史、每图每档一次去噪；复用已完成六档主实验的原始特征。分类与独立 log 划分在本分支选步前冻结。', '',
          '## 结果与含义','',
          '未编辑重建 A 中，仅按质量选步的平均 FID 收益为 **0.16375**，场景重采样 95% 区间为 **[0.09187, 0.37166]**，log 重采样为 **[0.08572, 0.36171]**。这支持当前探索性划分内的小幅改善；回插 B 上该策略收益为 **−0.05610**，两个区间均跨零，未稳定复现。', '',
          '仅按环境选步、按质量与环境共同选步，在 A 测试上的平均收益分别为 **−0.39090、−0.16355**，区间均跨零。把 A 学到的环境策略直接用于 B，收益分别为 **−0.47894、−0.39223**，场景与 log 区间均低于零。因此，目前数据不支持天气/光照分类能提供额外稳定选步收益。', '',
          '这些结论针对冻结的候选规则：按每类验证 FID 选择档位，再对测试集实际混合输出计算集合 FID。分组 FID 的局部最优组合不保证整体混合集合 FID 最优。本轮没有在测试分数上重新搜索组合。', '',
          '## 分类、来源和划分','',
          '| 类别 | 物理曝光 | 场景 | log | 用法 |','|---|---:|---:|---:|---|']
    for cls,name in CLASSES.items():
        v=coverage['dataset_classes'][cls]
        text.append(f"| {name} | {v['exposures']} | {v['scenes']} | {v['logs']} | {'仅描述性分析' if cls=='night' else '验证选步、固定测试复核'} |")
    text += ['', '日间常规合并晴、多云和阴天，判定基于固定实拍视图中的可见环境；日间雨湿包括可见雨滴、雨湿反射，不细分雨强或雨后。夜雨优先归入夜间，避免重复归类。未知仅作资格状态。五个日间雨湿场景均来自 Boston；唯一夜间场景来自 Holland Village 且伴随雨湿。', '',
             '合计 51 场景、25 个 log、19,752 个物理曝光。开发/验证/测试/描述性角色分别为 **6/9/9/1 个 log**，同 log 的所有相机、质量和编辑变体同集合。A 每质量验证/测试为 6,505/4,850 条；B 为 2,780/1,792 条。测试的日间雨湿只有 2 个独立 log。', '',
             '本分支与主实验分别冻结划分，不修改主实验成员。主实验逐场景分数及被废弃的道路分组曾经被查看，因此这是探索性补充，不能把重新划分解释为全新盲测。标签来源为助手查看全部 51 场景、204 个固定实拍视图及官方元数据，没有独立人工双人复核。', '',
             '## 验证集冻结选步','', '| 实验 | 策略 | production 常规/雨湿 | 5k 常规/雨湿 |','|---|---|---|---|']
    for ex,entry in selection['experiments'].items():
        for policy in POLICIES:
            cells=[' / '.join(str(timestep(entry['choices'],policy,q,c)) for c in ('day_ordinary','day_rain_wet')) for q in colors]
            text.append('| '+' | '.join([ex,NAMES[policy],*cells])+' |')
    text += ['', '夜间没有独立验证与测试 log，不学习夜间专属档位；冻结回退为统一验证档 250，质量策略仍按质量执行。', '',
             '![验证曲线](figures/environment_curves_val.png)', '', '![测试描述曲线](figures/environment_curves_test.png)', '',
             '## 固定策略测试收益','',
             '收益为统一策略 FID 减去候选策略 FID，正值表示改善；production 与 5k 等权平均。每个 FID 都基于该策略实际选择的特征集合重新计算，未平均各类别 FID。区间是 1,000 次配对场景或 log 重采样的 2.5/97.5 分位数，没有多重比较校正。', '',
             '| 测试任务 | 策略 | 平均 FID 收益 | 95% 场景区间 | 95% log 区间 |','|---|---|---:|---|---|']
    for job in JOBS:
        v=points[job]['primary']['equal_quality_mean_gain']
        for i,policy in enumerate(POLICIES[1:],1):
            cis=[]
            for unit in ('scene','log'):
                ci=boots[job,unit]['equal_quality_mean_gain_ci'];cis.append(f'[{ci[0][i]:.5f}, {ci[1][i]:.5f}]')
            text.append('| '+' | '.join([job,NAMES[policy],f'{v[i]:.5f}',*cis])+' |')
    text += ['', 'A 为未编辑重建，B 为回插；A_on_B_test 是把 A 的验证策略固定用于 B，next50_test 是旧 Next50 来源的补充测试。它只有 production、5 场景、2 个 log，且与主集合存在采集 log 重叠；仅表示来源迁移观察，不视为独立外部泛化。该子集均属日间常规，三种自适应策略恰好都选 300，因此相同收益不代表三种机制各自有效。', '',
             '![固定策略收益](figures/fixed_policy_gains.png)', '',
             '## 逐质量分数与资产距离','',
             'DINO-struct 依次对同曝光实拍 GT 和未修复输入计算；后者表示改动幅度。A 没有有效编辑资产框，登记缺失，不填零。B 测试每质量 1,792 条记录中共同有效资产为 1,791 条。共同 ROI 数值与区间保存在原始 JSON/NPZ 中。', '',
             '| 任务 | 质量 | 策略 | FID↓ | DINO 对 GT↓ | DINO 对输入 |','|---|---|---|---:|---:|---:|']
    for job in JOBS:
        for q,v in points[job]['primary']['qualities'].items():
            for i,policy in enumerate(POLICIES):
                ds=[f'{x:.6f}' for x in v['dino'][i]] if v['dino'] else ['缺失','缺失']
                text.append('| '+' | '.join([job,q,NAMES[policy],f"{v['fid'][i]:.5f}",*ds])+' |')
    text += ['', '## Boston 固定策略敏感性','',
             '为检查雨湿与城市来源的混杂，使用同一验证锁，对 Boston 测试子集单独评分，没有重新选择档位。这里只报告点估计，区间没有额外重采样。', '',
             '| 测试任务 | 仅按质量收益 | 仅按环境收益 | 质量与环境收益 |','|---|---:|---:|---:|']
    for job in JOBS:
        if 'boston_fixed_policy_sensitivity' in points[job]:
            v=points[job]['boston_fixed_policy_sensitivity']['equal_quality_mean_gain']
            text.append('| '+' | '.join([job,*[f'{x:.5f}' for x in v[1:]]])+' |')
    text += ['', '在 Boston 子集中，环境策略的点估计仍未优于统一策略。此分析减少城市来源差异，但无法仅凭五个雨湿场景分离天气的因果影响。', '',
             '## 夜间：单 log 描述','',
             '| 任务 | 质量 | N | 输入 FID | 六档描述性最低档 | 最低 FID |','|---|---|---:|---:|---:|---:|']
    for ex,qs in night.items():
        for q,v in qs.items():
            text.append(f"| {ex} | {q} | {v['n']} | {v['fid'][0]:.5f} | {v['minimum_timestep_descriptive']} | {min(v['fid'][1:]):.5f} |")
    text += ['', '![夜间描述曲线](figures/night_descriptive.png)', '',
             '夜间 A 的两种质量最低点均为 250；B 的 production/5k 分别为 300/350。这是一个夜雨 log 内的描述，不是通过验证选择的夜间泛化结果。未来至少需要额外独立夜间采集 log 分配到开发、验证和测试，再冻结新的数据版本；不拆分当前 log 充数。', '',
             '## 复现与验收','',
             '以下命令从仓库根目录执行。【终端执行】仅核验并重新生成报告，不重新推理或选步：','',
             '```bash','DH_EVAL_GPU=4 bash run_eval.sh -m harmonizer_eval.environment_report','```','',
             '成功标志为 `ENVIRONMENT_REPORT_AND_NUMERICAL_AUDIT_COMPLETE`。协议、验证锁、各组数组哈希、1,000 次抽样权重、区间、成员唯一性和 log 隔离均由入口核验。最终交付还包含人工式图表检查记录。', '',
             '- `../protocol.json`、`../labels.json`、`../log_splits.json`：分类、证据、独立划分。',
             '- `../analysis/selection_lock.json`：验证选择锁。',
             '- `../analysis/test_policies.json`、`test_curves_descriptive.json`、`night_descriptive_curves.json`：完整精度结果。',
             '- `../analysis/bootstrap/`：八组配对数组、区间和哈希。',
             '- `policy_scores.csv`：便于团队复算的长表。',
             '- `../audit/result_integrity.json`：数值及来源核验。',
             '- 根目录 `nuScenes场景分类文献调研与实验分类方案_20261205.md`：原始分类依据及文献。','']
    report=reports/'环境分类实验结果报告.md';report.write_text('\n'.join(text))
    audit=VERSION/'audit';audit.mkdir(exist_ok=True)
    sources={str(p.relative_to(VERSION)):sha(p) for p in [VERSION/'protocol.json',OUT/'selection_lock.json',OUT/'points_complete.json',OUT/'analysis_contract.json',VERSION/'engineering/policy_parity.json']}
    artifacts={str(p.relative_to(VERSION)):sha(p) for p in reports.rglob('*') if p.is_file()}
    save_json(audit/'result_integrity.json',{'status':'passed','checked_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Frozen sources, whole-log roles, validation choice reconstruction, routing counts, fixed/global score consistency, all 8000 bootstrap draws and intervals, generated report artifacts',
        'protocol_sha256':sha(VERSION/'protocol.json'),'report_code_sha256':sha(__file__),
        'exposures':19752,'records':48700,'unique_logs':25,'log_roles':dict(Counter(r['split'] for r in log_splits)),
        'sources':sources,'bootstrap':bootstrap_evidence,'artifacts':artifacts,'visual_review':'pending'})
    print('ENVIRONMENT_REPORT_AND_NUMERICAL_AUDIT_COMPLETE',report,flush=True)


if __name__=='__main__':
    main()
