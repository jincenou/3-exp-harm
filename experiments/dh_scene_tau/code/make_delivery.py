"""Build the concise Chinese readout and a portable, source-backed review ZIP."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    report = json.loads((ROOT / 'reports/summary.json').read_text())
    verification = json.loads((ROOT / 'audit/real_results_verification.json').read_text())
    assert verification['status'] == 'passed' and verification['report_sha256'] == sha(ROOT / 'reports/summary.json')
    visuals = json.loads((ROOT / 'review/selected/receipt.json').read_text())
    assert visuals['status'] == 'complete' and len(visuals['panels']) == 4
    lookup = {(s['experiment'], s['version'], s['category']): s for s in report['summaries']}
    main_groups = [('A', 'production'), ('A', '5k'), ('B', 'production'), ('B', '5k'), ('next50', 'production')]
    selected = [('A', 'production', 'rain'), ('A', '5k', 'rain'),
                ('B', 'production', 'rain'), ('B', '5k', 'rain'),
                ('next50', 'production', 'intersection'), ('B', 'production', 'night'), ('B', '5k', 'night')]
    rows = []
    for key in selected:
        s = lookup[key]
        cv = s['cross_validation']['eligible_tag_scenes_only']
        gain = f"{cv['tag_gain_vs_global']['absolute']:+.6f} / {100 * cv['tag_gain_vs_global']['relative']:+.2f}%" if cv else '不能估计：仅 1 个 log'
        rows.append(f"| {key[0]} {key[1]} | {s['category_zh']} | {s['n_scenes']} / {s['n_logs']} | {s['best_tau']} | {100 * s['gain_vs250']['relative']:.2f}% | {gain} |")
    result_table = '\n'.join(rows)
    curves = []
    oracles = []
    for exp, version in main_groups:
        s = lookup[(exp, version, 'all')]
        curves.append(f'| {exp} {version} | ' + ' | '.join(f"{s['curves'][str(t)]['lpips']:.6f}" for t in report['grid']) + ' |')
        base = s['curves']['250']['lpips']
        oracle = s['oracle_posthoc_only']
        oracles.append(f"| {exp} {version} | {100 * (base - oracle['scene_oracle_lpips']) / base:.2f}% | {100 * (base - oracle['per_exposure_oracle_lpips']) / base:.2f}% |")
    teacher = f'''# 不同驾驶场景的 DiffusionHarmonizer 时间步实验汇报

2026-12-03；五档评测和跨采集 log 分析已完成。

**本次要回答的问题：**原版模型固定使用 250，是否掩盖了雨天、夜间、路口等场景的不同需求？同时复核：同一画面从 production 换成较差的 5k 重建后，最佳值是否整体移动。

**数据来自自建 nuScenes 渲染—实拍配对集，三部分分别分析：**

| 数据 | 场景 / 采集 log | 独特相机曝光 | 送入模型的图 | 评分参考 |
|---|---:|---:|---|---|
| A：背景重建 | 34 / 24 | 16,002 | 同曝光的 production、5k 未编辑重建 `target` | 同一张实拍 `gt` |
| B：资产回插 | 同批 34 / 24 | 6,440，含 6,464 条编辑记录 | 同曝光、同编辑配置且两版均有可见回插的 `input` | 同一张实拍 `gt`，另看共同资产/背景区域 |
| Next50 | 17 / 8 | 3,750，含 3,768 条记录 | production，含有/无回插两类 | 对应实拍 `gt` |

A、B 不是两批独立场景，B 的曝光来自 A。合计为 **51 个不同场景、25 个采集 log**。一个 log 指同一次连续采集记录，可包含多个场景；Next50 与首批无相同场景或曝光，但共享 7 个 log。只有 Next50 的 0041/0043 两场景、370 个曝光来自首批以外的 1 个 log。四条长序列没有加入本轮统计。

production 是现有生产重建版本，5k 是另行初始化训练的较低质量版本。A 的未修输入 PSNR 分别为 **26.60 / 22.89 dB**，质量差确实存在；这不是同一次重建训练的两个检查点。这里 `target` 是 A 的待修输入，始终以实拍 `gt` 评分。

**实验方法：**冻结官方同一份权重，history=0，每张图只做一次扩散主干前向，比较 **100、175、250、350、400**。前四档逐记录核验后复用，新增 48,700 次 400 评测，最终共 243,500 条候选评分。所有图统一为 1024×576；主要按 VGG LPIPS 最小选步，同时报告 PSNR、SSIM。没有训练五个模型，也没有训练选择分支。

按官方场景描述提取降雨、夜间、路口、停车、施工、拥堵标签，允许一场景有多个标签；未提夜间不能当作白天。先平均同曝光的编辑变体，再平均场景内曝光，最后场景等权。原 train/val/test 均进入本轮探索性分析；选步验证每次留出一个完整 log，其所有场景均不能参与选择，用其他 log 选全局值、其他同类 log 选类型值，再评价留出的场景。同类至少要有两个其他 log 才可选步。

**结果一：质量变化没有导致总体最佳点明显移动。** A、B 的 production/5k 和 Next50，五组总体最佳值均为 **250**，每次跨 log 的全局选步也均为 250。production→5k 后，A 的 34 场景中 32 个最佳值不变，B 中 26 个不变。A、B 各自总体曲线的最佳点位移、交换最佳值的代价均为 0；不能据此主张“5k 整体需要更大时间步”。

**结果二：按场景类型看，最佳值确实不同，但可迁移收益较小且不一致。** 下表“事后收益”是同组数据上看完结果再挑最低点；“跨 log 收益”是用其他 log 选步后，相对全局选步的 LPIPS 降幅。正数为改善，负数为变差。

| 数据 / 版本 | 类型 | 场景 / log | 事后最佳值 | 事后较 250 降幅 | 跨 log 降幅：绝对值 / 相对值 |
|---|---|---:|---:|---:|---:|
{result_table}

首批路口、停车、施工三组均选 250，按类型选步没有额外收益。Next50 施工组跨 log 反而变差 **1.36%**；首批拥堵组仅 3 个 log，四个实验/版本的跨 log 结果均变差。Next50 停车组仅 2 个 log，留出后不满足同类选步条件。

雨组 B-production 的事后 350 优势未在跨 log 验证中保持；去掉唯一夜雨场景后，事后最佳值回到 250。B-5k 去掉夜雨后仍选 350，但收益降至 **0.21%**。A 全量雨组跨 log 约改善 0.72%–0.77%，限制为与 B 相同曝光后降至 **0.28% / 0.49%**；不能把全量 A、B 的差直接归因于资产回插。

夜雨仅 scene-1081 一个场景、一个 log，属于原训练划分。400 是本次候选上边界，不能认定为连续时间轴的真正最优点，更不能据此建立通用夜间规则。Next50 路口的 4 个 log 中，3 个改善、1 个变差；事后 **3.28%** 的优势，在跨 log 验证中只保留 **0.75%**，没有进行显著性检验。

**同类型内部也有差异。** B-production 的 6 个雨场景分别有 3 个选 250、2 个选 350、1 个选 400；Next50 的 5 个路口场景则是 3 个选 100、1 个选 175、1 个选 350。仅凭“雨天/路口”标签不能确定每个输入的最优值。若允许事后使用 GT 逐曝光选步，五组相对 250 的总提升上限约为 **1.10%–2.34%**；这是理想上限，不是已实现的选择器效果。

**指标与视觉存在取舍。** 雨组 B-5k 从 250 改为 350，LPIPS 从 0.434391 降至 0.432078，但 PSNR 从 21.198 降至 20.954 dB，SSIM 从 0.722775 降至 0.714450。四个预选场景的白底对照显示：较大时间步能减轻部分重建斑块，也会把路面、护栏等细纹理变平；资产与背景的融合仍可能不充分。这些图用于展示具体取舍，不用于估计问题发生率。B 中回插资产本来可能与实拍对象不同，因此资产区域对 GT 的指标不能独立证明资产和谐化成功。

**本轮结论：**存在场景间及同类型内部的时间步偏好差异，整体平均确实会掩盖它们；但现有证据尚不足以证明一个按场景类型判断的分支能带来稳定、明显的总体提升。当前支持的是小幅、依赖数据的潜在收益。后续若继续验证选择分支，应把“超过跨 log 调好的全局 250，同时保留细节”作为目标；先补独立夜雨与路口采集 log，比直接增加分支复杂度更有依据。

服务器原始统计、图表和对照分别位于 `reports/`、`reports/figures/`、`review/selected/`；下载包内分别整理为 `data/`、`charts/`、`comparisons/` 和 `originals/`。逐记录来源/权重/预处理已核验，独立算术复核覆盖全部 243,500 行、153 个场景版本单元和 294 个选步折，结果一致。
'''
    summary = '''# 给老师汇报的简版

这轮我们固定原版 DiffusionHarmonizer 权重，只改变推理时间条件，测试了 100、175、250、350、400 五档，没有训练新模型。

数据分为三部分：首批 34 个驾驶场景的 16,002 个曝光用于未编辑重建对照，比较同画面的 production 和 5k；其中 6,440 个曝光再做资产回插复核。另用 Next50 的 17 个场景、3,750 个曝光检查跨场景差异。输入和模型输出都与同一张实拍 GT 比较，以 LPIPS 为主要选步指标，同时看 PSNR、SSIM。

结果是：五组数据的整体最佳值仍为 250，5k 没有使总体最佳点明显移动。但按场景类型细分后，雨组倾向 350，Next50 路口组倾向 175，唯一夜雨场景在本次范围内倾向 400；同一类型内部也有不同最优值。

更严格地用其他采集 log 选步，再评价留出的 log 后，雨组未编辑重建的 LPIPS 改善约 0.72%–0.77%；回插后的 5k 改善 0.53%，production 则略差 0.04%。Next50 路口的改善从事后挑最优的 3.28% 降到 0.75%。夜雨只有一个 log，不能验证泛化。

因此，目前证明了时间步偏好有差异，但尚未证明场景类型分支能带来稳定且较大的收益。同时，增大时间步可能在降低 LPIPS 的同时磨平细纹理、降低 PSNR/SSIM。后续应补独立场景，并以超过调好的全局 250、兼顾细节保留为验证目标。
'''
    (ROOT / '实验汇报_教师版.md').write_text(teacher)
    (ROOT / '汇报摘要.md').write_text(summary)
    numeric = '# 主表数字补充\n\n以下均按场景等权；LPIPS 越低越好。\n\n| 数据 | 100 | 175 | 250 | 350 | 400 |\n|---|---:|---:|---:|---:|---:|\n' + '\n'.join(curves)
    numeric += '\n\n事后 GT 选步上限，均相对固定 250；B 先平均同曝光编辑变体，再逐曝光选步。\n\n| 数据 | 每场景一个最佳值 | 每曝光一个最佳值 |\n|---|---:|---:|\n' + '\n'.join(oracles) + '\n'
    (ROOT / 'reports/主表数字补充.md').write_text(numeric)
    selected_rows = []
    chosen_keys = set(json.loads((ROOT / 'audit/visual_keys.json').read_text())['keys'])
    for line in (ROOT / 'tables/metrics.jsonl').open():
        r = json.loads(line)
        if r['key'] in chosen_keys:
            selected_rows.append({k: r[k] for k in ('key', 'experiment', 'scene', 'version', 'camera', 'exposure_token', 'tau', 'lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim')})
    assert len(selected_rows) == 50
    with (ROOT / 'review/selected/selected_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0])); writer.writeheader(); writer.writerows(selected_rows)
    payload = {}
    def add(path, destination):
        p = Path(path)
        assert p.is_file() and destination not in payload
        payload[destination] = p
    for name in ('汇报摘要.md', '实验汇报_教师版.md', '实验说明.md'):
        add(ROOT / name, name)
    for p in (ROOT / 'reports/figures').glob('*'):
        if p.suffix in ('.png', '.pdf'):
            add(p, 'charts/' + p.name)
    for p in (ROOT / 'review/selected/panels').glob('*.png'):
        add(p, 'comparisons/' + p.name)
    for p in (ROOT / 'review/selected/receipts').glob('*.json'):
        r = json.loads(p.read_text())
        prefix = f"originals/{r['scene']}/{r['experiment']}_{r['version']}/"
        for role, ref in r['sources'].items():
            add(ref['path'], prefix + role + '.png')
        for t, ref in r['predictions'].items():
            add(ref['path'], prefix + 'tau' + t + '.png')
    for p in (ROOT / 'reports').glob('*.csv'):
        add(p, 'data/' + p.name)
    add(ROOT / 'reports/主表数字补充.md', 'data/主表数字补充.md')
    add(ROOT / 'reports/summary.json', 'data/summary.json')
    add(ROOT / 'review/selected/selected_metrics.csv', 'data/selected_metrics.csv')
    for folder in (ROOT / 'reports/sensitivity').iterdir():
        for name in ('type_summary.csv', 'type_curves.csv', '场景类型时间步分析.md'):
            add(folder / name, 'data/sensitivity/' + folder.name + '/' + name)
    for name in ('protocol.json', 'table_verification.json', 'real_results_verification.json', 'visual_keys.json', 'smoke.json', 'data_design_review.md', 'visual_review.json'):
        add(ROOT / 'audit' / name, 'audit/' + name)
    add(ROOT / 'review/selected/receipt.json', 'provenance/visual_receipt.json')
    add(ROOT / 'reports/figures/receipt.json', 'provenance/figure_receipt.json')
    readme = '''先读“汇报摘要.md”，完整口径见“实验汇报_教师版.md”。

charts：3 张白底统计图，PNG 可直接看，PDF 可放大或插入汇报。
comparisons：仅 4 个场景的白底对照，列为 Input / 100 / 175 / 250 / 350 / 400 / GT。
  scene-0637：明确降雨；scene-1081：唯一夜雨案例。
  scene-0043、scene-0060：两个路口案例；两者均有资产回插。
  前两例各有 A production / A 5k / B production / B 5k 四行。
  A 的 Input 是未编辑重建 target；B 的 Input 是回插图。GT 始终为实拍。
originals：同 4 个场景的 1024×576 评测尺寸单图，按场景/实验/版本整理，可用 macOS 预览放大。
data：全部类型与逐场景曲线、选步折、敏感性结果及所选四例的实际指标。
audit、provenance：冻结协议与核验记录；其中服务器绝对路径是来源说明，不是离线依赖。

总览缩小仅为排版；没有对图像锐化、调色、修复。候选 400 的结果产生前已锁定样例，未按 400 优势挑图。
曲线图的不同面板纵轴尺度不同；散点图负值表示类型选步优于全局，热图的 * 表示多个候选相差不超过 0.001 LPIPS。
全量跨 log 统计属于探索性验证；Next50 不是与首批完全 log 独立的外部测试。

下载 ZIP 后直接解压即可离线阅读，不需要 SSH、网页服务或 Python。
'''
    delivery = ROOT / 'delivery'; delivery.mkdir(exist_ok=True)
    archive = delivery / 'scene_tau_100_400_results_20261203.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr('README.txt', readme)
        hashes = []
        for destination, path in sorted(payload.items()):
            z.write(path, destination)
            hashes.append(f'{sha(path)}  {destination}')
        z.writestr('SHA256SUMS.txt', '\n'.join(hashes) + '\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(payload) + 2
        for destination, path in payload.items():
            assert hashlib.sha256(z.read(destination)).hexdigest() == sha(path)
    receipt = {'status': 'archive_verified', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha(archive),
               'files': len(payload) + 2, 'physical_scenes': 4, 'overview_panels': 4,
               'statistical_figures': 3, 'original_size_images': 70,
               'report_sha256': sha(ROOT / 'reports/summary.json'),
               'verification': 'ZIP CRC and every payload SHA256 matched source; no network/runtime needed to view.'}
    (delivery / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
