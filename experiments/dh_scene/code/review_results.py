"""Build a local comparison page from preselected, genuinely evaluated images.

All fixed visual witnesses are retained. Ranking within this fixed subset is for
inspection only and is never used to select a checkpoint or make quality claims.
"""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    args = parser.parse_args()
    analysis = ROOT / 'reports/analysis' / args.split / 'final'
    summary = read_json(analysis / 'summary.json')
    audit = read_json(analysis / 'audit.json')
    if summary['status'] != 'passed' or audit['status'] != 'passed':
        raise ValueError('Complete verified analysis is required')
    methods = ['B0', 'G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted']
    if not set(methods).issubset(summary['measured_methods']):
        raise ValueError('Missing measured comparison method')
    manifest = ROOT / 'data' / (args.split + '.jsonl')
    if sha(manifest) != summary['manifest_sha256']:
        raise ValueError('Analysis uses a different data manifest')
    rows = {r['pair_id']: r for r in map(json.loads, manifest.read_text().splitlines())}
    metrics = {}
    for method in methods:
        with (analysis / 'per_image' / (method + '.csv')).open(encoding='utf-8-sig') as stream:
            metrics[method] = {r['pair_id']: r for r in csv.DictReader(stream)}
        if set(metrics[method]) != set(rows):
            raise ValueError('Incomplete per-image analysis')
    visual = ROOT / 'visuals' / args.split
    ids = sorted(p.stem for p in (visual / 'routed').glob('*.png'))
    if not ids:
        raise ValueError('No saved visual witnesses')
    output = ROOT / 'reports/review' / args.split
    output.mkdir(parents=True, exist_ok=True)
    examples = []
    for pair_id in ids:
        row = rows[pair_id]
        item = {key: row[key] for key in ('pair_id', 'scene', 'log', 'camera', 'edited')}
        item['group'] = int(metrics['routed'][pair_id]['group'])
        item['lpips_delta'] = float(metrics['routed'][pair_id]['lpips']) - float(metrics['G_continue'][pair_id]['lpips'])
        item['metrics'] = {method: {name: float(metrics[method][pair_id][name]) if metrics[method][pair_id][name] else None
                                    for name in ('lpips', 'psnr', 'ssim', 'asset_lpips')}
                           for method in methods}
        item['images'] = {}
        for method in ['input', 'gt', *methods]:
            path = visual / method / (pair_id + '.png')
            if not path.is_file():
                raise ValueError(f'Missing genuine saved image: {path}')
            item['images'][method] = os.path.relpath(path, output)
        examples.append(item)
    # Balanced witnesses among the fixed pre-metric set; keep all in the page.
    ordered = sorted(examples, key=lambda item: item['lpips_delta'])
    picks = []
    for direction, candidates in [('improvement', ordered), ('regression', ordered[::-1])]:
        seen_scenes = set()
        for item in candidates:
            if item['scene'] in seen_scenes:
                continue
            if (direction == 'improvement') != (item['lpips_delta'] < 0):
                continue
            picks.append(dict(pair_id=item['pair_id'], inspection_reason=direction,
                              scene=item['scene'], group=item['group'], lpips_delta=item['lpips_delta']))
            seen_scenes.add(item['scene'])
            if len(seen_scenes) == 4:
                break
    receipt = dict(status='passed', split=args.split, fixed_examples=len(examples),
                   note='All saved examples were selected before metrics. Inspection highlights rank only this subset, not the full evaluation set.',
                   summary_sha256=sha(analysis / 'summary.json'), audit_sha256=sha(analysis / 'audit.json'),
                   methods=methods, inspection=picks, examples=examples)
    (output / 'cases.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    cards = []
    names = {'input': '输入', 'gt': '目标', 'B0': '原版', 'G_continue': '统一 LoRA', 'E0': '专家 A',
             'E1': '专家 B', 'mean': '固定平均', 'routed': '条件选择', 'permuted': '置换选择'}
    for item in examples:
        figures = []
        for method, path in item['images'].items():
            score = '' if method in ('input', 'gt') else f" · LPIPS {item['metrics'][method]['lpips']:.5f}"
            figures.append(f'<figure><figcaption>{names[method]}{score}</figcaption><a href="{html.escape(path)}"><img loading="lazy" src="{html.escape(path)}"></a></figure>')
        label = f"{item['scene']} · {item['camera']} · 条件 {'AB'[item['group']]} · ΔLPIPS {item['lpips_delta']:+.5f}"
        cards.append(f'<article data-delta="{item["lpips_delta"]}" data-group="{item["group"]}"><h3>{html.escape(label)}</h3><small>{html.escape(item["pair_id"])} · {html.escape(item["log"])}</small><div class="grid">{"".join(figures)}</div></article>')
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>场景专家 {args.split} 视觉核验</title>
<style>body{{font:15px system-ui;margin:24px;background:#f6f7fa;color:#182333}}p{{max-width:1000px;line-height:1.6}}article{{padding:18px;background:white;margin:22px 0}}.grid{{display:grid;grid-template-columns:repeat(3,minmax(240px,1fr));gap:10px}}figure{{margin:0}}img{{width:100%}}figcaption{{padding:8px 0}}select{{padding:8px;margin-right:16px}}small{{color:#657080}}</style>
<h1>场景专家 {args.split} 视觉核验</h1><p>显示全部 {len(examples)} 个评测前固定的视觉样例。ΔLPIPS＝条件选择−统一 LoRA，负值表示指标改善。按指标排序便于同时检查改善和退化，不代表完整集合的最好或最坏案例。点击图片查看原分辨率；整体结论请结合完整集合、逐场景及采集 log 指标。</p>
<label>排序 <select id="order"><option value="scene">原顺序</option><option value="better">改善在前</option><option value="worse">退化在前</option></select></label><label>条件 <select id="group"><option value="all">全部</option><option value="0">A</option><option value="1">B</option></select></label>
<main>{''.join(cards)}</main><script>
const cards=[...document.querySelectorAll('article')];
function update(){{const order=document.querySelector('#order').value,group=document.querySelector('#group').value;
 const view=[...cards];if(order!=='scene')view.sort((a,b)=>(Number(a.dataset.delta)-Number(b.dataset.delta))*(order==='better'?1:-1));
 view.forEach(c=>{{c.hidden=group!=='all'&&c.dataset.group!==group;document.querySelector('main').appendChild(c);}});}}
document.querySelectorAll('select').forEach(s=>s.addEventListener('change',update));</script></html>'''
    (output / 'index.html').write_text(document)
    print(json.dumps(dict(status='passed', split=args.split, examples=len(examples), output=str(output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
