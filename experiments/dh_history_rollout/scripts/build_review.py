#!/usr/bin/env python3
"""Bundle committed experimental measurements into a portable offline review.

No inference or metric recomputation. Media are hard-linked, falling back to copy.
Never edits upstream data or overwrites an existing published page directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['psnr', 'ssim', 'lpips', 'lpips_spatial', 'mae', 'twe_l1',
          'gt_warp_residual_l1', 'residual_change_l1', 'valid_fraction_of_frame']
REGIONS = ['full', 'visible_asset_union', 'native_actor_proxy_union',
           'edit_support_union', 'edit_boundary', 'outside_edit_actor_proxy',
           'static_background', 'dynamic_original_objects']

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def rows(p):
    with p.open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def key(r):
    return r['sequence_id'], r['reconstruction_step'], r['edit_mode']

def finite(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None

def markdown_links(text):
    """Return destination spans for inline links/images and reference definitions.

    Ignore fenced and inline code so example paths do not become dependencies.
    The project uses ordinary Markdown links; angle brackets support spaces.
    """
    masked, fence = [], None
    for line in text.splitlines(keepends=True):
        marker = re.match(r'^\s{0,3}(`{3,}|~{3,})', line)
        hidden = fence is not None or marker is not None
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        masked.append(re.sub(r'[^\n]', ' ', line) if hidden else line)
    visible = ''.join(masked)
    visible = re.sub(r'(`+)([^`]*?)\1', lambda m: ' ' * len(m.group()), visible)
    patterns = [r'!?\[[^\]\n]*\]\(\s*(?P<destination><[^>\n]+>|[^\s)\n]+)',
                r'^\s{0,3}\[[^\]\n]+\]:\s*(?P<destination><[^>\n]+>|[^\s\n]+)']
    matches = []
    for pattern in patterns:
        for match in re.finditer(pattern, visible, re.MULTILINE):
            start, end = match.span('destination')
            matches.append((start, end, text[start:end].strip('<>')))
    return sorted(matches)

def bundle_documents(out, sources, assets, project_root=ROOT, entry_paths=None):
    """Copy the Markdown-relative dependency closure, preserving project paths.

    JSON/JSONL contents are never traversed. Absolute or outside-project paths
    remain documented source references; their original files are not copied.
    """
    project_root = project_root.resolve()
    entries = entry_paths or ['configs/protocol_v1.json', '训练前总览.md',
                             '复现运行指南.md', 'reports/历史误差实验结果.md']
    pending = [project_root / name for name in entries if (project_root / name).is_file()]
    seen, links, documents = set(), [], []
    while pending:
        src = pending.pop(0)
        relative = src.relative_to(project_root)
        if relative.as_posix() in seen:
            continue
        seen.add(relative.as_posix())
        if not src.resolve().is_relative_to(project_root) or not src.is_file():
            raise ValueError(f'Invalid document dependency: {src}')
        before = sha(src)
        dst = out / 'documents' / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        is_markdown = src.suffix.lower() == '.md'
        copy_mode = 'copy2'
        if is_markdown:
            shutil.copy2(src, dst)
            original = dst.read_text()
            replacements, annotations = [], {}
            for start, end, target in markdown_links(original):
                parsed = urlsplit(target)
                item = {'document': str(Path('documents') / relative), 'target': target}
                if (parsed.scheme or parsed.netloc) and parsed.scheme != 'file':
                    item['kind'] = 'external_url'
                    links.append(item)
                    continue
                if not parsed.path:
                    item['kind'] = 'same_document_anchor'
                    links.append(item)
                    continue
                path = Path(unquote(parsed.path))
                dependency = Path(os.path.abspath(src.parent / path))
                if path.is_absolute() or not dependency.is_relative_to(project_root) or not dependency.resolve().is_relative_to(project_root):
                    item['kind'] = 'absolute_source_path' if path.is_absolute() else 'outside_project_source'
                    anchor = 'bundle-source-' + hashlib.sha256(target.encode()).hexdigest()[:12]
                    item['bundled_target'] = '#' + anchor
                    annotations[anchor] = target
                    replacements.append((start, end, '#' + anchor))
                else:
                    if not dependency.is_file():
                        raise FileNotFoundError(f'Missing local Markdown dependency: {src} -> {target}')
                    item['kind'] = 'bundled_relative_file'
                    item['file'] = str(Path('documents') / dependency.relative_to(project_root))
                    pending.append(dependency)
                links.append(item)
            rendered = original
            for start, end, replacement in reversed(replacements):
                rendered = rendered[:start] + replacement + rendered[end:]
            if annotations:
                rendered += '\n\n## 原环境来源说明\n\n以下原环境路径仅保留来源说明，未随离线页面打包。\n'
                for anchor, target in annotations.items():
                    rendered += f'\n<a id="{anchor}"></a>\n\n原始来源：`{target}`。\n'
            if rendered != original:
                dst.write_text(rendered)
        else:
            large_artifact = src.stat().st_size >= 2**20 and src.suffix.lower() in {
                '.png', '.jpg', '.jpeg', '.webp', '.jsonl', '.csv', '.npz', '.mp4', '.webm'}
            if large_artifact:
                try:
                    os.link(src.resolve(), dst)
                    copy_mode = 'hardlink_frozen_artifact'
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
        if sha(src) != before:
            raise ValueError(f'Document source changed during bundling: {src}')
        source = {'path': str(src), 'sha256': before}
        sources.append(source)
        record = {'file': str(dst.relative_to(out)), 'bytes': dst.stat().st_size, 'sha256': sha(dst)}
        assets.append(record)
        documents.append({**record, 'source': source, 'markdown_copy': is_markdown,
                          'copy_mode': copy_mode})
    return {'strategy': 'project-relative Markdown dependency closure; no JSON traversal',
            'files': documents, 'links': links,
            'external_sources': [item for item in links if item['kind'] in
                                 ['external_url', 'absolute_source_path', 'outside_project_source']]}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--require-complete', action='store_true')
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'data').mkdir()
    sources, assets, groups = [], [], []

    def source(p):
        entry = {'path': str(p), 'sha256': sha(p)}
        sources.append(entry)
        return entry

    def asset(p, rel):
        dst = out/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try: os.link(p, dst)
        except OSError: shutil.copy2(p, dst)
        assets.append({'file': str(rel), 'bytes': dst.stat().st_size, 'sha256': sha(dst)})
        return str(rel)

    for dataset, mf in [('val_v1', 'data_val_matched_frames.jsonl'), ('long_v1', 'data_long_v1_frames.jsonl')]:
        manifest = ROOT/'audit'/mf
        msha = source(manifest)['sha256']
        bygroup = defaultdict(list)
        for r in rows(manifest): bygroup[key(r)].append(r)
        values = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        diagnostics = defaultdict(list)
        for p in sorted((ROOT/'runs'/f'evaluation_{dataset}').rglob('*.jsonl')):
            kind = next((x for x in ['quality', 'temporal', 'diagnostics'] if x in p.parts), None)
            if not kind or not p.with_suffix('.receipt.json').exists(): continue
            recorded = json.loads(p.with_suffix('.receipt.json').read_text())
            if source(p)['sha256'] != recorded['sha256']:
                raise ValueError(f'Unverified metric bytes {p}')
            for r in rows(p):
                k = key(r)
                if kind == 'diagnostics':
                    if r['comparison'] in ['perturb_minus_clean', 'clean_minus_sham', 'A3_minus_restart']:
                        diagnostics[k].append({x:r.get(x) for x in ['frame_index', 'comparison', 'lag_from_fork',
                            'native_rgb_equal', 'original_perturbed_image_has_left_cache', 'gt_metric_increments',
                            'difference_regions', 'rhs_burn_in_finished']})
                    continue
                for reg in REGIONS:
                    data = r['metrics'].get(reg, {})
                    dst = values[k][r['frame_index']][r['method']].setdefault(reg, {})
                    for field in FIELDS:
                        if field in data:
                            dst[field] = finite(data[field]) if data.get('available', False) or (field=='valid_fraction_of_frame' and data.get('region_pixels',0)>0) else None
        for k, frames in sorted(bygroup.items()):
            seq, step, edit = k
            frames.sort(key=lambda x:x['timestamp_us'])
            gid = f'{dataset}_{frames[0]["scene"]}_{step}_{edit}'
            media = {}
            for kind in ['main', 'diagnostic']:
                p = ROOT/'videos'/dataset/kind/seq/f'step{step}'/edit/'receipt.json'
                if not p.exists(): continue
                receipt = json.loads(p.read_text())
                if receipt['manifest_sha256'] != msha: raise ValueError(f'Media manifest mismatch {p}')
                video = Path(receipt['file'])
                if sha(video) != receipt['sha256']: raise ValueError(f'Media digest mismatch {video}')
                source(p)
                item = {x:receipt[x] for x in ['physical_exposures', 'duration_seconds', 'presentation_timestamps_seconds', 'sha256']}
                item['file'] = asset(video, Path('media')/f'{gid}_{kind}.mp4')
                item['receipt'] = asset(p, Path('media')/f'{gid}_{kind}.receipt.json')
                preview_receipt = p.parent/'preview_receipt.json'
                if preview_receipt.exists():
                    preview = p.parent/'preview.webm'
                    pr = json.loads(preview_receipt.read_text())
                    if pr['source_mp4_sha256'] != receipt['sha256'] or pr['webm_sha256'] != sha(preview):
                        raise ValueError(f'Preview digest mismatch {preview}')
                    if not pr['decoded_content_comparison']['passed'] or pr['maximum_timestamp_error_to_mp4_seconds']>.001:
                        raise ValueError(f'Preview not verified {preview}')
                    source(preview_receipt)
                    item['preview'] = asset(preview,Path('media')/f'{gid}_{kind}.webm')
                    item['preview_receipt'] = asset(preview_receipt,Path('media')/f'{gid}_{kind}.preview_receipt.json')
                item['frame_indices'] = ([x['frame_index'] for x in receipt['annotations']] if kind=='diagnostic'
                                          else [x['frame_index'] for x in frames])
                if kind == 'diagnostic':
                    item['intervention'] = receipt['intervention']
                    item['witness'] = asset(Path(receipt['history_witness']['file']), Path('media')/f'{gid}_history.png')
                media[kind] = item
            metrics_complete = all(all(method in values[k][f['frame_index']] for method in ['input','A0','A1','A2','A3']) for f in frames)
            if args.require_complete and (len(media)!=2 or not metrics_complete or any('preview' not in m for m in media.values())):
                raise ValueError(f'Incomplete group {k}')
            chunk = {'id':gid, 'frames':[],'diagnostics':diagnostics[k]}
            for pos, f in enumerate(frames):
                chunk['frames'].append({'index':f['frame_index'], 'position':pos, 'token':f['sample_data_token'],
                    'timestamp_us':f['timestamp_us'], 'seconds':(f['timestamp_us']-frames[0]['timestamp_us'])/1e6,
                    'feedback':max(0,pos-3), 'inserted':f.get('inserted_count',0),
                    'events':f.get('events',[]), 'source_events':f.get('source_frame_events',[]),
                    'metrics':values[k][f['frame_index']]})
            cp = out/'data'/f'{gid}.js'
            cp.write_text('window.HISTORY_CHUNKS['+json.dumps(gid)+']='+json.dumps(chunk,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n')
            assets.append({'file':str(cp.relative_to(out)),'bytes':cp.stat().st_size,'sha256':sha(cp)})
            curves = []
            for p in sorted((ROOT/'reports'/f'metrics_{dataset.replace("_v1","_v2")}'/'curves'/seq/f'step{step}'/edit).glob('*.png')):
                curves.append({'name':p.stem,'file':asset(p,Path('curves')/gid/p.name)})
            groups.append({'id':gid, 'dataset':dataset, 'sequence':seq, 'scene':frames[0]['scene'],
                'split':frames[0]['research_split'], 'log':frames[0]['log_token'], 'step':step, 'edit':edit,
                'count':len(frames), 'seconds':chunk['frames'][-1]['seconds'], 'media':media,
                'metrics_complete':metrics_complete, 'chunk':str(cp.relative_to(out)), 'curves':curves})
    index = {'generated_utc':datetime.now(timezone.utc).isoformat(), 'groups':groups, 'metric_fields':FIELDS,
        'regions':REGIONS, 'methods':['input','A0','A1','A2','A3','restart','clean','perturb','sham'],
        'sources':sources, 'complete':all(g['metrics_complete'] and len(g['media'])==2 for g in groups)}
    (out/'data_index.js').write_text('window.HISTORY_DATA='+json.dumps(index,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\nwindow.HISTORY_CHUNKS={};\n')
    for name in ['index.html','styles.css','viewer.js']:
        shutil.copy2(ROOT/'scripts/review_template'/name,out/name)
    documents = bundle_documents(out, sources, assets)
    stats = {'groups':len(groups),'unique_exposures':sum(g['count'] for g in groups)//4,
        'videos':sum(len(g['media']) for g in groups),'complete_groups':sum(g['metrics_complete'] and len(g['media'])==2 for g in groups),
        'independent_logs_by_split':{s:len({g['log'] for g in groups if g['split']==s}) for s in ['val','test','train']}}
    save(out/'summary_stats.json',stats)
    save(out/'receipt.json',{'generated_utc':index['generated_utc'],'complete':index['complete'],'sources':sources,
        'assets':assets,'documents':documents,
        'entry_files':{n:sha(out/n) for n in ['index.html','styles.css','viewer.js','data_index.js']},'statistics':stats})
    print(json.dumps(stats,ensure_ascii=False))

if __name__ == '__main__': main()
