"""CPU-only pixel-preserving comparison sheets from frozen validation witnesses."""
import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
OUT = ROOT / 'reports/review/val_inspection'
METHODS = ['input', 'gt', 'B0', 'G_continue', 'E0', 'E1', 'mean', 'routed']
PICKS = [
    ('6682e641b083ff3ae50f318543f3f02b', 'Strongest U-versus-B0 LPIPS gain among fixed witnesses'),
    ('7ddc2a90097ba30eabd438ff27274469', 'Condition B; strongest edited E1-versus-U gain among fixed witnesses'),
    ('5952d4dd8700b74fe8f3626e49ba0c18', 'Largest E1-versus-U degradation among fixed witnesses'),
    ('cf685b6c69b88df906c09b36233e021d', 'Large E1 degradation in a different scene'),
    ('4f9baeb12b7e0673712e6fdecee7347b', 'Edited E0 gain; additional independent scene'),
    ('633af89c5353fe70fb135d35e6ec6a4b', 'Both experts slightly worse than U; scene coverage'),
    ('feab638471642696d2e082ea0364d986', 'Edited E0 gain; scene coverage'),
    ('ffa7fcf778e2cd744cfb4c61ab419ffc', 'Strongest E0-versus-U gain; unedited witness'),
    ('0b9b4b1f6381a8123413c1e5c36f87a4', 'Edited U SSIM degradation despite improved LPIPS'),
    ('00f6395e325e390ccbe89e5c17e9b3cd', 'U improvement; separate capture log and scene'),
    ('fec118720f2b9fb8c741daec253e1668', 'Edited U SSIM degradation; complementary crop'),
    ('012ebd3d5fabce5acde00fa8d522d5c1', 'Unedited U PSNR/SSIM degradation despite improved LPIPS'),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    manifest = [json.loads(line) for line in (ROOT / 'data/val.jsonl').read_text().splitlines()]
    by_id = {row['pair_id']: row for row in manifest}
    fixed = set()
    for scene in sorted({row['scene'] for row in manifest}):
        for edited, count in ((True, 4), (False, 2)):
            candidates = sorted(row['pair_id'] for row in manifest if row['scene'] == scene and row['edited'] == edited)
            fixed.update(candidates[int(i)] for i in np.linspace(0, len(candidates) - 1, min(count, len(candidates))))
    metrics = {}
    analysis = ROOT / 'reports/analysis/val/expert_matrix'
    for method in ['B0', 'G_continue', 'E0', 'E1']:
        with (analysis / 'per_image' / f'{method}.csv').open(encoding='utf-8-sig') as stream:
            metrics[method] = {row['pair_id']: row for row in csv.DictReader(stream)}
    assert all(key in fixed for key, _ in PICKS)
    font_path = '/mnt/ojc/miniconda3/envs/splatad/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 17)
    small = ImageFont.truetype(font_path, 14)

    def one(index, key, reason):
        row = by_id[key]
        u = metrics['G_continue'][key]
        roi = json.loads(u['roi']) if u['roi'] else None
        crop = roi or [256, 208, 768, 496]
        caption = 'asset ROI (same evaluation crop)' if roi else 'context crop only; no visible-asset ROI'
        sheet = Image.new('RGB', (2048, 1068), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 3), f'{index:02d}  {key}  {row["scene"]}  group {u["group"]}  {row["camera"]}', fill='black', font=font)
        draw.text((8, 27), caption + ' ' + str(crop), fill='black', font=small)
        images = {}
        for slot, method in enumerate(METHODS):
            path = ROOT / 'visuals/val' / method / f'{key}.png'
            with Image.open(path) as image:
                image.load()
                assert image.size == (1024, 576)
                image = image.convert('RGB')
            column, line = slot % 4, slot // 4
            x, y = column * 512, 52 + line * 508
            draw.text((x + 5, y), method, fill='black', font=font)
            overview = image.resize((512, 288), Image.Resampling.LANCZOS)
            sheet.paste(overview, (x, y + 24))
            draw.rectangle([x + crop[0]//2, y + 24 + crop[1]//2,
                            x + crop[2]//2, y + 24 + crop[3]//2], outline=(255, 180, 0), width=2)
            part = image.crop(crop)
            scale = min(512 / part.width, 192 / part.height)
            part = part.resize((round(part.width * scale), round(part.height * scale)),
                               Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS)
            sheet.paste(part, (x + (512 - part.width)//2, y + 315 + (192 - part.height)//2))
            images[method] = dict(path=str(path), sha256=digest(path))
        output = OUT / f'{index:02d}_{row["scene"]}_{key[:8]}.png'
        sheet.save(output)
        values = {method: {metric: float(metrics[method][key][metric]) if metrics[method][key][metric] else None
                           for metric in ('lpips','psnr','ssim','asset_lpips','asset_psnr','asset_ssim')}
                  for method in metrics}
        return dict(index=index, pair_id=key, scene=row['scene'], log=row['log'], camera=row['camera'],
                    group=int(u['group']), edited=row['edited'], inspection_reason=reason,
                    asset_roi=roi, display_crop=crop, sheet=str(output), sheet_sha256=digest(output),
                    sources=images, metrics=values, visually_reviewed=False)

    async def build():
        limit = asyncio.Semaphore(4)
        async def item(index, key, reason):
            async with limit:
                return await asyncio.to_thread(one, index, key, reason)
        return await asyncio.gather(*(item(index, *selection) for index, selection in enumerate(PICKS, 1)))
    examples = asyncio.run(build())
    receipt = dict(scope='Manual visual review preparation; no model execution, no metric-based checkpoint selection',
                   fixed_pool=60, inspected_candidate_count=len(examples),
                   candidate_scenes=len({row['scene'] for row in examples}),
                   note='All 60 fixed witnesses have lower U LPIPS than B0; degradation witnesses therefore include lower SSIM/PSNR, not invented LPIPS regressions.',
                   panel_order='Top row input, gt, B0, G_continue; bottom row E0, E1, mean, actual routed. Each panel includes a full frame and the same crop.',
                   build_sha256=digest(__file__), manifest_sha256=digest(ROOT / 'data/val.jsonl'),
                   analysis_summary_sha256=digest(analysis / 'summary.json'), examples=examples)
    (OUT / 'cases.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(examples=len(examples), scenes=receipt['candidate_scenes'], output=str(OUT))))


if __name__ == '__main__':
    main()
