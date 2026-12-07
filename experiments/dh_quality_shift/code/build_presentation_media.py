"""White-background qualitative panels from verified existing experiment PNGs."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import shutil
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review/presentation_media_20261203'
BUNDLE = OUT / '时间步实验_图片对照'
FONT = Path('/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')
TAUS = [175, 250, 350]
SIZE = (1024, 576)
HEADERS = ['输入', 't = 175', 't = 250', 't = 350', '实拍 GT']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rgb_sha(im):
    return hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()


def source_rgb(path, expected):
    assert sha(path) == expected, path
    with Image.open(path) as im:
        return im.convert('RGB').resize(SIZE, Image.Resampling.LANCZOS)


def save_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, compress_level=6)


def panel(filename, title, rows, crop=None):
    # White padding is a plotting canvas; experimental pixels are only resized/cropped.
    margin, gap, cell_w = 32, 16, 768
    source_w, source_h = SIZE if crop is None else (crop[2]-crop[0], crop[3]-crop[1])
    cell_h = round(cell_w * source_h / source_w)
    title_h, header_h, row_label_h, row_gap = 68, 48, 42, 24
    width = 2*margin + 5*cell_w + 4*gap
    height = margin + title_h + header_h + len(rows)*(row_label_h+cell_h) + (len(rows)-1)*row_gap + margin
    im = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(im)
    fonts = {key: ImageFont.truetype(str(FONT), size) for key, size in [('title', 38), ('head', 30), ('row', 28)]}
    draw.text((margin, margin), title, font=fonts['title'], fill='#171717')
    for col, text in enumerate(HEADERS):
        center = margin + col*(cell_w+gap) + cell_w/2
        draw.text((center, margin+title_h+header_h/2), text, font=fonts['head'], fill='#303030', anchor='mm')
    tiles = []
    for row_index, (label, images) in enumerate(rows):
        y = margin+title_h+header_h+row_index*(row_label_h+cell_h+row_gap)
        draw.text((margin, y), label, font=fonts['row'], fill='#404040')
        for col, source in enumerate(images):
            tile = source if crop is None else source.crop(crop)
            tile = tile.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            x, top = margin+col*(cell_w+gap), y+row_label_h
            im.paste(tile, (x, top))
            # Save exact pasted-tile identities for an independent extraction check.
            tiles.append(dict(row=row_index, column=col, box=[x,top,x+cell_w,top+cell_h], rgb_sha256=rgb_sha(tile)))
    dest = BUNDLE / filename
    save_png(im, dest)
    preview = im.copy()
    preview.thumbnail((1800, 1200), Image.Resampling.LANCZOS)
    save_png(preview, OUT/'previews'/filename)
    return dict(file=filename, sha256=sha(dest), size=list(im.size), crop_box_1024x576=crop,
                background='white', labels=[title]+HEADERS+[label for label, _ in rows], tiles=tiles)


def main():
    BUNDLE.mkdir(parents=True, exist_ok=True)
    plan = read(ROOT/'audit/visual_cases.json')
    prior_receipt = read(ROOT/'reports/visual_cases/receipt.json')
    next_path = ROOT/'runs/next50/external/rows/0013935eb7b384ef2afce4a2_production.json'
    next_record = read(next_path)
    selected = [
        dict(id='01_reconstruction', experiment='A', title='重建质量对照', case=plan['cases'][2], old_receipt=prior_receipt['cases'][2]),
        dict(id='02_asset', experiment='B', title='资产回插对照', case=plan['cases'][3], old_receipt=prior_receipt['cases'][3]),
        dict(id='03_next50', experiment='next50', title='场景时间步对照', records={'production': next_record}),
    ]
    audit, measurements, images_by_case = [], [], {}
    for item in selected:
        records = item['case']['records'] if 'case' in item else item['records']
        rows, entries, gt_hashes = [], [], set()
        for version in ['production', '5k']:
            if version not in records:
                continue
            record = records[version]
            assert record['identity']['history'] == 0
            folder = BUNDLE/'单张图'/item['id']
            source = record['source']
            raw = source_rgb(source['input'], source['input_sha256'])
            gt = source_rgb(source['gt'], source['gt_sha256'])
            gt_hashes.add(rgb_sha(gt))
            save_png(raw, folder/f'{version}_input.png')
            save_png(gt, folder/'GT.png')
            columns = [raw]
            for tau in TAUS:
                candidate = next(c for c in record['candidates'] if c['tau'] == tau)
                if 'old_receipt' in item:
                    saved = next(c for c in item['old_receipt']['images'] if c['version']==version and c['tau']==tau)
                    path, expected_sha = Path(saved['image_path']), saved['image_sha256']
                else:
                    path, expected_sha = Path(candidate['image_path']), candidate['image_sha256']
                assert sha(path) == expected_sha
                with Image.open(path) as source_im:
                    pred = source_im.convert('RGB')
                assert pred.size == SIZE
                assert rgb_sha(pred) == candidate['prediction_rgb_sha256']
                assert candidate['dit_calls'] == 1
                dest = folder/f'{version}_t{tau}.png'
                shutil.copyfile(path, dest)
                columns.append(pred)
                entries.append(dict(version=version, tau=tau, source=str(path), source_sha256=expected_sha,
                                    prediction_rgb_sha256=candidate['prediction_rgb_sha256'], delivered=str(dest.relative_to(BUNDLE))))
            columns.append(gt)
            rows.append((version, columns))
            for tau, values in [('input', record['input_metrics'])]+[(tau,next(c for c in record['candidates'] if c['tau']==tau)) for tau in TAUS]:
                measurements.append(dict(case=item['id'], scene=record['scene'], camera=record['camera'], version=version,
                                         image=tau, **{key:values[key] for key in ['lpips','psnr','ssim']}))
        assert len(gt_hashes) == 1
        sample = next(iter(records.values()))
        audit.append(dict(case=item['id'], experiment=item['experiment'], key=sample['key'], scene=sample['scene'],
                          camera=sample['camera'], images=entries, sources={v:r['source'] for v,r in records.items()}))
        images_by_case[item['id']] = rows
    figures = [
        panel('01_重建质量对照.png', '重建质量对照', images_by_case['01_reconstruction']),
        panel('02_资产回插对照.png', '资产回插对照', images_by_case['02_asset']),
        panel('03_资产局部放大.png', '资产局部放大', images_by_case['02_asset'], crop=[160,288,480,468]),
        panel('04_场景时间步对照.png', '场景时间步对照', images_by_case['03_next50']),
    ]
    with (BUNDLE/'对应指标.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(measurements[0]))
        writer.writeheader(); writer.writerows(measurements)
    (BUNDLE/'查看说明.txt').write_text('''时间步实验：三组案例，四张白底对照图

先看文件夹根目录的 01–04 四张 PNG。
各列从左到右：输入、t=175、t=250、t=350、实拍 GT。
前两组上行为 production，下行为 5k；图 04 只有 production。

01：scene-0103，前右相机，未编辑重建。查看两档输入质量及不同时间步的修复。
02：scene-0018，前右相机，多对象回插。查看车辆与周围场景。
03：图 02 同一辆黑色车的共同局部。所有条件用相同裁剪坐标，未经单独增强。
04：Next50 scene-0009，前视相机。该图七候选中 LPIPS 最低为 350；它是已有保存结果中接近该场景中位改善量的例子。

“单张图”文件夹提供无文字图片，可单独放大或放入 PPT。它们按本轮评测尺寸 1024×576 保存；预测图直接复制已核验 PNG。拼图仅统一缩放，局部图统一裁剪，没有调整亮度、颜色或锐度。实拍 GT 与输入使用相同预处理。

图片用于解释现象，不能代替全量统计。主实验两版整体最优仍为 250；个别图或场景偏好其他值不等于判断分支已有效。资产与实拍对象的外观可能不同。三个案例不是连续视频帧。详细指标在“对应指标.csv”，LPIPS 越低越好。
''', encoding='utf-8')
    receipt = dict(status='built_awaiting_visual_review', created_utc=datetime.now(timezone.utc).isoformat(),
                   cases=audit, figures=figures, existing_prediction_pngs_verified=15,
                   selection='Reuse original fixed examples A case3/B case4; Next50 pre-existing saved scene0009 front-view example, gain rank18/44, not maximum. Illustrative only.',
                   no_new_model_inference=True, source_script_sha256=sha(__file__), font_sha256=sha(FONT))
    (OUT/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'cases':len(audit), 'figures':len(figures), 'prediction_pngs':15, 'out':str(BUNDLE)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
