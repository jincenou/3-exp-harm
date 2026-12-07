"""Audit Next50 native masks at alpha >=128 without freezing crops or running models."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

from PIL import Image, __version__ as pillow_version

ROOT = Path('/mnt/ojc/workplace2')
TASK = ROOT / 'unified_harmonization_eval'
MANIFEST = ROOT / 'dh_quality_shift/manifests/next50_all.jsonl'
DETAIL = TASK / 'audit/next50_team_mask128_records_20261204.jsonl'
RECEIPT = TASK / 'audit/next50_team_mask128_feasibility_20261204.json'


def inspect(row):
    version = row['versions']['production']
    content = Path(version['mask']).read_bytes()
    actual = sha256(content).hexdigest()
    if actual != version['mask_sha256']:
        raise ValueError(f'Mask checksum mismatch: {row["key"]}')
    with Image.open(BytesIO(content)) as original:
        mode = original.mode
        mask = original.convert('L')
        hist = mask.histogram()
        bbox = mask.point([255 if i >= 128 else 0 for i in range(256)]).getbbox()
        size = mask.size
    header_sizes = {}
    for kind in ('input', 'gt'):
        with Image.open(version[kind]) as im:
            header_sizes[kind] = list(im.size)
            if im.size != size:
                raise ValueError(f'Native image and mask grids differ: {row["key"]}/{kind}')
    return dict(key=row['key'], exposure_token=row['exposure_token'], scene=row['scene'],
                log_token=row['log_token'], camera=row['camera'], split=row['split'],
                log_independent_of_main34=row['log_independent_of_main34'],
                legacy_visible=bool(row['visible_by_version']['production']), edited=bool(row['edited']),
                mask_path=version['mask'], mask_sha256=actual, mask_bytes=len(content),
                native_size=list(size), source_mode=mode, image_header_sizes=header_sizes,
                foreground_pixels_ge1=sum(hist[1:]), foreground_pixels_ge3=sum(hist[3:]),
                foreground_pixels_ge128=sum(hist[128:]),
                alpha_min_max=[min(i for i, n in enumerate(hist) if n), max(i for i, n in enumerate(hist) if n)],
                bbox_native_ge128=list(bbox) if bbox is not None else None,
                valid_at128=bbox is not None)


def counts(rows):
    return dict(records=len(rows), exposures=len({r['exposure_token'] for r in rows}),
                scenes=len({r['scene'] for r in rows}), logs=len({r['log_token'] for r in rows}))


def main():
    start = time.monotonic()
    blob = MANIFEST.read_bytes()
    digest = sha256(blob).hexdigest()
    old = json.loads((ROOT / 'dh_scene_tau/audit/protocol.json').read_text())
    if digest != old['sources']['next50']['sha256']:
        raise ValueError('Next50 manifest differs from the frozen source protocol')
    rows = [json.loads(line) for line in blob.decode().splitlines()]
    if len(rows) != 3768 or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Unexpected Next50 membership')
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, result in enumerate(pool.map(inspect, rows), 1):
            results.append(result)
            if index % 500 == 0 or index == len(rows):
                print(f'Checked {index}/{len(rows)} native masks', flush=True)
    valid = [r for r in results if r['valid_at128']]
    invalid = [r for r in results if not r['valid_at128']]
    lost = [r for r in results if r['legacy_visible'] and not r['valid_at128']]
    gained = [r for r in results if not r['legacy_visible'] and r['valid_at128']]
    comparison = [r['key'] for r in results if bool(r['foreground_pixels_ge1']) != r['legacy_visible']]
    if comparison:
        raise ValueError(f'Legacy Next50 visibility differs from native nonzero mask: {comparison}')
    detail = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in results).encode()
    receipt = dict(status='native_mask_feasibility_audited_no_crops_frozen',
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   script=str(Path(__file__).resolve()), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   source_manifest=str(MANIFEST), source_manifest_sha256=digest,
                   record_detail=str(DETAIL), record_detail_sha256=sha256(detail).hexdigest(),
                   population=counts(results), valid_at128=counts(valid), empty_at128=counts(invalid),
                   lost_from_legacy_visible=counts(lost), gained_from_legacy_invisible=counts(gained),
                   legacy_rule='Native nonzero pixels, per dh_quality_shift/code/build_external.py:191-220',
                   legacy_flag_ge1_mismatch_keys=comparison, lost_keys=[r['key'] for r in lost],
                   positive_but_empty_at3_keys=[r['key'] for r in results
                                               if r['foreground_pixels_ge1'] and not r['foreground_pixels_ge3']],
                   exposures_with_both_valid_and_empty_variants=sorted(
                       {r['exposure_token'] for r in valid} & {r['exposure_token'] for r in invalid}),
                   unique_mask_paths=len({r['mask_path'] for r in results}),
                   unique_mask_contents=len({r['mask_sha256'] for r in results}),
                   mask_bytes_read=sum(r['mask_bytes'] for r in results),
                   native_size_counts=dict(Counter(str(r['native_size']) for r in results)),
                   source_mode_counts=dict(Counter(r['source_mode'] for r in results)),
                   by_main_log_relation={label: {
                       'all': counts([r for r in results if r['log_independent_of_main34'] == flag]),
                       'valid_at128': counts([r for r in valid if r['log_independent_of_main34'] == flag])}
                       for flag, label in [(True, 'nonoverlapping'), (False, 'overlapping')]},
                   by_scene={s: {'all': counts([r for r in results if r['scene'] == s]),
                                 'valid_at128': counts([r for r in valid if r['scene'] == s])}
                             for s in sorted({r['scene'] for r in results})},
                   scope='All mask paths read and SHA256 verified. Input/GT headers checked for native grid equality; '
                         'input/GT contents not fully hashed. No fallback masks, expansion, projection, final cohort '
                         'selection, metric parity, model inference or source mutation.',
                   environment=dict(pillow=pillow_version, workers=6, selection='all rows in source order; no RNG'),
                   elapsed_seconds=round(time.monotonic() - start, 3))
    for path, data in [(DETAIL, detail), (RECEIPT, (json.dumps(receipt, ensure_ascii=False, indent=2) + '\n').encode())]:
        temp = path.with_suffix(path.suffix + '.part')
        temp.write_bytes(data)
        temp.replace(path)
    print(json.dumps({k: receipt[k] for k in ['population', 'valid_at128', 'empty_at128',
                     'lost_from_legacy_visible', 'gained_from_legacy_invisible',
                     'by_main_log_relation', 'elapsed_seconds']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
