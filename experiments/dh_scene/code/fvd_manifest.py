"""Freeze FVD clips from metadata only, without opening image pixels."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
RAW = Path('/mnt/public_data/nuScenes/v1.0-trainval/sample_data.json')
FRAMES = 16
MAX_GAP_US = 125000  # 1.5 nominal 12-Hz frame periods; no interpolation/padding.


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def raw_records(wanted):
    """Stream the official flat-object JSON; retain only required metadata."""
    result, buffer, keep = {}, [], False
    with RAW.open() as stream:
        for line in stream:
            if line.startswith('{'):
                buffer, keep = [line], False
            elif line.startswith('"token":'):
                token = json.loads(line.split(':', 1)[1].strip().rstrip(','))
                keep = token in wanted
                if keep:
                    buffer.append(line)
            elif keep:
                buffer.append(line)
                if line.startswith('}'):
                    row = json.loads(''.join(buffer).rstrip().rstrip(','))
                    result[row['token']] = {key: row[key] for key in ('token', 'timestamp', 'prev', 'next', 'filename')}
                    buffer, keep = [], False
    if set(result) != wanted:
        raise ValueError('Official metadata does not cover every frozen exposure')
    return result


def chunks(rows, raw, assets, identities):
    result = [[]]
    for index, row in enumerate(rows):
        if index:
            previous = rows[index - 1]
            gap = row['timestamp_us'] - previous['timestamp_us']
            if (raw[previous['sample_data_token']]['next'] != row['sample_data_token']
                    or raw[row['sample_data_token']]['prev'] != previous['sample_data_token']
                    or not 0 < gap <= MAX_GAP_US
                    or assets[index] != assets[index - 1]
                    or identities[index] != identities[index - 1]
                    or (row['scene'], row['camera'], row['source_version']) !=
                       (previous['scene'], previous['camera'], previous['source_version'])):
                result.append([])
        result[-1].append(row)
    return [part for part in result if part]


def main():
    manifest = ROOT / 'data/test.jsonl'
    data_receipt = json.loads((ROOT / 'audit/data_receipt.json').read_text())
    if data_receipt['status'] != 'passed' or sha(manifest) != data_receipt['manifests']['test']['sha256']:
        raise ValueError('Frozen test metadata identity differs')
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    by_id = {row['pair_id']: row for row in rows}
    raw = raw_records({row['sample_data_token'] for row in rows})
    if any(row['timestamp_us'] != raw[row['sample_data_token']]['timestamp'] for row in rows):
        raise ValueError('Published and original capture timestamps differ')
    audit_sha = {row['group_audit']: row['group_audit_sha256'] for row in rows}
    if any(sha(path) != digest for path, digest in audit_sha.items()):
        raise ValueError('Published asset audit changed')
    audits = {path: json.loads(Path(path).read_text()) for path in audit_sha}
    sequences, source_hashes = [], {str(RAW): sha(RAW), str(manifest): sha(manifest)}
    for root in sorted({row['source_root'] for row in rows}):
        path = Path(root) / 'metadata/temporal_sequences.json'
        source_hashes[str(path)] = sha(path)
        for index, sequence in enumerate(json.loads(path.read_text())['sequences']):
            parts = [[]]
            for pair_id in sequence['exposure_ids']:
                if pair_id in by_id:
                    parts[-1].append(by_id[pair_id])
                elif parts[-1]:
                    parts.append([])
            for part in parts:
                if part:
                    sequences.append((str(path), index, sequence['track'], part))
    clips, segment_lengths, used = [], [], set()
    for source, sequence_index, track, sequence in sequences:
        assets, identities = [], []
        for row in sequence:
            audit = audits[row['group_audit']]
            view = next(view for view in audit['views'] if view['camera'] == row['camera'])
            assets.append(tuple(sorted((obj['instance_token'], obj['asset_id']) for obj in view['object_visibility'])))
            identities.append(json.dumps(audit['recipe']['scene_identity'], sort_keys=True))
        for segment in chunks(sequence, raw, assets, identities):
            segment_lengths.append(len(segment))
            for offset in range(0, len(segment) - FRAMES + 1, FRAMES):
                selected = segment[offset:offset + FRAMES]
                pair_ids = [row['pair_id'] for row in selected]
                exposures = [row['exposure_key'] for row in selected]
                if len(set(exposures)) != FRAMES or used.intersection(exposures):
                    raise ValueError('FVD clips would repeat or mix physical exposures')
                used.update(exposures)
                timestamps = [row['timestamp_us'] for row in selected]
                gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
                clips.append(dict(clip_id=hashlib.sha256('\n'.join(pair_ids).encode()).hexdigest()[:24],
                    scene=selected[0]['scene'], log=selected[0]['log'], camera=selected[0]['camera'],
                    source_version=selected[0]['source_version'], source_sequence=source,
                    sequence_index=sequence_index, track=track, pair_ids=pair_ids, exposure_keys=exposures,
                    timestamps_us=timestamps, frame_count=FRAMES, min_gap_us=min(gaps), max_gap_us=max(gaps),
                    effective_fps=(FRAMES - 1) * 1e6 / (timestamps[-1] - timestamps[0]),
                    edited_frames=sum(row['edited'] for row in selected),
                    asset_visible_frames=sum(row['asset_visible'] for row in selected)))
    clips.sort(key=lambda row: (row['scene'], row['camera'], row['timestamps_us'][0], row['clip_id']))
    path = ROOT / 'data/fvd_test.jsonl'
    content = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n' for row in clips)
    if path.exists() and path.read_text() != content:
        raise ValueError('Existing frozen FVD clip selection differs; do not silently replace it')
    path.write_text(content)
    receipt = dict(status='passed', scope='metadata-only; no test pixels or quality observed',
        frames=FRAMES, max_gap_us=MAX_GAP_US, fps_policy='Native sample order and actual timestamps; nominal 12 Hz; retain jitter; no interpolation, repetition, padding or fabricated uniform timestamps',
        sampling='Nonoverlapping first 16-frame blocks of source temporal_sequences, split on missing official prev/next adjacency, >125 ms gap, asset identity or render identity changes',
        clips=len(clips), pairs=len(used), scenes=len({row['scene'] for row in clips}), logs=len({row['log'] for row in clips}),
        clips_per_scene=dict(collections.Counter(row['scene'] for row in clips)),
        clips_per_log=dict(collections.Counter(row['log'] for row in clips)),
        effective_fps_range=[min(row['effective_fps'] for row in clips), max(row['effective_fps'] for row in clips)],
        clips_with_visible_assets=sum(row['asset_visible_frames'] > 0 for row in clips),
        original_sequences=len(sequences), original_sequences_ge16=sum(len(part) >= FRAMES for *_, part in sequences),
        continuity_segments=len(segment_lengths), longest_valid_segment=max(segment_lengths),
        clip_manifest_path=str(path), clip_manifest_sha256=sha(path), source_hashes=source_hashes,
        group_audit_sha256=audit_sha, code_sha256=sha(__file__),
        limitation='Exploratory FVD-16 only: few independent logs, correlated cameras and feature dimension greater than clip count; not a benchmark-scale population estimate')
    save(ROOT / 'audit/fvd_metadata.json', receipt)
    save(ROOT / 'audit/fvd_raw_exposures.json', raw)
    print(json.dumps({key: receipt[key] for key in ('status', 'clips', 'pairs', 'scenes', 'logs', 'clips_per_scene', 'effective_fps_range', 'clips_with_visible_assets')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
