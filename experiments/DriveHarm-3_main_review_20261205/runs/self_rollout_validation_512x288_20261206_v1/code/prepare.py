"""Freeze the independent validation interface before new trained predictions."""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
from PIL import Image

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
AUDIT = REPO / 'runs/self_rollout_equivalence_20261206_r3'
SHARED = REPO / 'runs/shared_long_512x288_20261205/protocol.json'
METRICS = REPO / 'runs/seven_metrics_512x288_20261206/evaluation/protocol.yaml'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def main():
    audit = json.loads((AUDIT / 'validation_audit.json').read_text())
    assert audit['eligible_for_independent_validation_in_this_scope'] and not audit['violations']
    source = AUDIT / 'validation_manifest.jsonl'
    assert sha(source) == audit['validation_manifest_sha256']
    shared = json.loads(SHARED.read_text())
    metrics = json.loads(METRICS.read_text())
    assert sha(SHARED) == audit['existing_protocol_sha256'][str(SHARED)]
    assert sha(METRICS) == audit['existing_protocol_sha256'][str(METRICS)]
    records = []
    for row in read_lines(source):
        assert row['edit_mode'] == 'none' and row['reconstruction_step'] == 30000
        rgb = {}
        for role in ['input', 'gt']:
            path = row['paths'][role]
            assert sha(path) == row['file_sha256'][role]
            with Image.open(path) as im:
                assert im.size == (1600, 900) and im.mode == 'RGB'
                rgb[role] = hashlib.sha256(im.resize((512, 288), Image.Resampling.LANCZOS).tobytes()).hexdigest()
        sequence = row['sequence_id'] + '__30k__none'
        record = {
            'id': sequence + f"__{row['frame_index']:06d}", 'sequence': sequence,
            'source_sequence': row['sequence_id'], 'scene': row['scene'], 'log_token': row['log_token'],
            'split': 'val', 'cohort': 'long_none', 'quality': '30k', 'edit_mode': 'none',
            'frame_index': row['frame_index'], 'timestamp_us': row['timestamp_us'],
            'camera': row['camera'], 'sample_data_token': row['sample_data_token'],
            'paths': {k: row['paths'][k] for k in ['input', 'gt']},
            'sha256': {k: row['file_sha256'][k] for k in ['input', 'gt']},
            'rgb_sha256': rgb, 'score': row['frame_index'] >= 4,
            'asset_valid': False, 'box': None, 'common_box': None,
        }
        records.append(record)
    records.sort(key=lambda r: (r['sequence'], r['frame_index']))
    scored = [r for r in records if r['score']]
    assert len(records) == 227 and len(scored) == 219 and len({r['id'] for r in records}) == 227
    by_source_index = {(r['source_sequence'], r['frame_index']): r for r in scored}
    clips = []
    used = set()
    for source_clip in read_lines(AUDIT / 'validation_clip_candidates.jsonl'):
        rows = [by_source_index[(source_clip['sequence_id'], i)] for i in source_clip['frame_indices']]
        stamps = [r['timestamp_us'] for r in rows]
        assert len(rows) == 16 and stamps == source_clip['timestamps_us']
        assert all(0 < b - a <= 125000 for a, b in zip(stamps, stamps[1:]))
        ids = [r['id'] for r in rows]
        assert not used.intersection(ids)
        used.update(ids)
        clips.append({'id': source_clip['id'] + '__30k__none', 'record_ids': ids,
                      'scene': rows[0]['scene'], 'log_token': rows[0]['log_token'],
                      'camera': 'CAM_FRONT', 'cohort': 'long_none', 'quality': '30k', 'split': 'val',
                      'source_clip_id': source_clip['id'], 'timestamps_us': stamps,
                      'effective_fps': 15e6 / (stamps[-1] - stamps[0])})
    assert len(clips) == 12 and len(used) == 192
    out = RUN / 'evaluation'
    write_lines(out / 'inference_records.jsonl', records)
    write_lines(out / 'reference_manifest.jsonl', scored)
    write_lines(out / 'clips.jsonl', clips)
    write_lines(out / 'assets.jsonl', [])
    effective_metrics = {k: dict(metrics[k]) for k in
                         ['fid', 'fvd', 'fid_a', 'lpips', 'dino', 'temporal', 'geometry']}
    effective_metrics['fid']['source'] = 'features from these validation pixels; no test-cache substitution'
    effective_metrics['fvd'].update({'clips_per_condition': 12, 'total_condition_clips': 12,
                                     'frames_covered_per_condition': 192,
                                     'source': 'features from the frozen validation clips'})
    effective_metrics['lpips'].update({'source': 'paired validation prediction/GT pixels',
                                       'aggregation': 'equal mean of the two per-scene frame means'})
    effective_metrics['dino']['aggregation'] = 'equal mean of the two per-scene frame means'
    effective_metrics['temporal']['clips'] = 'same12 fixed16-frame validation FVD clips,15 adjacent pairs per clip'
    protocol = {
        'name': 'self_rollout_independent_validation_shared512_v1',
        'status': 'reference_and_scoring_contract_frozen_before_trained_model_predictions',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'purpose': 'Independent fixed-checkpoint curves using the existing common 512 inference and seven metric definitions',
        'formal_training_started': False, 'training_resolution_unchanged_wh': [1024, 576],
        'inference': shared['inference'],
        'metric_contract_source': {'path': str(METRICS), 'sha256': sha(METRICS)},
        'inference_contract_source': {'path': str(SHARED), 'sha256': sha(SHARED)},
        'metric_weights': metrics['weights'], 'metric_software': metrics['software'],
        'metrics': effective_metrics,
        'dataset_specific_overrides': {
            'scenes': sorted({r['scene'] for r in records}), 'logs': sorted({r['log_token'] for r in records}),
            'real_frames': 227, 'scored_frames': 219, 'scored_frames_per_scene': dict(Counter(r['scene'] for r in scored)),
            'condition': '30k none only', 'clips_per_condition': 12, 'clip_frames': 16,
            'aggregation': 'FID/FVD pool complete validation set; LPIPS/DINO equal mean of the two per-scene means; Temporal equal clip mean',
            'FID-A*': {'value': None, 'reason': 'No inserted assets'},
            'Geometry': {'value': None, 'reason': 'Protocol is restricted to inserted vehicles, absent in these data'},
            'source_cache_policy': 'No test-set feature cache is substituted; reuse requires same actual validation pixels and metric identities',
        },
        'checkpoint_policy': {
            'S1_main': 10000, 'S1_recorded_steps': [0, 250, 500, 1000, 1500, 2500, 5000, 7500, 10000],
            'S1_inference': ['A0'], 'B_main': 1500, 'B_recorded_steps': [0, 250, 500, 1000, 1500],
            'B_inference': ['A0', 'A3'], 'B_step0': 'same qualified pure S1 checkpoint for both branches',
            'test_used_for_checkpoint_selection': False, 'best_validation_checkpoint_substituted_for_main': False,
        },
        'scope': 'Two independent logs with 9.9 and 8.9 seconds; no inserted assets or 5k coverage. Validation values are not test scores.',
        'old_1024_protocol': 'Preserved separately; resized 1024 predictions cannot serve as native 512 predictions',
        'source_files': {str(f): sha(f) for f in [source, AUDIT / 'validation_audit.json', AUDIT / 'validation_clip_candidates.jsonl', Path(__file__)]},
        'files': {str(f.relative_to(RUN)): sha(f) for f in sorted(out.glob('*.jsonl'))},
        'predictions_available': False, 'runtime_scoring_adapter_validated': False,
    }
    (out / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'records': len(records), 'scored': len(scored), 'clips': len(clips),
                      'protocol_sha256': sha(out / 'protocol.json'), 'predictions_available': False}))


if __name__ == '__main__':
    main()
