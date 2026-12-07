"""Freeze shared sample/clip identities before reading new metric results."""
from pathlib import Path
import collections
import datetime
import hashlib
import json

ROOT = Path('/mnt/ojc/workplace2/dh_unified_eval')
HISTORY = ROOT.parent/'dh_history_rollout'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False).encode()).hexdigest()


def main():
    target = ROOT/'configs/core_metrics_v1.json'
    if target.exists():
        raise FileExistsError('A frozen protocol already exists; use a new version')
    manifest = ROOT/'data/common_long_test_candidate_v1.jsonl'
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    physical = collections.defaultdict(list)
    for row in rows:
        physical[(row['sequence_id'], row['frame_index'])].append(row)
    assert all(len(g)==4 and len({(x['sample_data_token'], x['timestamp_us'],
        x['file_sha256']['gt']) for x in g})==1 for g in physical.values())
    refs = sorted([r for r in rows if r['reconstruction_step']==30000 and r['edit_mode']=='none'],
                  key=lambda r:(r['sequence_id'],r['frame_index']))
    sequences = collections.defaultdict(list)
    for row in refs:
        sequences[row['sequence_id']].append(row)
    clips, gaps, segments = [], [], []
    for sequence, frames in sequences.items():
        assert [x['frame_index'] for x in frames] == list(range(len(frames)))
        parts = [[]]
        for frame in frames[4:]:
            if parts[-1] and frame['timestamp_us']-parts[-1][-1]['timestamp_us']>125000:
                gaps.append(dict(sequence_id=sequence, position=frame['frame_index'],
                    gap_us=frame['timestamp_us']-parts[-1][-1]['timestamp_us']))
                parts.append([])
            parts[-1].append(frame)
        for part in parts:
            segments.append(dict(sequence_id=sequence, first=part[0]['frame_index'],
                last=part[-1]['frame_index'], count=len(part), dropped_tail=len(part)%16))
            for offset in range(0, len(part)-15, 16):
                block=part[offset:offset+16]
                assert all(0<b['timestamp_us']-a['timestamp_us']<=125000 for a,b in zip(block,block[1:]))
                clips.append(dict(clip_id=f"{sequence}/start{block[0]['frame_index']:06d}",
                    scene=block[0]['scene'], log_token=block[0]['log_token'], camera=block[0]['camera'],
                    frame_ids=[f"{x['sequence_id']}/{x['frame_index']:06d}" for x in block],
                    sample_data_tokens=[x['sample_data_token'] for x in block],
                    timestamps_us=[x['timestamp_us'] for x in block],
                    effective_fps=15e6/(block[-1]['timestamp_us']-block[0]['timestamp_us'])))
    clipfile=ROOT/'data/common_clips16_v1.jsonl'
    clipfile.write_text(''.join(json.dumps(c,ensure_ascii=False,sort_keys=True)+'\n' for c in clips))
    fvd=ROOT.parent/'dh_scene/code/fvd_metrics.py'
    cfg=dict(version='shared_saved_rgb_core3_v1', status='three_definitions_frozen_other_four_unresolved',
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        allowed_metrics=['FID','FVD','FID-A*','LPIPS','DINO','Temporal','Geometry'],
        implemented_metrics=['FID','FVD','LPIPS'], unresolved_metrics=['FID-A*','DINO','Temporal','Geometry'],
        manifest=str(manifest), manifest_sha256=sha(manifest), burn_in=4,
        expected_frames_per_condition=sum(r['frame_index']>=4 for r in refs), size_wh=[1024,576],
        image_protocol='Recorded RGB PNG uint8; Pillow BILINEAR resize 1024x576, no crop, identical for all methods and GT; never reuse old pre-PNG float scores',
        reference='Identical GT bytes for the same physical exposure across all four conditions verified',
        main_condition=dict(step=30000,edit='multi',selection='Fixed before observing new unified metric scores'),
        additional_conditions=['5000_none','5000_multi','30000_none'],
        fid=dict(version='0.4.0',feature='inception-v3-compat/2048',
            weights='/mnt/ojc/workplace2/dh_scene/models/inception.pt',
            weights_sha256='6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2', batch_size=8,
            internal_resize='torch-fidelity TensorFlow-compatible bilinear 299x299',
            normalization='internal (x-128)/128', aggregation='Pooled 683 exposure vectors per condition',
            covariance_ddof=1,statistics='float64; unchanged torch_fidelity.metric_fid.fid_statistics_to_metric'),
        fvd=dict(weights='/mnt/ojc/workplace2/dh_scene/models/i3d_torchscript.pt',
            weights_sha256='bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2',
            implementation=str(fvd),implementation_sha256=sha(fvd),
            features='400-dimensional I3D pre-softmax temporal-mean logits',
            detector_kwargs=dict(rescale=True,resize=True,return_features=True),frames=16,clips=len(clips),
            covariance_ddof=1,distance='Reuse existing dh_scene fvd_metrics.frechet, float64 exact low-rank sample-covariance identity',
            temporal_sampling='After first four exposures, split at gaps >125000us; nonoverlapping 16-frame blocks per segment; no interpolation, padding or repetition; identical tails excluded',
            effective_fps_range=[min(c['effective_fps'] for c in clips),max(c['effective_fps'] for c in clips)],
            aggregation='Pooled clips per condition; three independent logs, within-log clips correlated'),
        lpips=dict(backbone='/mnt/ojc/models/torch_cache/hub/checkpoints/vgg16-397923af.pth',
            backbone_sha256='397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0',
            calibration_sha256='a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868',
            net='vgg',version='0.1',spatial=False,normalization='uint8 / 127.5 - 1, float32',
            clipping='No LPIPS score clipping',aggregation='Mean of three scene means; retain all paired per-frame scores'),
        clip_manifest=str(clipfile),clip_manifest_sha256=sha(clipfile),prediction_families={},
        code_sha256=sha(ROOT/'code/core_metrics.py'))
    for name, root, protocol in [('official',HISTORY/'runs/long_v1',HISTORY/'configs/protocol_v1.json'),
            ('trained',HISTORY/'trained_baseline/runs/long_v1',HISTORY/'trained_baseline/configs/inference_v1.json')]:
        p=json.loads(protocol.read_text())
        cfg['prediction_families'][name]=dict(root=str(root),model_sha256=p['model_sha256'],
            protocol_path=str(protocol),protocol_canonical_sha256=canonical(p),
            manifest_sha256=sha(HISTORY/'audit/data_long_v1_frames.jsonl'))
    for key in ['fid','fvd']:
        assert sha(cfg[key]['weights'])==cfg[key]['weights_sha256']
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    audit=dict(status='passed',clips=len(clips),clip_frames=len(clips)*16,quality_frames=cfg['expected_frames_per_condition'],
        gaps=gaps,segments=segments,clipping_from_metric_scores=False,manifest_sha256=sha(manifest),
        clip_manifest_sha256=sha(clipfile),protocol_sha256=sha(target),builder_sha256=sha(__file__))
    (ROOT/'data/clip_audit_v1.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    main()
