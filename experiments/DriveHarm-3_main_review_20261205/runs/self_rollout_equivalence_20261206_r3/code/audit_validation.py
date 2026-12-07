"""Audit existing validation membership and files; do not inspect sealed test RGB."""
from pathlib import Path
import concurrent.futures
import collections
import datetime
import hashlib
import json
from PIL import Image

RUN=Path(__file__).resolve().parents[1]
OLD=Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment/data')
REPO=RUN.parents[1]

def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

single_path=OLD/'single_frames.jsonl'
windows_path=OLD/'windows_W9.jsonl'
val_path=OLD/'holdout_val_baseline_v1.jsonl'
extension_path=OLD/'holdout_extension_candidate.jsonl'
test_path=REPO/'runs/seven_metrics_512x288_20261206/evaluation/evaluation_manifest.jsonl'
single=rows(single_path)
windows=rows(windows_path)
val=rows(val_path)
extension=rows(extension_path)
common_test=rows(test_path)
history_protocol_path=REPO/'runs/shared_long_512x288_20261205/protocol.json'
metric_protocol_path=REPO/'runs/seven_metrics_512x288_20261206/evaluation/protocol.yaml'
history_gap=json.loads(history_protocol_path.read_text())['inference']['history_max_gap_us']
video_gap=json.loads(metric_protocol_path.read_text())['fvd']['max_gap_us']
assert history_gap==200000 and video_gap==125000
train=single+[f for w in windows for f in w['frames']]
train_logs={x['log_token'] for x in train}
val_logs={x['log_token'] for x in val}
common_test_logs={x['log_token'] for x in common_test}
sealed=[x for x in extension if x['research_split']=='test']
sealed_logs={x['log_token'] for x in sealed}
violations=[]
overlaps={
    'train_val_log': sorted(train_logs & val_logs),
    'train_common_test_log': sorted(train_logs & common_test_logs),
    'val_common_test_log': sorted(val_logs & common_test_logs),
    'train_sealed_test_log': sorted(train_logs & sealed_logs),
    'val_sealed_test_log': sorted(val_logs & sealed_logs),
    'train_val_source_exposure': sorted({x['source_exposure_id'] for x in train} & {x['source_exposure_id'] for x in val}),
    'train_val_camera_timestamp': sorted({(x['camera'],x['timestamp_us']) for x in train} & {(x['camera'],x['timestamp_us']) for x in val}),
    'train_val_gt_file_sha256': sorted({x['file_sha256']['gt'] for x in train} & {x['file_sha256']['gt'] for x in val}),
}
for name,items in overlaps.items():
    if items:violations.append(name)
by_sequence=collections.defaultdict(list)
for x in val:by_sequence[x['sequence_id']].append(x)
sequences=[]
clips=[]
video_boundaries=[]
for name,seq in sorted(by_sequence.items()):
    seq.sort(key=lambda x:x['frame_index'])
    deltas=[b['timestamp_us']-a['timestamp_us'] for a,b in zip(seq,seq[1:])]
    next_errors=[a['frame_index'] for a,b in zip(seq,seq[1:]) if a['original_next']!=b['sample_data_token']]
    local={'sequence_id':name,'scene':seq[0]['scene'],'log_token':seq[0]['log_token'],
           'camera':seq[0]['camera'],'frames':len(seq),'scored_after_first_four':len(seq)-4,
           'duration_seconds':(seq[-1]['timestamp_us']-seq[0]['timestamp_us'])/1e6,
           'min_gap_us':min(deltas),'max_gap_us':max(deltas),'next_link_errors':next_errors,
           'edit_modes':sorted({r['edit_mode'] for r in seq}),
           'reconstruction_steps':sorted({r['reconstruction_step'] for r in seq})}
    if not (len(seq)>=100 and min(deltas)>0 and max(deltas)<=history_gap and not next_errors):
        violations.append('sequence_contract:'+name)
    if [r['frame_index'] for r in seq]!=list(range(len(seq))):
        violations.append('frame_indices:'+name)
    sequences.append(local)
    # History continuity and 16-frame video sampling have distinct frozen limits.
    # A 150 ms native-next interval does not reset A3, but no FVD/Temporal clip crosses it.
    segments=[]
    active=[]
    for row in seq[4:]:
        if active and row['timestamp_us']-active[-1]['timestamp_us']>video_gap:
            video_boundaries.append({'sequence':name,'before_frame':active[-1]['frame_index'],
                'after_frame':row['frame_index'],'gap_us':row['timestamp_us']-active[-1]['timestamp_us'],
                'original_next_matches':active[-1]['original_next']==row['sample_data_token']})
            segments.append(active);active=[]
        active.append(row)
    if active:segments.append(active)
    for segment in segments:
        for start in range(0,len(segment)-15,16):
            clip=segment[start:start+16]
            clips.append({'id':name+f"/start{clip[0]['frame_index']:06d}",
                'scene':clip[0]['scene'],'sequence_id':name,'quality':'30k','edit_mode':'none',
                'frame_indices':[r['frame_index'] for r in clip],
                'sample_data_tokens':[r['sample_data_token'] for r in clip],
                'timestamps_us':[r['timestamp_us'] for r in clip]})

files={}
for row in val:
    for role in ['input','gt']:
        path=row['paths'][role];digest=row['file_sha256'][role]
        if path in files and files[path]!=digest:raise RuntimeError('Conflicting hash:'+path)
        files[path]=digest

def inspect(item):
    path,expected=item
    actual=sha(path)
    with Image.open(path) as image:
        image.load()
        width,height=image.size
        mode=image.mode
    return {'path':path,'expected_sha256':expected,'actual_sha256':actual,
            'hash_matches':actual==expected,'size_wh':[width,height],'mode':mode,
            'decoded':True}

existing=RUN/'validation_files.json'
if existing.exists():
    inspected=json.loads(existing.read_text())
    assert {x['path']:x['expected_sha256'] for x in inspected}==files
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        inspected=list(pool.map(inspect,sorted(files.items())))
for f in inspected:
    if not f['hash_matches'] or f['size_wh']!=[1600,900] or f['mode']!='RGB':
        violations.append('file_contract:'+f['path'])
frozen=(RUN/'validation_manifest.jsonl')
frozen.write_bytes(val_path.read_bytes())
audit={
    'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'status':'passed_existing_data_scope' if not violations else 'failed',
    'violations':violations,
    'source_manifest_sha256':{str(p):sha(p) for p in [single_path,windows_path,val_path,extension_path,test_path]},
    'existing_protocol_sha256':{str(p):sha(p) for p in [history_protocol_path,metric_protocol_path]},
    'history_max_gap_us':history_gap,
    'FVD_Temporal_clip_max_gap_us':video_gap,
    'FVD_Temporal_clip_boundaries':video_boundaries,
    'candidate_video_clips':len(clips),
    'candidate_clip_frames':16,
    'candidate_clip_count_by_scene':dict(collections.Counter(x['scene'] for x in clips)),
    'gap_policy_correction':'The first audit applied the stricter 125 ms video-clip rule to entire A3 histories. Current audit uses the existing 200 ms history and 125 ms video-clip protocols separately, without relaxing either threshold.',
    'validation_manifest_sha256':sha(frozen),
    'training_single_conditions':len(single),
    'training_single_physical_exposures':len({x['physical_exposure_key'] for x in single}),
    'training_W9_conditions':len(windows),
    'training_W9_physical_windows':len({x['physical_window_id'] for x in windows}),
    'training_W9_scenes':len({x['scene'] for x in windows}),
    'training_W9_logs':len({x['log_token'] for x in windows}),
    'training_all_logs':sorted(train_logs),
    'validation_sequences':sequences,
    'validation_real_frames':len(val),
    'validation_scored_after_first_four':sum(x['scored_after_first_four'] for x in sequences),
    'validation_files_rehashed_and_decoded':len(inspected),
    'overlap_checks':overlaps,
    'sealed_test_metadata_only':True,
    'sealed_test_rgb_read':False,
    'sealed_test_frames':len(sealed),
    'scope':'Two existing CAM_FRONT sequences, 30k reconstruction, no inserted assets. No 5k/multi or longer sequence coverage claimed.',
    'eligible_for_independent_validation_in_this_scope':not violations,
    'new_training_started':False,
    'full_training_gate_opened':False,
    'checkpoint_selection_rule_changed':False,
    'scoring_protocol_frozen_by_this_audit':False,
    'pretraining_membership_of_public_Cosmos_weights':'not established by this local split audit',
}
(RUN/'validation_files.json').write_text(json.dumps(inspected,ensure_ascii=False,indent=2)+'\n')
(RUN/'validation_clip_candidates.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in clips))
(RUN/'validation_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(audit,ensure_ascii=False,indent=2))
if violations:raise SystemExit(1)
