"""Freeze audited releases and explicit semantic exclusions into pilot indices."""
import hashlib
import json
from pathlib import Path
from audit import ROOT,DATA,summary,readlines,save

def main():
    folder=ROOT/'audit'
    decisions=json.loads((folder/'semantic_decisions.json').read_text())
    excluded=decisions['excluded']
    report=json.loads((folder/'inventory.json').read_text())
    assert report['unreadable_or_hash_mismatch_pairs']==0
    rejected=[];retained=[]
    for split in ('train','val','test'):
        path=folder/f'{split}.jsonl';raw=folder/f'raw_{split}.jsonl'
        if not raw.exists():raw.write_bytes(path.read_bytes())
        rows=readlines(raw)
        selected=[]
        for row in rows:
            bad=set(row['instance_tokens'])&set(excluded)
            if bad:rejected.append(dict(record=row,reasons={t:excluded[t] for t in bad}))
            else:selected.append(row)
        path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in selected))
        retained.extend(selected)
        report['splits'][split]=summary(selected)
    save('exclusions.json',rejected)
    report['before_semantic_exclusions']=summary(sum([readlines(folder/f'raw_{s}.jsonl') for s in ('train','val','test')],[]))
    report['selected']=summary(retained)
    report['semantic_exclusions']=dict(records=len(rejected),instances=excluded,
        policy='Exclude every view/version containing this instance from the pilot; source release untouched')
    report['manifest_sha256']={s:hashlib.sha256((folder/f'{s}.jsonl').read_bytes()).hexdigest() for s in ('train','val','test')}
    all_scenes=json.loads(Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json').read_text())
    names={r['scene'] for r in retained}
    mapping={r['name']:r['log_token'] for r in all_scenes if r['name'] in names}
    assert set(mapping)==names
    logs={s:{mapping[r['scene']] for r in retained if r['split']==s} for s in ('train','val','test')}
    assert not (logs['train']&logs['val'] or logs['train']&logs['test'] or logs['val']&logs['test'])
    report.update(independent_logs=len(set(mapping.values())),split_logs={s:sorted(v) for s,v in logs.items()},cross_split_log_leaks=0)
    save('scene_logs.json',mapping)
    windows=readlines(DATA/'new/indexes/windows.jsonl')
    valid=[w for w in windows if not set(w['instance_tokens'])&set(excluded)]
    report['retained_temporal']=dict(windows=len(valid),multi_frame_windows=sum(w['length']>=2 for w in valid),
        four_history_camera_frames=sum(max(0,w['length']-4)*6 for w in valid),
        window_protocol='Same scene/camera/instance set, actual timestamps, no interpolated history')
    report['visual_review']=dict(reviewed_instances=197,views_per_instance=1,additional_scene_previews=42,
        scope='Largest visible-support crop for each of 197 inserted instances, plus scene overview and dark/unedited samples',
        detected_heading_mismatches=8,body_type_mismatch_instances=1,full_population_semantic_mismatch_count='unknown',
        other_observations='Appearance, scale, contact height and imperfect asset identity remain; this is a pilot, not fully clean dense correspondence')
    keep={r['exposure_id'] for r in retained}
    (folder/'visual_ids.json').write_text(json.dumps([i for i in json.loads((folder/'visual_ids.json').read_text()) if i in keep],indent=2)+'\n')
    save('inventory.json',report)
    print(json.dumps(dict(selected=report['selected']['records'],splits={s:r['records'] for s,r in report['splits'].items()},excluded=len(rejected))))

if __name__=='__main__':main()
