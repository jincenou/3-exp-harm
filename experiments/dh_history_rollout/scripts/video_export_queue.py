#!/usr/bin/env python3
"""Two-worker CPU video queue, gated on authoritative inference completion."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from history_protocol import atomic_json, read_groups, sha256_file


ROOT=Path(__file__).resolve().parents[1]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def jobs():
    result=[]
    for name,manifest in [('val_v1',ROOT/'audit/data_val_matched_frames.jsonl'),
                          ('long_v1',ROOT/'audit/data_long_v1_frames.jsonl')]:
        groups=read_groups(manifest)
        for sequence in sorted({key[0] for key in groups}):
            conditions=[{'key':list(key),'frames':len(rows)} for key,rows in groups.items() if key[0]==sequence]
            for kind in ['main','diagnostic']:
                output=ROOT/'videos'/name/kind
                receipt=Path('receipts')/f'{sequence}.json'
                script='make_videos.py' if kind=='main' else 'make_diagnostic_videos.py'
                command=[str(ROOT/'run.sh'),f'scripts/{script}','--manifest',str(manifest),
                         '--predictions',str(ROOT/'runs'/name),'--output',str(output),
                         '--sequence',sequence,'--receipt-name',str(receipt)]
                result.append({'id':f'{name}/{kind}/{sequence}','dataset':name,'kind':kind,'sequence':sequence,
                    'manifest':str(manifest),'manifest_sha256':sha256_file(manifest),'conditions':conditions,
                    'receipt':str(output/receipt),'command':command,'status':'pending'})
    return result


def readiness(job):
    branches=['A0','A1','A2','A3'] if job['kind']=='main' else ['A3','clean','sham','perturb']
    for condition in job['conditions']:
        seq,step,edit=condition['key']
        for branch in branches:
            path=ROOT/'runs'/job['dataset']/seq/f'step{step}'/edit/branch/'summary.json'
            if not path.exists():
                return False
            summary=json.loads(path.read_text())
            if summary.get('status','').startswith('failed'):
                raise RuntimeError(f'Inference branch failed: {path}')
            if summary.get('status')!='complete':
                return False
    return True


def checked_receipts(job):
    path=Path(job['receipt'])
    if not path.exists():
        return None
    receipts=json.loads(path.read_text())
    expected={tuple(c['key']) for c in job['conditions']}
    if {tuple(r['key']) for r in receipts}!=expected:
        raise ValueError(f'Video receipt coverage differs from manifest: {path}')
    for receipt in receipts:
        if receipt['manifest_sha256']!=job['manifest_sha256'] or sha256_file(receipt['file'])!=receipt['sha256']:
            raise ValueError(f'Video artifact identity changed: {path}')
        if receipt['decoded_frames']!=receipt['physical_exposures']+1 or receipt['maximum_timestamp_error_seconds']>.0015:
            raise ValueError(f'Video timestamp/count validation failed: {path}')
        if job['kind']=='diagnostic':
            witness=receipt['history_witness']
            if sha256_file(witness['file'])!=witness['sha256'] or receipt['difference_display']['gain']!=8:
                raise ValueError('Diagnostic witness or fixed difference gain changed')
        # Pin the live inference journals/headers to the versions shown in video.
        seq,step,edit=receipt['key']
        for branch,identity in receipt['method_provenance'].items():
            base=ROOT/'runs'/job['dataset']/seq/f'step{step}'/edit/branch
            for name in ['run.json','summary.json','predictions.jsonl']:
                field=(name+'_sha256') if job['kind']=='diagnostic' else {
                    'run.json':'run_sha256','summary.json':'summary_sha256','predictions.jsonl':'predictions_sha256'}[name]
                if sha256_file(base/name)!=identity[field]:
                    raise ValueError(f'Inference source changed after video export: {base/name}')
    return receipts


def write_index(job_list):
    receipts=[]
    for job in job_list:
        if job['status']=='complete':
            for r in checked_receipts(job):
                receipts.append({'dataset':job['dataset'],'kind':job['kind'],**r})
    atomic_json(ROOT/'videos/all_receipts.json',{'updated_utc':now(),'complete':all(j['status']=='complete' for j in job_list),
        'planned_sequence_jobs':len(job_list),'completed_sequence_jobs':sum(j['status']=='complete' for j in job_list),
        'videos':receipts})
    lines=['# 历史来源与局部扰动对比视频','',
        '视频按真实曝光时间戳播放；编码时基为 1ms，每个曝光只占一个视频帧。最后一张曝光按相邻间隔中位数停留，另有 1ms 的重复结束标记。逐帧 PTS、视频 SHA 与源日志身份均记录在 receipt.json。','',
        'main 为 input、GT、A0、A1、A2、A3 六面板。diagnostic 为 input、clean、perturb、绝对 RGB 差分四面板；差分统一放大 8 倍并裁剪到 8-bit 显示范围，不使用自适应调色。','',
        '诊断视频中的黄色框只是当前画面同一图像坐标的参考框，不是经光流对齐的区域。实际扰动发生在历史帧 t−1；每段另附 history_intervention.png，展示实际输入的原始/受扰历史与放大 patch。视频标注原受扰历史图是否已退出四帧缓存，不能仅凭差分持续存在断言质量恶化。','',
        'val_v1 是短验证窗口，仅用于短时诊断；long_v1 包含三个 test 场景及一个 train 场景，研究划分沿用 manifest。scene-1081 是训练域展示。','',
        '| 数据 | 类型 | 场景/条件 | 视频 | 历史扰动证据 |','| --- | --- | --- | --- | --- |']
    for r in receipts:
        seq,step,edit=r['key'];path=Path(r['file']).relative_to(ROOT/'videos')
        witness='—'
        if r['kind']=='diagnostic':
            p=Path(r['history_witness']['file']).relative_to(ROOT/'videos');witness=f'[原/扰历史与 patch]({p})'
        lines.append(f"| {r['dataset']} | {r['kind']} | {seq} / {step} / {edit} | [MP4]({path}) | {witness} |")
    pending=[j['id'] for j in job_list if j['status']!='complete']
    lines.extend(['','当前已完成 '+str(len(receipts))+' 段视频。'])
    if pending:
        lines.extend(['','尚未完成的序列任务：','']+[f'- {name}' for name in pending])
    (ROOT/'videos/README.md').write_text('\n'.join(lines)+'\n')


def main():
    os.chdir(ROOT)
    (ROOT/'videos').mkdir(exist_ok=True)
    with (ROOT/'videos/.export_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job_list=jobs();active={};last_print=0
        for job in job_list:
            if checked_receipts(job) is not None:
                job['status']='complete'
        state_path=ROOT/'videos/queue_state.json'
        while True:
            changed=False
            for job_id,(process,log) in list(active.items()):
                code=process.poll()
                if code is None:
                    continue
                job=next(j for j in job_list if j['id']==job_id)
                log.close();job['returncode']=code;job['finished_utc']=now()
                job['status']='complete' if code==0 else 'failed'
                if code==0 and checked_receipts(job) is None:
                    raise RuntimeError('Video worker exited without its receipt')
                del active[job_id];changed=True
            for job in job_list:
                if len(active)>=2:
                    break
                if job['status']!='pending' or not readiness(job):
                    continue
                log_path=ROOT/'logs/video_export'/job['dataset']/job['kind']/f"{job['sequence']}.log"
                log_path.parent.mkdir(parents=True,exist_ok=True)
                log=log_path.open('w')
                process=subprocess.Popen(job['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                job.update(status='running',pid=process.pid,started_utc=now(),log=str(log_path))
                active[job['id']]=(process,log);changed=True
            status='complete' if all(j['status']=='complete' for j in job_list) else 'running'
            if not active and any(j['status']=='failed' for j in job_list):
                status='failed'
            atomic_json(state_path,{'pid':os.getpid(),'updated_utc':now(),'status':status,'maximum_parallel_workers':2,'jobs':job_list})
            if changed or time.monotonic()-last_print>=30:
                print(json.dumps({'pid':os.getpid(),'status':status,'complete':sum(j['status']=='complete' for j in job_list),
                    'running':len(active),'pending':sum(j['status']=='pending' for j in job_list)},ensure_ascii=False),flush=True)
                last_print=time.monotonic()
            if changed or status!='running':
                write_index(job_list)
            if status!='running':
                if status=='failed':
                    raise SystemExit(1)
                break
            time.sleep(5)


if __name__=='__main__':
    main()
