#!/usr/bin/env python3
"""Wait for independent instance verification and render all curves on CPU."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'audit/instance_plot_status.json'
SCRIPT = ROOT / 'scripts/plot_instance_curves.py'
IMAGE = 'sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624'
ENV = '/mnt/ojc/miniconda3/envs/dh_moe'

def update(status, **extra):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps({'status': status, 'pid': os.getpid(),
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra}, indent=2) + '\n')
    temporary.replace(STATE)

def main():
    lock = (ROOT / 'runs/instance_plot_finalizer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    script_sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    try:
        while True:
            status = json.loads((ROOT / 'audit/instance_completion_status.json').read_text())
            if status['status'] == 'failed':
                raise RuntimeError(f'Instance verification failed: {status}')
            if status['status'] == 'complete':
                break
            update('waiting_for_verified_instances', expected_instances=33, plot_script_sha256=script_sha)
            time.sleep(30)
        if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != script_sha:
            raise RuntimeError('Plot script changed while waiting; restart after review')
        command = ['docker', 'run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL',
            '--security-opt=no-new-privileges', '--user', f'{os.getuid()}:{os.getgid()}',
            '--mount', f'type=bind,src={ENV},dst={ENV},readonly',
            '--mount', f'type=bind,src={ROOT},dst={ROOT}',
            '-e', f'MPLCONFIGDIR={ROOT}/cache/mpl', '-e', f'TMPDIR={ROOT}/cache/tmp',
            '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'OMP_NUM_THREADS=2', '-e', 'OPENBLAS_NUM_THREADS=2',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
            '--entrypoint', f'{ENV}/bin/python', IMAGE, str(SCRIPT)]
        update('plotting_CPU', command=command, plot_script_sha256=script_sha)
        with (ROOT / 'logs/instance_curves_final.log').open('w') as log:
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt_path = ROOT / 'reports/instances_v1/curves/receipt.json'
        receipt = json.loads(receipt_path.read_text())
        if receipt['status'] != 'passed' or receipt['instances'] != 33 or receipt['plot_script_sha256'] != script_sha:
            raise ValueError('Instance curve receipt is not complete')
        report_path = ROOT / 'reports/实例区域诊断结果.md'
        report = report_path.read_text()
        marker = '## 全部实例的时间曲线'
        if marker in report:
            raise ValueError('Curve section already present; refusing duplicate append')
        report += '\n' + marker + '\n\n' + (
            '[全部33个instance曲线索引](instances_v1/curves/README.md)逐一链接5k/30k两列分面的六行时间曲线：'
            'R/G/B区域均值、Sobel纹理强度、相对GT的边界梯度MAE，以及可见面积与事件轴。'
            'input、GT与A0–A3配色固定，零可见处指标断线，前四帧启动区用灰色阴影标出；不插值、不平滑、不挑选instance。\n\n'
            '曲线直接读取已经通过独立验收的逐帧JSONL，没有重新计算指标。GT是外观参考，不能把差值视为资产身份监督；'
            '边界由渲染mask定义，Sobel纹理受对比度与模糊影响，均按代理量解释。'
            f'绘图脚本SHA为`{script_sha}`，源文件、图像SHA与逐轨迹N/A位置见[绘图回执](instances_v1/curves/receipt.json)。\n')
        report_path.write_text(report)
        update('complete', instances=33, plot_script_sha256=script_sha,
               receipt=str(receipt_path), report=str(report_path), GPU_requested=False,
               NVIDIA_VISIBLE_DEVICES='void')
    except BaseException as error:
        update('failed', error=repr(error), plot_script_sha256=script_sha)
        raise

if __name__ == '__main__':
    main()
