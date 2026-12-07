"""Fetch author FVD resources concurrently; no environment installation."""
import asyncio
import hashlib
import json
from pathlib import Path
import time

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
STYLEGAN_REV = '3fecd69c602e1cda204357201461c0fb0a634909'
COMPARISON_REV = '33a5552c65e0125a1153dd17d511eac032dd5969'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


async def download(relative, url):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.download')
    started = time.monotonic()
    process = await asyncio.create_subprocess_exec(
        'curl', '--fail', '--location', '--retry', '3', '--retry-delay', '3',
        '--connect-timeout', '30', '--max-time', '1800', '--silent', '--show-error',
        '--output', str(temporary), url)
    code = await process.wait()
    if code:
        raise RuntimeError(f'Download failed ({code}): {url}')
    if temporary.stat().st_size == 0:
        raise ValueError(f'Empty download: {url}')
    temporary.replace(path)
    receipt = dict(path=str(path), url=url, bytes=path.stat().st_size,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   seconds=time.monotonic() - started)
    print(json.dumps(receipt), flush=True)
    return receipt


async def main():
    receipt_path = ROOT / 'audit/fvd_download.json'
    save(receipt_path, dict(status='running', stylegan_revision=STYLEGAN_REV,
                            comparison_revision=COMPARISON_REV))
    tasks = {
        'models/i3d_torchscript.pt': 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1',
        'vendor/fvd/stylegan_fvd.py': f'https://raw.githubusercontent.com/universome/stylegan-v/{STYLEGAN_REV}/src/metrics/frechet_video_distance.py',
        'vendor/fvd/stylegan_metric_utils.py': f'https://raw.githubusercontent.com/universome/stylegan-v/{STYLEGAN_REV}/src/metrics/metric_utils.py',
        'vendor/fvd/comparison_models.py': f'https://raw.githubusercontent.com/universome/fvd-comparison/{COMPARISON_REV}/compare_models.py',
        'vendor/fvd/comparison_fvd.py': f'https://raw.githubusercontent.com/universome/fvd-comparison/{COMPARISON_REV}/our_fvd.py',
        'vendor/fvd/README.md': f'https://raw.githubusercontent.com/universome/fvd-comparison/{COMPARISON_REV}/README.md',
        'vendor/fvd/google_fvd_reference.py': f'https://raw.githubusercontent.com/universome/fvd-comparison/{COMPARISON_REV}/their_fvd.py',
    }
    results = await asyncio.gather(*(download(path, url) for path, url in tasks.items()), return_exceptions=True)
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    save(receipt_path, dict(status='failed' if failures else 'downloaded',
        stylegan_revision=STYLEGAN_REV, comparison_revision=COMPARISON_REV,
        files=[result for result in results if not isinstance(result, BaseException)], failures=failures,
        source='Author StyleGAN-V conversion of the Google TF-Hub Kinetics-400 FVD network; not arbitrary I3D weights',
        runtime_validation='pending CPU synthetic forward; no test pixels accessed'))
    if failures:
        raise RuntimeError('; '.join(failures))


if __name__ == '__main__':
    asyncio.run(main())
