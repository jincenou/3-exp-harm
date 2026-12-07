#!/usr/bin/env python3
"""Package the finalized viewing files, with archive CRC and SHA verification."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'exports/presentation_white_download_v1'
DEST = ROOT / 'exports/历史反馈实验_白底视频图片.zip'
AUDIT = ROOT / 'audit/white_media_package_v1.json'


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def main():
    files = sorted(p for p in SOURCE.rglob('*') if p.is_file())
    counts = {suffix: sum(p.suffix == suffix for p in files)
              for suffix in ('.mp4', '.png', '.txt')}
    assert counts == {'.mp4': 11, '.png': 19, '.txt': 1}, counts
    assert len(files) == 31 and not any(p.is_symlink() for p in files)
    assert not DEST.exists(), 'Refusing to overwrite a delivered archive'
    temporary = DEST.with_suffix('.zip.partial')
    assert not temporary.exists()
    entries = []
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_STORED) as archive:
        for p in files:
            name = str(Path(DEST.stem) / p.relative_to(SOURCE))
            with p.open('rb') as stream:
                sha = digest(stream)
            archive.write(p, name)
            entries.append({'name': name, 'source': str(p),
                            'bytes': p.stat().st_size, 'sha256': sha})
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [entry['name'] for entry in entries]
        for entry in entries:
            with archive.open(entry['name']) as stream:
                assert digest(stream) == entry['sha256'], entry['name']
    temporary.rename(DEST)
    with DEST.open('rb') as stream:
        sha = digest(stream)
    receipt = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'archive': str(DEST), 'bytes': DEST.stat().st_size, 'sha256': sha,
               'file_counts': counts, 'crc_and_member_sha_verified': True,
               'entries': entries}
    AUDIT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'entries'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
