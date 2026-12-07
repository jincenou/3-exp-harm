#!/usr/bin/env python3
"""Check the downloadable ZIP against the independently verified package."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'exports/presentation_white_download_v1'
ARCHIVE = ROOT/'exports/历史反馈实验_白底视频图片.zip'
AUDIT = ROOT/'audit/white_media_download_independent/receipt.json'
PREFIX = '历史反馈实验_白底视频图片'


def digest(handle):
    value = hashlib.sha256()
    for block in iter(lambda: handle.read(2**20),b''):
        value.update(block)
    return value.hexdigest()


def sha(path):
    with path.open('rb') as handle:
        return digest(handle)


def main():
    prior = json.loads(AUDIT.read_text())
    assert prior['complete'] and prior['status'] == 'passed'
    expected = {r['file']:r for r in prior['files']}
    actual = {str(p.relative_to(PACKAGE)):p for p in PACKAGE.rglob('*') if p.is_file()}
    assert set(expected) == set(actual) and len(expected) == 31
    members = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        infos = archive.infolist()
        assert len(infos) == len({i.filename for i in infos}) == 31
        names = set()
        for info in infos:
            path = PurePosixPath(info.filename)
            assert not info.is_dir() and not path.is_absolute()
            assert path.parts[0] == PREFIX and len(path.parts) >= 2
            assert '..' not in path.parts and '.' not in path.parts
            assert '\\' not in info.filename and ':' not in info.filename
            assert not info.flag_bits & 1
            assert ((info.external_attr >> 16) & 0o170000) != 0o120000
            relative = str(PurePosixPath(*path.parts[1:]))
            assert relative in expected
            names.add(relative)
            with archive.open(info) as handle:
                archived_digest = digest(handle)
            source_digest = sha(actual[relative])
            assert archived_digest == source_digest == expected[relative]['target_sha256']
            assert info.file_size == actual[relative].stat().st_size
            members.append({'member':info.filename,'sha256':archived_digest,'size_bytes':info.file_size,'crc32':f'{info.CRC:08x}'})
        assert names == set(expected)
    result={'complete':True,'status':'passed','updated_utc':datetime.now(timezone.utc).isoformat(),
        'archive':str(ARCHIVE),'size_bytes':ARCHIVE.stat().st_size,'sha256':sha(ARCHIVE),
        'member_count':31,'safe_member_paths':True,'all_crc_passed':True,
        'all_file_hashes_match_independently_verified_download_files':True,
        'members':members,'audit_script_sha256':sha(Path(__file__))}
    output=AUDIT.parent/'package_receipt.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    prior['zip_validation']={k:v for k,v in result.items() if k!='members'}
    prior['zip_validation']['package_receipt_sha256']=sha(output)
    AUDIT.write_text(json.dumps(prior,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['members','audit_script_sha256']},ensure_ascii=False))


if __name__ == '__main__':
    main()
