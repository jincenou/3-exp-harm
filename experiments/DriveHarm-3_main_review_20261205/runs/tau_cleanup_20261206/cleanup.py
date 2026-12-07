"""Explicit, audited cleanup of retired timestep demos and engineering outputs."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat

BASE = Path('/mnt/ojc/workplace2')
MAIN = BASE / 'DriveHarm-3_main_review_20261205'
HERE = Path(__file__).parent
LEGACY = [BASE / n for n in ('dh_tau', 'dh_quality_shift', 'dh_scene_tau')]
FINAL = [MAIN / 'runs' / n for n in (
    'tau_512x288_20261205', 'scene_type_512x288_20261205',
    'tau_alignment_review_20261205')]
ROOTS = LEGACY + FINAL + [MAIN / 'harmonizer_eval']
MEDIA = {'.png', '.jpg', '.jpeg', '.webp', '.mp4', '.webm', '.gif'}
FONT_ROOT = BASE / 'dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts'
SMOKE_REFERENCES = {
    BASE / 'dh_tau/audit/smoke_images/0_tau_250.png',
    BASE / 'dh_quality_shift/audit/smoke_images/0_tau250.png',
}

def inside(path, root):
    return path == root or root in path.parents

def dump(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def walk(root):
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in list(dirs):
            path = Path(parent) / name
            if path.is_symlink():
                yield path
                dirs.remove(name)
        for name in files:
            yield Path(parent) / name

def metadata(path):
    s = path.lstat()
    result = dict(path=str(path), size=s.st_size, inode=s.st_ino,
                  device=s.st_dev, mtime_ns=s.st_mtime_ns,
                  mode=s.st_mode, links=s.st_nlink, blocks=s.st_blocks)
    if stat.S_ISLNK(s.st_mode):
        result['target'] = os.readlink(path)
    return result

def category(p):
    # The native 512 runs, manifests, features and all active evaluator code stay intact.
    if not any(inside(p, r) for r in LEGACY):
        return None
    if p in SMOKE_REFERENCES or inside(p, FONT_ROOT):
        return None
    runtime = BASE / 'dh_tau/review/20261202_tau_v1/runtime'
    if inside(p, runtime):
        # Retain fonts and their license records used by other experiment exporters.
        rel = p.relative_to(runtime).as_posix()
        if rel.startswith('sysroot/usr/share/doc/fonts-'):
            return None
        if rel in ('isolated_debs_receipt.json', 'package_receipt.json'):
            return None
        return 'retired_browser_runtime'
    page = BASE / 'dh_tau/review/20261202_tau_v2_fid/page'
    if inside(p, page):
        return 'retired_interactive_page'
    if inside(p, BASE / 'dh_tau/review') and p.suffix.lower() in MEDIA:
        return 'retired_browser_screenshots'
    # Preserve written diagnoses, source identities, receipts and scientific logs.
    for project in ('dh_quality_shift', 'dh_scene_tau'):
        if inside(p, BASE / project / 'review') and p.suffix.lower() in MEDIA:
            return 'retired_demo_images'
    for project in ('dh_tau', 'dh_quality_shift'):
        if inside(p, BASE / project / 'audit/smoke_images'):
            return 'superseded_smoke_images'
    for name in ('single_smoke', 'temporal_smoke'):
        if inside(p, BASE / 'dh_tau/runs' / name) and p.suffix.lower() in MEDIA:
            return 'superseded_smoke_images'
    for root in LEGACY:
        if not inside(p, root):
            continue
        for cache in ('mpl', 'tmp', 'triton'):
            if inside(p, root / 'cache' / cache):
                return 'rebuildable_scratch_cache'
        if '__pycache__' in p.relative_to(root).parts:
            return 'python_bytecode'
    return None

def needs_hash(p):
    if p.is_symlink():
        return False
    if any(inside(p, r) for r in FINAL + [MAIN / 'harmonizer_eval']):
        return True
    if inside(p, FONT_ROOT) or p in SMOKE_REFERENCES:
        return True
    for r in LEGACY:
        if not inside(p, r):
            continue
        rel = p.relative_to(r)
        if len(rel.parts) == 1 or rel.parts[0] in ('code', 'manifests', 'reports', 'audit'):
            return True
        if rel.parts[:2] in (('fid', 'code'), ('fid', 'reports'), ('fid', 'audit')):
            return True
    return False

def prepare():
    assert not (HERE / 'deletion_complete.json').exists(), 'Already applied'
    plan = []
    hashes = []
    count = 0
    with gzip.open(HERE / 'before_files.jsonl.gz', 'wt', encoding='utf-8') as out:
        for root in ROOTS:
            for p in walk(root):
                entry = metadata(p)
                reason = category(p)
                if reason:
                    entry['reason'] = reason
                    if not p.is_symlink():
                        entry['sha256'] = digest(p)
                    plan.append(entry)
                elif needs_hash(p):
                    hashes.append(dict(path=str(p), sha256=digest(p)))
                out.write(json.dumps(entry, ensure_ascii=False) + '\n')
                count += 1
    dump('deletion_plan.json', plan)
    dump('protected_sha256.json', hashes)
    grouped = defaultdict(lambda: {'files': 0, 'logical_bytes': 0})
    for e in plan:
        grouped[e['reason']]['files'] += 1
        grouped[e['reason']]['logical_bytes'] += e['size']
    info = dict(status='prepared', roots=list(map(str, ROOTS)),
                scanned_entries=count, protected_hashes=len(hashes),
                deletion_entries=len(plan), categories=dict(grouped),
                logical_bytes=sum(e['size'] for e in plan),
                plan_sha256=digest(HERE / 'deletion_plan.json'),
                protected_policy='Retain formal predictions, scientific features, datasets, weights, source code, final reports and their evidence.')
    dump('plan_summary.json', info)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)

def same_metadata(a, b):
    return all(a.get(k) == b.get(k) for k in
               ('size', 'inode', 'device', 'mtime_ns', 'mode', 'target'))

def apply():
    assert not (HERE / 'deletion_complete.json').exists(), 'Already applied'
    summary = json.loads((HERE / 'plan_summary.json').read_text())
    assert digest(HERE / 'deletion_plan.json') == summary['plan_sha256']
    plan = json.loads((HERE / 'deletion_plan.json').read_text())
    # Check the whole plan before deleting the first file; do not follow symlinks.
    for e in plan:
        p = Path(e['path'])
        assert category(p) == e['reason'], p
        assert same_metadata(e, metadata(p)), f'Changed: {p}'
        if 'sha256' in e:
            assert digest(p) == e['sha256'], p
    deleted = 0
    unlinked_blocks = 0
    parents = set()
    with (HERE / 'deletion_journal.jsonl').open('x') as out:
        for e in plan:
            p = Path(e['path'])
            current = metadata(p)
            assert same_metadata(e, current), f'Changed while applying: {p}'
            if current['links'] == 1:
                unlinked_blocks += current['blocks'] * 512
            p.unlink()
            out.write(json.dumps(e, ensure_ascii=False) + '\n')
            out.flush()
            deleted += 1
            for parent in p.parents:
                if parent in LEGACY:
                    break
                parents.add(parent)
    pruned = []
    for p in sorted(parents, key=lambda x: len(x.parts), reverse=True):
        if p.is_symlink():
            continue
        try:
            p.rmdir()
            pruned.append(str(p))
        except OSError:
            pass
    dump('deletion_complete.json', dict(status='complete', deleted_entries=deleted,
        logical_bytes=summary['logical_bytes'], last_link_allocated_bytes=unlinked_blocks,
        removed_empty_dirs=pruned, plan_sha256=summary['plan_sha256']))
    print('Deleted', deleted, 'entries; last-link allocated bytes', unlinked_blocks, flush=True)

def verify():
    plan = json.loads((HERE / 'deletion_plan.json').read_text())
    deleted = {e['path'] for e in plan}
    errors = []
    preserved = 0
    with gzip.open(HERE / 'before_files.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            e = json.loads(line)
            p = Path(e['path'])
            if e['path'] in deleted:
                if os.path.lexists(p): errors.append(f'Still exists: {p}')
            else:
                if not os.path.lexists(p) or not same_metadata(e, metadata(p)):
                    errors.append(f'Protected file changed: {p}')
                preserved += 1
    hashes = json.loads((HERE / 'protected_sha256.json').read_text())
    for e in hashes:
        p = Path(e['path'])
        if not p.is_file() or digest(p) != e['sha256']:
            errors.append(f'Hash mismatch: {p}')
    result = dict(status='passed' if not errors else 'failed',
        retained_entries_unchanged=preserved, retained_sha256_verified=len(hashes),
        deleted_entries_absent=len(deleted), errors=errors)
    dump('verification.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    assert not errors

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'apply', 'verify'])
    args = parser.parse_args()
    globals()[args.action]()
