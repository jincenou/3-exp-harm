"""Verify retained content, deleted allowlist, navigation links and final assets."""
import datetime
import gzip
import hashlib
import json
import pathlib
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit

BASE=pathlib.Path('/mnt/ojc/workplace2')
HERE=pathlib.Path(__file__).parent
def read(name): return json.loads((HERE/name).read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

issues=[]
protected=read('protected_sha256.json')
for item in protected:
    p=BASE/item['path']
    if not p.is_file() or sha(p)!=item['sha256']:
        issues.append({'protected_content_mismatch':item['path']})
deleted={r['path'] for r in map(json.loads,gzip.open(HERE/'planned_deletions.jsonl.gz','rt'))}
for p in deleted:
    if (BASE/p).exists(): issues.append({'not_deleted':p})

after={r['path']:r for r in map(json.loads,gzip.open(HERE/'after_files.jsonl.gz','rt'))}
preserved=0
for r in map(json.loads,gzip.open(HERE/'before_files.jsonl.gz','rt')):
    if r['path'] in deleted: continue
    q=after.get(r['path'])
    if q is None:
        issues.append({'unexpected_missing_file':r['path']})
    elif any(r[k]!=q[k] for k in ['size','mtime_ns','device','inode']):
        issues.append({'unexpected_changed_file':r['path']})
    else:
        preserved+=1
inventory=read('after_inventory.json')
for s in inventory['symlinks']:
    if not s['exists']: issues.append({'broken_existing_link':s})
org=read('organization.json')
for entry in org['links']:
    p=pathlib.Path(org['entry'])/entry['entry']
    if not p.exists() or p.resolve()!=(BASE/entry['source']).resolve():
        issues.append({'broken_catalog_link':entry})

page_counts={}
v2=BASE/'dh_tau/review/20261202_tau_v2_fid'
for obj,prefix,key in [(json.loads((v2/'receipt.json').read_text()),v2,'page_sources'),
                       (json.loads((v2/'media_integrity.json').read_text()),v2/'page','files')]:
    for rec in obj[key]:
        if sha(prefix/rec['path'])!=rec['sha256']: issues.append({'page_hash_mismatch':rec['path']})
    page_counts[key]=len(obj[key])

class Assets(HTMLParser):
    def __init__(self): super().__init__();self.refs=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        for attr in ('src','href','poster'):
            ref=attrs.get(attr)
            if not ref: continue
            parsed=urlsplit(ref)
            if parsed.scheme or parsed.netloc or not parsed.path: continue
            self.refs.append(unquote(parsed.path))
html_checks=0
for page in [v2/'page/index.html',BASE/'dh_history_rollout/review/final_v1/page/index.html']:
    parser=Assets();parser.feed(page.read_text())
    for ref in parser.refs:
        if not (page.parent/ref).exists(): issues.append({'missing_static_page_asset':str(page),'ref':ref})
        html_checks+=1

result={'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'passed':not issues,'retained_files_unchanged_stat':preserved,
        'retained_sha256_verified':len(protected),'deleted_files_confirmed':len(deleted),
        'catalog_links_verified':len(org['links']),'existing_symlinks_verified':len(inventory['symlinks']),
        'final_tau_page_hashes':page_counts,'final_page_static_references_checked':html_checks,
        'issues':issues,
        'scope':'Cleanup integrity and final-page assets; no model training/inference or metric recomputation.'}
(HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
assert result['passed'], 'Review verification.json'
