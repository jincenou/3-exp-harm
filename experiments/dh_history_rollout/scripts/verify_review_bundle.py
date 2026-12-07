#!/usr/bin/env python3
"""Check portable page bytes, exposure identities and local media references."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from build_review import markdown_links

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify_documents(root, receipt):
    """Check actual bundled Markdown links without consulting source files."""
    document_root = root / 'documents'
    metadata = receipt.get('documents', {})
    assets = {item['file']: item for item in receipt['assets']}
    checked_files, local_links, external_urls, source_notes = 0, 0, 0, 0
    for item in metadata.get('files', []):
        path = root / item['file']
        assert path.is_file() and not path.is_symlink(), path
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], path
        assert assets[item['file']]['sha256'] == item['sha256'], path
        checked_files += 1
    for path in sorted(document_root.rglob('*.md')):
        text = path.read_text()
        for _, _, target in markdown_links(text):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                assert parsed.scheme != 'file', (path, target)
                external_urls += 1
                continue
            if not parsed.path:
                if parsed.fragment.startswith('bundle-source-'):
                    assert f'id="{parsed.fragment}"' in text, (path, target)
                continue
            assert not Path(unquote(parsed.path)).is_absolute(), (path, target)
            linked = (path.parent / unquote(parsed.path)).resolve()
            assert linked.is_relative_to(document_root.resolve()) and linked.is_file(), (path, target)
            assert str(linked.relative_to(root)) in assets, (path, target)
            local_links += 1
    for item in metadata.get('external_sources', []):
        if item['kind'] == 'external_url':
            continue
        text = (root / item['document']).read_text()
        anchor = item['bundled_target'].removeprefix('#')
        assert f'id="{anchor}"' in text and f'`{item["target"]}`' in text, item
        source_notes += 1
    return {'files_checked': checked_files, 'local_markdown_links_checked': local_links,
            'external_url_links': external_urls, 'unbundled_source_path_notes': source_notes,
            'source_files_required_for_verification': False}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('page',type=Path);ap.add_argument('--require-complete',action='store_true');a=ap.parse_args();root=a.page.resolve()
    rc=json.loads((root/'receipt.json').read_text());text=(root/'data_index.js').read_text();index=json.loads(text.removeprefix('window.HISTORY_DATA=').split(';\nwindow.HISTORY_CHUNKS=')[0]);seen=set();physical=defaultdict(set);views=defaultdict(list);counts=defaultdict(int)
    for name,digest in rc['entry_files'].items():assert sha(root/name)==digest,name
    for item in rc['assets']:
        p=(root/item['file']).resolve();assert p.is_relative_to(root) and p.is_file(),p
        assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],p
    document_checks = verify_documents(root, rc)
    assert len(index['groups'])==28
    for g in index['groups']:
        assert g['id'] not in seen;seen.add(g['id'])
        code=(root/g['chunk']).read_text();data=json.loads(code.split(']=',1)[1].removesuffix(';\n'));assert data['id']==g['id']
        frames=data['frames'];assert len(frames)==g['count']
        times=[f['timestamp_us'] for f in frames];assert all(b>a for a,b in zip(times,times[1:]));assert len({f['token'] for f in frames})==len(frames)
        for i,f in enumerate(frames):
            assert f['position']==i and f['feedback']==max(0,i-3)
            assert abs(f['seconds']-(f['timestamp_us']-times[0])/1e6)<1e-9
            physical[g['split']].add(f['token'])
            if g['metrics_complete']:assert all(m in f['metrics'] for m in ['input','A0','A1','A2','A3'])
        views[g['sequence']].append([(f['index'],f['timestamp_us'],f['token']) for f in frames])
        for kind,m in g['media'].items():
            counts['videos']+=1;assert sha(root/m['file'])==m['sha256']
            vr=json.loads((root/m['receipt']).read_text());assert vr['sha256']==m['sha256']
            ids=m['frame_indices'];assert len(ids)==m['physical_exposures'];assert all(x in {f['index'] for f in frames} for x in ids)
            pts=m['presentation_timestamps_seconds'];assert len(pts)==len(ids)+1 and pts[0]==0
            subset=[next(f for f in frames if f['index']==idx) for idx in ids]
            for f,t in zip(subset,pts):assert abs(t-(f['timestamp_us']-subset[0]['timestamp_us'])/1e6)<=.001
            if kind=='main':assert ids==[f['index'] for f in frames]
            if 'preview' in m:
                pr=json.loads((root/m['preview_receipt']).read_text());assert sha(root/m['preview'])==pr['webm_sha256'] and pr['source_mp4_sha256']==m['sha256'];counts['previews']+=1
            if a.require_complete:assert 'preview' in m
        if a.require_complete:assert g['metrics_complete'] and set(g['media'])=={'main','diagnostic'} and len(g['curves'])==9
    for seq,groups in views.items():assert len(groups)==4 and all(g==groups[0] for g in groups),seq
    html=(root/'index.html').read_text()
    for ref in re.findall(r'(?:src|href)="([^"]+)"',html):
        if ref.startswith(('data:','#')):continue
        assert not re.match(r'^[a-z]+:',ref),ref
        assert (root/ref).is_file(),ref
    assert not set(physical['test'])&set(physical['val']);assert not set(physical['test'])&set(physical['train'])
    assert {k:len(v) for k,v in physical.items()}=={'test':695,'train':235,'val':63}
    if a.require_complete:assert index['complete'] and counts['videos']==56 and counts['previews']==56
    result={'status':'passed','groups':len(seen),'unique_exposures_by_split':{k:len(v) for k,v in physical.items()},
        'assets_checked':len(rc['assets']),'videos':counts['videos'],'previews':counts['previews'],'complete':index['complete'],
        'documents':document_checks,
        'script_sha256':sha(Path(__file__)),'page_receipt_sha256':sha(root/'receipt.json')}
    out=root.parent/'static_verification.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
