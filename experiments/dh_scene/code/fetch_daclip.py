"""Retrieve the official DA-CLIP implementation with a pinned Git object audit."""
import asyncio
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
API = 'https://api.github.com/repos/Algolzw/daclip-uir'
PREFIX = 'universal-image-restoration/open_clip/'

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'dh-scene-research'}), timeout=60) as response:
        return response.read()

async def main():
    # Metadata was retrieved using the connected official GitHub API tool.
    tree = json.loads((ROOT/'audit/features_source_tree.json').read_text())
    commit = tree['commit']
    files = tree['files']
    semaphore = asyncio.Semaphore(8)
    async def download(item):
        async with semaphore:
            url = f'https://raw.githubusercontent.com/Algolzw/daclip-uir/{commit}/{item["path"]}'
            data = await asyncio.to_thread(get, url)
            git_sha = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            assert git_sha == item['sha'], item['path']
            dest = ROOT / 'vendor/daclip_source' / item['path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return {'path':str(dest.relative_to(ROOT)), 'url':url, 'git_blob':git_sha, 'sha256':hashlib.sha256(data).hexdigest(), 'bytes':len(data)}
    receipts = await asyncio.gather(*(download(item) for item in files))
    (ROOT/'audit/features_source.json').write_text(json.dumps({'repository':'Algolzw/daclip-uir','commit':commit,'files':receipts},indent=2)+'\n')
    print(json.dumps({'status':'passed','commit':commit,'files':len(receipts)}),flush=True)

if __name__ == '__main__':
    asyncio.run(main())
