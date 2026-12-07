"""Verify the committed numerical/code snapshot; no GPU or source data needed."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
count=0
for line in (root/'ARCHIVE_FILES.jsonl').open():
 r=json.loads(line);p=root/r['path']
 assert p.is_file(),r['path']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['path']
 count+=1
print('ARCHIVE_OK',count)
