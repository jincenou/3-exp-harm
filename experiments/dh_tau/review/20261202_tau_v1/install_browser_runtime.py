"""Install an isolated, integrity-checked official Playwright package (no npm hooks)."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

root = Path(__file__).resolve().parent / "runtime"
version = "1.55.1"  # Verified compatible with this Ubuntu 20.04 host.
url = f"https://registry.npmjs.org/playwright-core/{version}"
metadata = json.load(urllib.request.urlopen(url, timeout=30))
archive = urllib.request.urlopen(metadata["dist"]["tarball"], timeout=120).read()
actual = "sha512-" + base64.b64encode(hashlib.sha512(archive).digest()).decode()
assert actual == metadata["dist"]["integrity"]
destination = root / "node_modules" / "playwright-core"
destination.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as source:
    for member in source.getmembers():
        relative = Path(member.name)
        assert relative.parts[0] == "package" and ".." not in relative.parts
        member.name = str(Path(*relative.parts[1:]))
        if member.name != ".":
            source.extract(member, destination, filter="data")
record = {"name": metadata["name"], "version": version, "source": url,
          "tarball": metadata["dist"]["tarball"], "integrity": actual,
          "archive_sha256": hashlib.sha256(archive).hexdigest(),
          "install_scripts_executed": False}
(root / "package_receipt.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
