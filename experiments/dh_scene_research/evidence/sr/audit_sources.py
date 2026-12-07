"""Hash official source snapshots and check specific source-level observations."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "sources.json").read_text())

def snapshot(row):
    path = ROOT / row["repo"] / row["path"]
    raw = path.read_bytes()
    if path.suffix == ".py":
        ast.parse(raw.decode())
    return {**row, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

rows = list(map(snapshot, data["sources"]))
lorair = (ROOT / "LoRA-IR/basicsr/models/ir_3input_model.py").read_text()
mix = (ROOT / "LoRA-IR/loralib/layers.py").read_text()
moce = (ROOT / "MoCE-IR/src/net/moce_ir.py").read_text()
checks = {
    "lorair_freeze_call_followed_by_unfreeze": "lora.mark_only_lora_as_trainable(self.net_g, bias='all')\n        for param in self.net_g.parameters():\n            param.requires_grad = True" in lorair,
    "lorair_batch_one_eval_only_branch": "elif self.r >0 and x.shape[0]==1 and (not self.training):" in mix,
    "moce_noise_statement_unconditional_in_routing_forward": "noise = torch.randn_like(logits) * self.noise_std\n        noisy_logits = logits + noise" in moce,
}
assert all(checks.values())
out = {"retrieved_utc": data["retrieved_utc"], "scope": "Source snapshots only; no neural-network execution or downloaded-weight verification", "snapshots": rows, "source_checks": checks}
(ROOT / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"snapshots": len(rows), "source_checks": checks}, ensure_ascii=False))
