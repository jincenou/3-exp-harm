"""Recover an interrupted final save from the verified terminal checkpoint."""
import json
import os
import pickle
import shutil
from pathlib import Path

import torch

from provenance import sha, validate_checkpoint


def ensure_final(root, method):
    root = Path(root)
    folder = root / 'runs' / method
    final = folder / 'final.pt'
    reason = 'final.pt is missing'
    if final.exists():
        try:
            checkpoint = torch.load(final, map_location='cpu', weights_only=False)
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as error:
            reason = f'final.pt is unreadable: {type(error).__name__}: {error}'
        else:
            # A readable checkpoint with a different identity is an error.
            validate_checkpoint(root, checkpoint, method)
            return final

    latest = folder / 'latest.pt'
    checkpoint = torch.load(latest, map_location='cpu', weights_only=False)
    validate_checkpoint(root, checkpoint, method)
    temporary = folder / f'final.recovery.{os.getpid()}.tmp'
    shutil.copyfile(latest, temporary)
    validate_checkpoint(root, torch.load(temporary, map_location='cpu', weights_only=False), method)
    temporary.replace(final)
    event = dict(action='recovered_final_from_terminal_latest', reason=reason,
                 method=method, step=checkpoint['step'], source_sha256=sha(latest),
                 final_sha256=sha(final))
    record = folder / 'final_recovery.json'
    pending = record.with_suffix('.tmp')
    pending.write_text(json.dumps(event, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    pending.replace(record)
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
    return final
