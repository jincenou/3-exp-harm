#!/usr/bin/env python3
"""Dispatch at most two CPU analyses after each sequence's eight multi branches finish."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CPU_PYTHON = "/mnt/ojc/miniconda3/envs/harmonizer/bin/python"
CONFIG_SHA = "eac88dc833f55d87326f177c0d4696b6d31e8b9c0fea18e7e497df0214c08a26"


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def ready(sequence):
    expected = sequence["frames"]
    for stage in (5000, 30000):
        for branch in ("A0", "A1", "A2", "A3"):
            path = ROOT / "runs/long_v1" / sequence["sequence_id"] / f"step{stage}" / "multi" / branch / "summary.json"
            if not path.is_file():
                return False
            result = json.loads(path.read_text())
            if result.get("status") != "complete" or result.get("committed_frames") != expected:
                return False
    return True


def stable_prediction_index(sequence):
    seq = sequence["sequence_id"]
    index = ROOT / "runs/instance_prediction_indexes_v1" / seq
    index.mkdir(parents=True, exist_ok=True)
    sources = []
    for stage in (5000, 30000):
        for branch in ("A0", "A1", "A2", "A3"):
            original = ROOT / "runs/long_v1" / seq / f"step{stage}" / "multi" / branch
            destination = index / f"step{stage}" / "multi" / branch
            destination.mkdir(parents=True, exist_ok=True)
            for filename in ("predictions.jsonl", "run.json", "summary.json"):
                source_path = original / filename
                before = hashlib.sha256(source_path.read_bytes()).hexdigest()
                target = destination / filename
                if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != before:
                    raise ValueError(f"Stable prediction index changed: {target}")
                if not target.exists():
                    shutil.copyfile(source_path, target)
                    target.chmod(0o444)
                after = hashlib.sha256(source_path.read_bytes()).hexdigest()
                if before != after or hashlib.sha256(target.read_bytes()).hexdigest() != before:
                    raise ValueError("Completed source journal changed during indexing")
                sources.append({"source":str(source_path),"snapshot":str(target),"sha256":before})
    atomic_json(index / "index_receipt.json", {"status":"passed","sequence_id":seq,
        "strategy":"copy_complete_A0_A3_journals_only; original absolute output paths preserved",
        "files":sources})
    return index


def main():
    (ROOT / "reports/instances_v1").mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "runs/instance_analysis_watcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inventory = json.loads((ROOT / "audit/instance_source_inventory.json").read_text())
    if inventory["status"] != "passed":
        raise ValueError("Instance source inventory failed")
    states = {s["sequence_id"]: {"sequence_id": s["sequence_id"], "scene": s["scene"],
              "status": "waiting_for_complete_multi_A0_A3", "expected_instance_rows": s["expected_instance_rows"]}
              for s in inventory["sequences"]}
    processes = {}
    completed = set()
    failed = set()
    for seq, item in states.items():
        output = ROOT / "reports/instances_v1" / seq / "summary.json"
        if output.exists():
            result = json.loads(output.read_text())
            if result.get("status") == "complete" and result.get("config_sha256") == CONFIG_SHA:
                item["status"] = "complete_existing_verified"
                completed.add(seq)
            else:
                raise ValueError(f"Preexisting noncomplete instance result: {seq}")
    previous_state = None
    while len(completed) + len(failed) < len(states):
        for seq, (process, log) in list(processes.items()):
            exit_code = process.poll()
            if exit_code is None:
                continue
            log.close()
            item = states[seq]
            item["exit_code"] = exit_code
            item["finished_unix"] = time.time()
            result_path = ROOT / "reports/instances_v1" / seq / "summary.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            if exit_code == 0 and result.get("status") == "complete" and sum(result.get("records", {}).values()) == item["expected_instance_rows"]:
                item["status"] = "complete"
                completed.add(seq)
            else:
                item["status"] = "failed"
                failed.add(seq)
            del processes[seq]
        for sequence in inventory["sequences"]:
            seq = sequence["sequence_id"]
            if len(processes) >= 2:
                break
            if seq in completed or seq in failed or seq in processes or not ready(sequence):
                continue
            log_path = ROOT / "logs" / f"instances_{sequence['scene']}.log"
            log = log_path.open("w")
            prediction_index = stable_prediction_index(sequence)
            command = [CPU_PYTHON, str(ROOT / "scripts/analyze_instances.py"),
                "--manifest", str(ROOT / "audit/data_long_v1_frames.jsonl"),
                "--predictions-root", str(prediction_index),
                "--config", str(ROOT / "configs/instance_analysis_v1.json"),
                "--config-sha256", CONFIG_SHA,
                "--output-root", str(ROOT / "reports/instances_v1" / seq), "--sequence", seq]
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
            processes[seq] = (process, log)
            states[seq].update(status="running_CPU", pid=process.pid, log=str(log_path),
                               started_unix=time.time(), command=command)
        overall = "running" if processes else "waiting_for_inference"
        if len(completed) + len(failed) == len(states):
            overall = "failed" if failed else "complete"
        current = {"status": overall, "watcher_pid": os.getpid(), "poll_interval_seconds": 30,
                   "max_CPU_jobs": 2, "jobs": list(states.values())}
        encoded = json.dumps(current, sort_keys=True)
        if encoded != previous_state:
            atomic_json(ROOT / "runs/instance_analysis_queue_v1.json", current)
            print(json.dumps({"status": overall, "completed": len(completed), "failed": len(failed),
                              "active": list(processes), "watcher_pid": os.getpid()}), flush=True)
            previous_state = encoded
        if overall in ("complete", "failed"):
            return 1 if failed else 0
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
