"""Independent dynamic audit of the wrapper-external VAE; no model forward."""
import argparse
import json
from pathlib import Path

from history_protocol import atomic_json, sha256_file
from run_inference import initialize_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--official-src", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    free_before, total = torch.cuda.mem_get_info()
    if free_before < 8 * 2**30:
        raise RuntimeError(f"Need 8 GiB free for load-only probe plus >=5 GiB reserve; free={free_before / 2**30}")
    protocol = json.loads(args.protocol.read_text())
    predict, runtime = initialize_model(args, protocol)
    # Obtain the very model instance initialized by the frozen runner.
    import inspect
    model = inspect.getclosurevars(predict).nonlocals["model"]
    vae = model._inner_vae()
    dit = model.unet.dit
    parts = {}
    for label, module in (("DiT", dit), ("inner_VAE", vae)):
        parameters = list(module.named_parameters())
        parts[label] = {"parameter_tensors": len(parameters),
            "parameter_elements": sum(p.numel() for _, p in parameters),
            "requires_grad_true": [n for n, p in parameters if p.requires_grad],
            "training_modules": [n for n, m in module.named_modules() if m.training],
            "parameter_dtypes": sorted({str(p.dtype) for _, p in parameters}),
            "parameter_devices": sorted({str(p.device) for _, p in parameters})}
        if parts[label]["requires_grad_true"] or parts[label]["training_modules"]:
            raise RuntimeError(f"{label} is not frozen/eval: {parts[label]}")
        if parts[label]["parameter_dtypes"] != ["torch.bfloat16"]:
            raise RuntimeError(f"{label} dtype differs from protocol")
        if parts[label]["parameter_devices"] != ["cuda:0"]:
            raise RuntimeError(f"{label} is not entirely on the selected CUDA device")
    unique = {id(p): p for module in (dit, vae) for p in module.parameters()}
    outer_ids = {id(p) for p in model.parameters()}
    free_after, _ = torch.cuda.mem_get_info()
    result = {"status": "passed", "no_forward_executed": True, "no_training_executed": True,
        "model_sha256": protocol["model_sha256"], "protocol_file_sha256": sha256_file(args.protocol),
        "runner_sha256": sha256_file(Path(__file__).with_name("run_inference.py")),
        "parts": parts, "merged_unique_parameter_tensors": len(unique),
        "merged_unique_parameter_elements": sum(p.numel() for p in unique.values()),
        "outer_model_parameter_elements": sum(p.numel() for p in model.parameters()),
        "VAE_elements_absent_from_outer_registration": sum(p.numel() for p in vae.parameters() if id(p) not in outer_ids),
        "free_memory_before_GiB": free_before / 2**30, "free_memory_after_GiB": free_after / 2**30,
        "total_memory_GiB": total / 2**30, "runtime": runtime}
    if free_after < 5 * 2**30:
        raise RuntimeError("Probe left less than the required 5 GiB reserve")
    atomic_json(args.output, result)
    print(json.dumps({"status": result["status"], "parts": parts,
                      "merged_unique_parameter_elements": result["merged_unique_parameter_elements"]}))


if __name__ == "__main__":
    main()
