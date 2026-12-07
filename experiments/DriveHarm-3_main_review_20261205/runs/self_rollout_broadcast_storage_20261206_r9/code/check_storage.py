"""Small storage and gradient checks before the full-model CUDA diagnostic."""
import json
from pathlib import Path
import torch
from broadcast_storage import BroadcastPreservingSaveOnCPU


def main():
    torch.manual_seed(17)
    auditor = BroadcastPreservingSaveOnCPU()
    cases = [torch.randn(2, 1, 3).expand(2, 7, 3),
             torch.randn(2, 3, 9)[:, :, 1::2],
             torch.randn(1, 2, 1, 4).expand(3, 2, 5, 4),
             torch.tensor(3.), torch.zeros(2, 1, 3, dtype=torch.bool).expand(2, 9, 3)]
    for value in cases:
        result = auditor.unpack(auditor.pack(value))
        assert torch.equal(value, result)
        assert value.shape == result.shape and value.dtype == result.dtype and value.device == result.device
        for size, before, after in zip(value.shape, value.stride(), result.stride()):
            if size > 1 and before == 0:
                assert after == 0
    initial = torch.randn(2, 1, 3)
    weight = torch.randn(2, 7, 3)
    gradients = []
    for compact in [False, True]:
        parameter = initial.clone().requires_grad_(True)
        if compact:
            with auditor.context():
                expanded = parameter.expand(2, 7, 3)
                loss = (expanded.square() * weight).sum()
        else:
            loss = (parameter.expand(2, 7, 3).square() * weight).sum()
        loss.backward()
        gradients.append(parameter.grad)
    assert torch.equal(*gradients)
    receipt = {'status': 'passed_cpu_small_cases', 'full_model_or_cuda_proof': False,
               'cases': len(cases), 'gradient_exact': True, 'storage': auditor.report()}
    (Path(__file__).resolve().parents[1] / 'small_checks.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
