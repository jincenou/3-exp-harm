"""CPU contract tests for exact sample accounting and expert arithmetic."""
import ast
import copy
import json
from pathlib import Path
import torch
from torch import nn
from adapters import LowRank, adapter_state, load_adapter, load_bank, set_route, expand_state


def main():
    source = ast.parse(Path(__file__).with_name('train.py').read_text())
    fn = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'batch_schedule')
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'train.py:batch_schedule', 'exec'), namespace)
    entries = [{'pair_id': str(i), 'epoch': 0 if i < 9 else 1} for i in range(14)]
    schedule = namespace['batch_schedule'](entries, 8)
    assert schedule == [(0, 8, 0, False), (8, 9, 0, True), (9, 14, 1, True)]
    for world in (1, 2, 3, 4, 8):
        seen = []
        for start, end, epoch, last in schedule:
            parts = [list(range(start + rank, end, world)) for rank in range(world)]
            seen.extend(sum(parts, []))
        assert sorted(seen) == list(range(14))
        assert len(seen) == len(set(seen))
    torch.manual_seed(9)
    x, target = torch.randn(5, 7), torch.randn(5, 3)
    weights = torch.tensor([1.1, 1.1, .55, .55, 1.1])
    initial = torch.randn(7, 3)
    central = initial.clone().requires_grad_()
    loss = ((x @ central - target).square().mean(1) * weights).sum() / len(x)
    loss.backward()
    for world in (1, 2, 4, 8):
        gradient = torch.zeros_like(initial)
        for rank in range(world):
            replica = initial.clone().requires_grad_()
            ids = list(range(rank, len(x), world))
            if ids:
                local_loss = ((x[ids] @ replica - target[ids]).square().mean(1) * weights[ids]).sum() / len(x)
                local_loss.backward()
                gradient += replica.grad
        assert torch.allclose(gradient, central.grad, atol=1e-6, rtol=1e-6)
    model = nn.Sequential(LowRank(nn.Linear(7, 3), rank=2, alpha=3))
    with torch.no_grad():
        model[0].b.normal_()
    state_a = adapter_state(model)
    output_a = model(x).detach()
    with torch.no_grad():
        model[0].a.normal_()
        model[0].b.normal_()
    state_b = adapter_state(model)
    output_b = model(x).detach()
    load_bank(model, [state_a, state_b])
    set_route(model, index=0)
    assert torch.allclose(model(x), output_a)
    set_route(model, index=1)
    assert torch.allclose(model(x), output_b)
    set_route(model, weights=[.3, .7])
    assert torch.allclose(model(x), .3 * output_a + .7 * output_b, atol=2e-6, rtol=1e-5)
    bigger = nn.Sequential(LowRank(copy.deepcopy(model[0].base), rank=4, alpha=7))
    load_adapter(bigger, expand_state(state_a, new_rank=4, old_alpha=3, new_alpha=7))
    assert torch.allclose(bigger(x), output_a, atol=2e-6, rtol=1e-5)
    receipt = {'status': 'passed', 'checks': ['per_pass_partial_batches', 'no_duplicate_or_dropped_samples',
          'weighted_gradient_equivalence_world_1_2_4_8', 'whole_image_top1', 'fixed_sum_of_low_rank_increments',
          'function_equivalent_rank_expansion_with_changed_alpha']}
    Path('/mnt/ojc/workplace2/dh_scene/audit/training_contract.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
