"""Exact-ledger distributed LoRA training; replicas synchronize only adapter gradients.

Every global batch has at most eight actual ledger entries. Ranks receive disjoint
entries; the final partial batch is neither padded nor discarded. Explicit SUM
all-reduce is DDP-equivalent here and permits empty ranks in that final batch.
"""
import argparse
import hashlib
import json
import os
import signal
import time
from datetime import timedelta
from pathlib import Path
import lpips
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from .adapters import adapter_state, load_adapter, common_state, set_route
from .model import ROOT, CODE, Pairs, build, frozen_hash, read_rows, save_json, sha
from .trace import SingleStepTrace


def parse_ledger(path, rows):
    entries = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not entries:
        raise ValueError('Empty sample ledger')
    lookup = {r['pair_id']: i for i, r in enumerate(rows)}
    for entry in entries:
        if entry['pair_id'] not in lookup:
            raise ValueError(f"Ledger pair absent from training manifest: {entry['pair_id']}")
        if 'weight' not in entry:
            raise ValueError('Every ledger entry must contain the globally fixed exposure weight')
        if not 0 < float(entry['weight']) < float('inf'):
            raise ValueError('Invalid sample weight')
    return entries, lookup


def batch_schedule(entries, batch_size):
    schedule = []
    start = 0
    epochs = []
    while start < len(entries):
        epoch = int(entries[start]['epoch'])
        if epochs and epoch <= epochs[-1]:
            raise ValueError('Ledger epochs must form increasing contiguous blocks')
        epochs.append(epoch)
        end = start + 1
        while end < len(entries) and int(entries[end]['epoch']) == epoch:
            end += 1
        for cursor in range(start, end, batch_size):
            batch_end = min(cursor + batch_size, end)
            schedule.append((cursor, batch_end, epoch, batch_end == end))
        start = end
    return schedule


def tensor_state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def write_checkpoint(path, checkpoint):
    temporary = Path(path).with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(CODE / 'configs/common.json'))
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--ledger', required=True)
    parser.add_argument('--run', '--trial', dest='run', required=True)
    parser.add_argument('--init')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--extend-ledger', action='store_true')
    parser.add_argument('--rank', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--val-manifest')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-updates', type=int)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--stop-file')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    rank, local, world = (int(os.environ.get(k, default)) for k, default in
                          (('RANK', 0), ('LOCAL_RANK', 0), ('WORLD_SIZE', 1)))
    if not 1 <= world <= cfg['effective_batch'] or cfg['effective_batch'] != 8:
        raise ValueError('Require at most eight ranks and effective batch eight')
    if args.max_updates is not None and args.max_updates < 1:
        raise ValueError('max-updates must be positive')
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))

    def sync():
        if world > 1:
            dist.barrier()

    out = ROOT / 'training' / args.run
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'latest.pt').exists() and not args.resume:
        raise FileExistsError('An existing run requires --resume')
    rows = read_rows(args.manifest)
    entries, lookup = parse_ledger(args.ledger, rows)
    batch_size = cfg['effective_batch']
    total_samples = len(entries)
    schedule = batch_schedule(entries, batch_size)
    total_updates = len(schedule)
    if args.extend_ledger:
        raise ValueError('This experiment fixes its two-pass ledger; no automatic extensions')
    if not args.engineering and (total_samples!=cfg['samples'] or total_updates!=cfg['total_updates'] or args.seed not in (None,42)):
        raise ValueError('Formal study budget or seed differs from the frozen goal')
    chosen_rank = args.rank or cfg['rank']
    seed = cfg['seed'] if args.seed is None else args.seed
    identity = {'config_sha256': sha(args.config), 'manifest_sha256': sha(args.manifest),
                'validation_manifest_sha256': sha(args.val_manifest) if args.val_manifest else None,
                'ledger_sha256': sha(args.ledger), 'init_sha256': sha(args.init) if args.init else None,
                'routing_mode': cfg['routing_mode'], 'rank': chosen_rank, 'alpha': cfg['lora_alpha'], 'seed': seed,
                'run': args.run, 'engineering': args.engineering}
    identity['training_code_sha256'] = {name:sha(CODE/name) for name in
        ('train.py','model.py','adapters.py','trace.py','vendor/pix2pix_turbo_harmonizer.py')}
    model, modules = build(cfg, rank=chosen_rank, seed=seed)
    model.eval()
    if args.init:
        if not args.engineering and str(Path(args.init).resolve()) != cfg['initial_adapter']:
            raise ValueError('Expected the new common initialization')
        initial = torch.load(args.init, map_location='cpu', weights_only=False)
        if not args.engineering and (not initial['complete'] or initial['identity']['engineering'] or initial['identity']['manifest_sha256'] != sha(args.manifest)):
            raise ValueError('Common checkpoint is incomplete or trained on another split')
        state = common_state(initial['adapter'], cfg['routing_mode'], chosen_rank,
                             initial['identity']['alpha'], cfg['lora_alpha'], seed)
        load_adapter(model, state)
    elif cfg['initial_adapter'] is not None:
        raise ValueError('Branch training requires the common checkpoint')
    initial_state_sha = tensor_state_sha(adapter_state(model))
    parameters = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in parameters) != cfg['trainable_parameters']:
        raise RuntimeError('Wrong trainable parameter count')
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'], betas=cfg['betas'],
                                  weight_decay=cfg['weight_decay'])
    metric = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    frozen_before = frozen_hash(model)
    step, offset = 0, 0
    if args.resume:
        checkpoint = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        old_identity = dict(checkpoint['identity'])
        if args.extend_ledger:
            if not checkpoint['complete'] or total_samples <= checkpoint['samples_consumed']:
                raise ValueError('Only a completed shorter ledger may be extended')
            old_identity['ledger_sha256'] = identity['ledger_sha256']
        if old_identity != identity or checkpoint['frozen_sha256'] != frozen_before:
            raise ValueError('Resume identity or frozen model mismatch')
        load_adapter(model, checkpoint['adapter'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if checkpoint['world_size'] != world:
            raise ValueError('Resume must preserve the distributed configuration')
        torch.set_rng_state(checkpoint['rng_states'][rank]['cpu'])
        torch.cuda.set_rng_state(checkpoint['rng_states'][rank]['cuda'])
        step, offset = checkpoint['step'], checkpoint['samples_consumed']
        if step > len(schedule) or offset != (schedule[step - 1][1] if step else 0):
            raise ValueError('Checkpoint is not on the exact ledger boundary')
    digest = hashlib.sha256()
    for entry in entries[:offset]:
        digest.update((json.dumps(entry, sort_keys=True, separators=(',', ':')) + '\n').encode())
    if args.resume and digest.hexdigest() != checkpoint['consumed_ledger_sha256']:
        raise ValueError('Consumed ledger prefix mismatch')
    weight_consumed = sum(float(e['weight']) for e in entries[:offset])
    if rank == 0:
        effective = dict(cfg, **identity, world_size=world, manifest=str(Path(args.manifest).resolve()),
                         ledger=str(Path(args.ledger).resolve()), init=args.init, samples=total_samples,
                         total_updates=total_updates, sum_sample_weights=sum(float(e['weight']) for e in entries),
                         final_batch_samples=schedule[-1][1] - schedule[-1][0],
                         pass_end_batch_sizes={str(e + 1): end - start for start, end, e, last in schedule if last},
                         trainable_parameters=sum(p.numel() for p in parameters),
                         initial_adapter_sha256=initial_state_sha, frozen_sha256=frozen_before,
                         gradient_sync='SUM all-reduce of FP32 adapter gradients; loss / actual global batch size',
                         optimizer_reset_at_branch=not args.resume, resume_from_step=step,
                         ledger_extended=args.extend_ledger,
                         code_sha256={name: sha(CODE / ('vendor/' + name if name.startswith('pix2pix') else name)) for name in
                                      ('train.py', 'model.py', 'adapters.py', 'trace.py', 'pix2pix_turbo_harmonizer.py')},
                         weight_policy='globally fixed exposure weights; no per-expert renormalization')
        save_json(out / 'effective.json', effective)
    call_count = [0]
    trace = SingleStepTrace(model)
    hook = model.unet.dit.register_forward_hook(lambda *unused: call_count.__setitem__(0, call_count[0] + 1))
    local_indexes = [lookup[entries[pos]['pair_id']]
                     for start, end, epoch, last in schedule[step:]
                     for pos in range(start + rank, end, world)]
    loader = DataLoader(Pairs(rows), batch_size=1, sampler=local_indexes, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    iterator = iter(loader)
    val_data, val_indices = None, []
    if args.val_manifest:
        val_data = Pairs(args.val_manifest)
        for scene in sorted({r['scene'] for r in val_data.rows}):
            indices = [i for i, r in enumerate(val_data.rows) if r['scene'] == scene]
            count = min(len(indices), cfg.get('validation_per_scene', 16))
            val_indices.extend(indices[(j * len(indices)) // count] for j in range(count))

    def validate(current_step, current_offset, current_epoch, at_pass_end):
        scores = []
        with torch.no_grad():
            for index in val_indices[rank::world]:
                row = val_data[index]
                if cfg['routing_mode'] == 'bank':
                    set_route(model, int(row['environment_index']))
                call_count[0] = 0
                trace.reset()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(row['source'][None].cuda().to(torch.bfloat16)).squeeze(2)
                if call_count[0] != 1:
                    raise RuntimeError('Validation made multiple DiT calls')
                trace.result()
                score = float(metric(pred.float().clamp(-1, 1), row['target'][None].cuda()).mean())
                scores.append({'pair_id': row['pair_id'], 'scene': row['scene'], 'log': row['log'], 'lpips': score})
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, scores)
            scores = sum(gathered, [])
        if rank == 0:
            means = {s: sum(r['lpips'] for r in scores if r['scene'] == s) / sum(r['scene'] == s for r in scores)
                     for s in sorted({r['scene'] for r in scores})}
            record = {'step': current_step, 'pass': current_epoch + 1, 'pass_end': at_pass_end,
                      'samples_consumed': current_offset, 'scene_lpips': means,
                      'mean': sum(means.values()) / len(means), 'pairs': scores,
                      'scope': 'fixed scene-balanced validation diagnostic; no test data'}
            with (out / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        sync()

    # A checkpoint is committed before validation. Recover a missing diagnostic
    # after a process interruption rather than silently declaring that pass done.
    if args.resume and val_data is not None and (checkpoint['pass_end'] or step % cfg['validation_every'] == 0):
        previous = [json.loads(line) for line in (out / 'validation.jsonl').read_text().splitlines()] \
                   if (out / 'validation.jsonl').exists() else []
        if not any(record['step'] == step for record in previous):
            validate(step, offset, checkpoint['pass'] - 1, checkpoint['pass_end'])
    stop_requested = [False]
    def request_stop(*unused):
        stop_requested[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    began = time.monotonic()
    stopped = False
    sample_witness = []
    for start, end, epoch, pass_end in schedule[step:]:
        batch_entries = entries[start:end]
        count = len(batch_entries)
        optimizer.zero_grad(set_to_none=True)
        values = torch.zeros(3, device='cuda', dtype=torch.float64)
        tick = time.monotonic()
        for position in range(rank, count, world):
            batch = next(iterator)
            entry = batch_entries[position]
            if batch['pair_id'][0] != entry['pair_id']:
                raise RuntimeError('Loader and sample ledger disagree')
            x = batch['source'].cuda(non_blocking=True).to(torch.bfloat16)
            target = batch['target'].cuda(non_blocking=True)
            if cfg['routing_mode'] == 'bank':
                route = int(batch['environment_index'][0])
                if route != int(entry['environment_index']):
                    raise RuntimeError('Ledger environment differs from input manifest')
                set_route(model, route)
            call_count[0] = 0
            trace.reset()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x).squeeze(2)
            if call_count[0] != 1:
                raise RuntimeError('Each training image must use one DiT call')
            forward_event = trace.result()
            mse = torch.nn.functional.mse_loss(pred.float(), target.float())
            perceptual = metric(pred.float(), target.float()).clamp(0, .3).mean()
            loss = mse + .3 * perceptual
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            weight = float(entry['weight'])
            (loss * weight / count).backward()
            values += torch.stack((loss.detach(), mse.detach(), perceptual.detach())).double() * weight / count
            if len(sample_witness) < 8:
                sample_witness.append(entry['pair_id'])
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
        if world > 1:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        cursor = 0
        for p in parameters:
            p.grad = flat[cursor:cursor + p.numel()].view_as(p)
            cursor += p.numel()
        gate_gradients = {name: float(p.grad.norm()) for name,p in model.named_parameters()
                          if p.requires_grad and ('.strength.' in name or '.router.' in name)}
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        step += 1
        offset = start + count
        weight_consumed += sum(float(e['weight']) for e in batch_entries)
        for entry in batch_entries:
            digest.update((json.dumps(entry, sort_keys=True, separators=(',', ':')) + '\n').encode())
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tick
        if step == 1 or step == (checkpoint['step'] + 1 if args.resume else 1):
            witness_name = f'resume_rank{rank}.json' if args.resume else f'rank{rank}.json'
            save_json(out / witness_name, {'rank': rank, 'world': world,
                      'gpu_uuid': str(torch.cuda.get_device_properties(local).uuid),
                      'sample_witness': sample_witness, 'optimizer_updated': True,
                      'actual_forward': forward_event, 'gate_gradient_norms': gate_gradients,
                      'step': step, 'resume': args.resume, 'initial_adapter_sha256': initial_state_sha})
        limit = args.max_updates is not None and step >= args.max_updates
        stop_file = args.stop_file and Path(args.stop_file).exists()
        flag = torch.tensor(int(stop_requested[0] or bool(stop_file) or limit), device='cuda')
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        stopped = bool(flag.item()) and offset < total_samples
        event = {'step': step, 'pass': epoch + 1, 'pass_end': pass_end, 'samples_consumed': offset, 'samples_total': total_samples,
                 'sample_weight_consumed': weight_consumed, 'actual_batch_size': count,
                 'loss': values[0].item(), 'mse': values[1].item(), 'clamped_lpips': values[2].item(),
                 'grad_norm': float(norm), 'seconds': elapsed, 'world_size': world,
                 'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9,
                 'elapsed_seconds_this_launch': time.monotonic() - began}
        if rank == 0:
            with (out / 'train.jsonl').open('a') as stream:
                stream.write(json.dumps(event, allow_nan=False) + '\n')
            if step <= 5 or step % 10 == 0 or stopped or offset == total_samples:
                save_json(out / 'status.json', dict(status='training', **event))
                print(json.dumps(event, allow_nan=False), flush=True)
        should_save = step <= 2 or step % cfg['checkpoint_every'] == 0 or stopped or pass_end or offset == total_samples
        if should_save:
            local_state = adapter_state(model)
            hashes = [None] * world
            state_hash = tensor_state_sha(local_state)
            if world > 1:
                dist.all_gather_object(hashes, state_hash)
            else:
                hashes[0] = state_hash
            if len(set(hashes)) != 1:
                raise RuntimeError('Distributed adapter replicas diverged')
            rng_state = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}
            rng_states = [None] * world
            if world > 1:
                dist.all_gather_object(rng_states, rng_state)
            else:
                rng_states[0] = rng_state
            if rank == 0:
                if frozen_hash(model) != frozen_before:
                    raise RuntimeError('Frozen backbone parameters changed')
                snapshot = {'adapter': local_state, 'optimizer': optimizer.state_dict(), 'identity': identity,
                            'step': step, 'samples_consumed': offset, 'sum_weights_consumed': weight_consumed,
                            'consumed_ledger_sha256': digest.hexdigest(), 'frozen_sha256': frozen_before,
                            'adapter_sha256': state_hash, 'world_size': world, 'complete': offset == total_samples,
                            'rng_states': rng_states,
                            'pass': epoch + 1, 'pass_end': pass_end, 'ledger_samples': total_samples}
                write_checkpoint(out / 'latest.pt', snapshot)
                if pass_end:
                    write_checkpoint(out / f'pass_{epoch + 1:03d}.pt', snapshot)
                if offset == total_samples:
                    write_checkpoint(out / 'final.pt', snapshot)
            sync()
        should_validate = val_data is not None and (step % cfg['validation_every'] == 0 or pass_end or offset == total_samples)
        if should_validate and not stopped:
            validate(step, offset, epoch, pass_end)
        if stopped:
            break
    hook.remove()
    trace.close()
    if offset == total_samples:
        if frozen_hash(model) != frozen_before:
            raise RuntimeError('Final backbone identity changed')
        save_json(out / f'final_rank{rank}.json', {'frozen_sha256': frozen_before,
                  'adapter_sha256': tensor_state_sha(adapter_state(model)), 'samples_consumed': offset,
                  'single_dit_call': True, 'world_size': world})
    if rank == 0:
        save_json(out / 'status.json', {'status': 'complete' if offset == total_samples else 'stopped_at_boundary',
                  'run': args.run, 'step': step, 'samples_consumed': offset, 'samples_total': total_samples,
                  'sum_weights_consumed': weight_consumed, 'world_size': world,
                  'consumed_ledger_sha256': digest.hexdigest(), 'frozen_unchanged': True,
                  'final_exists': (out / 'final.pt').exists(), 'engineering': args.engineering})
    sync()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
