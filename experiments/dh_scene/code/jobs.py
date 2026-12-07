"""Async experiment job execution with real process identities and explicit failures."""
import argparse
import asyncio
import fcntl
import json
import os
import secrets
import signal
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def process_identity(pid):
    """Bind a PID to this boot and its kernel start tick; PID reuse is not liveness."""
    try:
        content = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return None
    fields = content.rsplit(')', 1)[1].split()
    return {'pid': int(pid), 'process_start_ticks': int(fields[19]),
            'process_state': fields[0],
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def process_live(record):
    observed = process_identity(int(record['pid']))
    if observed is None or observed['process_state'] == 'Z':
        return False
    if record.get('boot_id') and record['boot_id'] != observed['boot_id']:
        return False
    if record.get('process_start_ticks') is not None and record['process_start_ticks'] != observed['process_start_ticks']:
        return False
    return True


def resource_key(name, arguments):
    """Different budget job names must not write one training run concurrently."""
    values = list(map(str, arguments))
    if any(Path(value).name == 'train.py' for value in values):
        selected = []
        for index, value in enumerate(values):
            if value in ('--run', '--trial'):
                if index + 1 == len(values):
                    raise ValueError('Training run argument is incomplete')
                selected.append(values[index + 1])
            elif value.startswith('--run=') or value.startswith('--trial='):
                selected.append(value.split('=', 1)[1])
        if len(selected) != 1 or not selected[0].replace('_', '').replace('-', '').isalnum():
            raise ValueError('A training job needs one simple run identity')
        return 'train_' + selected[0]
    return 'job_' + name


async def docker_query(*arguments, timeout=20):
    process = await asyncio.create_subprocess_exec('docker', *arguments,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    return process.returncode, stdout.decode(), stderr.decode()


async def owned_container(record):
    name = record.get('container_name')
    if not name:
        return None
    code, stdout, stderr = await docker_query('inspect', name)
    if code:
        if 'no such object' in stderr.lower() or 'no such container' in stderr.lower():
            return None
        raise RuntimeError('Cannot establish owned container state: ' + stderr.strip())
    objects = json.loads(stdout)
    if len(objects) != 1:
        raise RuntimeError('Container identity is ambiguous')
    item = objects[0]
    labels = item.get('Config', {}).get('Labels') or {}
    expected = {'dh_scene.root': str(ROOT), 'dh_scene.job': record['name'],
                'dh_scene.token': record['container_token']}
    if item.get('Name') != '/' + name or any(labels.get(key) != value for key, value in expected.items()):
        raise RuntimeError('Container ownership mismatch; refusing to signal or replace it')
    state = item['State']
    return {'id': item['Id'], 'name': name, 'running': bool(state['Running']),
            'exit_code': state.get('ExitCode'), 'pid': state.get('Pid'), 'labels_verified': True}


async def refuse_live_prior(path):
    if not path.exists():
        return
    previous = json.loads(path.read_text())
    if previous.get('pid') and process_live(previous):
        raise RuntimeError(f'Existing live process owns this job/run: {previous["pid"]}; do not duplicate it')
    container = await owned_container(previous)
    if container and container['running']:
        raise RuntimeError(f'Existing owned container still runs: {container["name"]}; do not duplicate it')
    if previous.get('status') == 'running' and previous.get('container') and not previous.get('container_name'):
        raise RuntimeError('Prior running container job lacks verifiable ownership; inspect it before restarting')


def acquire_lock(path, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context(path.open('a+'))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f'Job/run is already supervised: {path.name}') from error
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()


async def await_cleanup(task):
    """Repeated supervisor cancellation cannot abandon bounded child cleanup."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def stop_owned_process(process, record, grace_seconds):
    """Give only our child a checkpoint grace period, then stop only its container."""
    began = time.monotonic()
    observations = []
    if process.returncode is None and process_live(record):
        if record['container']:
            process.send_signal(signal.SIGTERM)
        else:
            # This child was launched as a new session, so this process group is ours.
            os.killpg(process.pid, signal.SIGTERM)
        observations.append('sent_SIGTERM_to_owned_child')
    deadline = began + grace_seconds
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if process.returncode is None:
            try:
                await asyncio.wait_for(asyncio.shield(process.wait()), min(2.0, remaining))
            except asyncio.TimeoutError:
                pass
        container = await owned_container(record) if record['container'] else None
        if process.returncode is not None and (container is None or not container['running']):
            return {'verified': True, 'actions': observations, 'returncode': process.returncode,
                    'seconds': time.monotonic() - began, 'container': container}
        if process.returncode is not None:
            await asyncio.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    if record['container']:
        container = await owned_container(record)
        if container and container['running']:
            # Inspect verified all ownership labels immediately before the stop.
            code, _, stderr = await docker_query('stop', '--time', '15', record['container_name'], timeout=35)
            if code:
                raise RuntimeError('Owned container stop failed: ' + stderr.strip())
            observations.append('stopped_verified_owned_container_after_grace')
        remaining = await owned_container(record)
        if remaining and remaining['running']:
            raise RuntimeError('Owned container is still running after explicit stop')
    if process.returncode is None and process_live(record):
        if record['container']:
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        observations.append('killed_owned_child_after_grace')
    await asyncio.wait_for(process.wait(), timeout=15)
    container = await owned_container(record) if record['container'] else None
    if container and container['running']:
        raise RuntimeError('Cleanup did not reach a terminal container state')
    return {'verified': True, 'actions': observations, 'returncode': process.returncode,
            'seconds': time.monotonic() - began, 'container': container}


async def execute(name, arguments, gpus, *, container=True, cancel_grace_seconds=120):
    if not name.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Job name must be a simple identifier')
    if not 0 < cancel_grace_seconds <= 120:
        raise ValueError('Cancellation checkpoint grace must be positive and at most 120 seconds')
    log_path = ROOT / 'logs' / (name + '.log')
    state_path = ROOT / 'runs/jobs' / (name + '.json')
    resource = resource_key(name, arguments)
    resource_path = ROOT / 'runs/jobs/resources' / (resource + '.json')
    token = secrets.token_hex(8)
    container_name = 'dh-scene-' + name.replace('_', '-').lower() + '-' + token[:12] if container else None
    environment = dict(os.environ, SCENE_GPUS=','.join(map(str, gpus)))
    if container:
        environment.update(SCENE_JOB_NAME=container_name, SCENE_JOB_KEY=name, SCENE_JOB_TOKEN=token)
    command = [str(ROOT / 'run.sh'), *map(str, arguments)] if container else list(map(str, arguments))
    start = time.time()
    with ExitStack() as stack:
        acquire_lock(state_path.with_suffix('.exec.lock'), stack)
        acquire_lock(resource_path.with_suffix('.lock'), stack)
        await refuse_live_prior(state_path)
        await refuse_live_prior(resource_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = stack.enter_context(log_path.open('a'))
        stream.write(json.dumps(dict(event='launch', utc_epoch=start, command=command, gpus=gpus,
                                     container_name=container_name, resource=resource)) + '\n')
        stream.flush()
        launching = asyncio.create_task(asyncio.create_subprocess_exec(*command, cwd=ROOT, env=environment,
            stdout=stream, stderr=asyncio.subprocess.STDOUT, start_new_session=True))
        interrupted_launch = False
        try:
            process = await asyncio.shield(launching)
        except asyncio.CancelledError:
            process = await await_cleanup(launching)
            interrupted_launch = True
        observed = process_identity(process.pid)
        state = dict(status='running', pid=process.pid, supervisor_pid=os.getpid(), start_epoch=start,
                     name=name, command=command, gpus=gpus, log=str(log_path), resource=resource,
                     container=container, container_name=container_name,
                     container_token=token if container else None,
                     process_start_ticks=observed['process_start_ticks'] if observed else None,
                     boot_id=observed['boot_id'] if observed else None)
        def publish():
            save_json(state_path, state)
            save_json(resource_path, state)
        try:
            publish()
            if interrupted_launch:
                raise asyncio.CancelledError()
            returncode = await process.wait()
            observed_container = await owned_container(state) if container else None
            if observed_container and observed_container['running']:
                raise RuntimeError('Job client exited while its owned container still runs')
        except BaseException as error:
            cancelled = isinstance(error, asyncio.CancelledError)
            cleanup = asyncio.create_task(stop_owned_process(process, state, cancel_grace_seconds))
            try:
                cleanup_result = await await_cleanup(cleanup)
            except Exception as cleanup_error:
                cleanup_result = {'verified': False, 'error_type': type(cleanup_error).__name__,
                                  'error': str(cleanup_error), 'returncode': process.returncode}
            state.update(status='cancelled' if cancelled else 'failed', returncode=process.returncode,
                end_epoch=time.time(), elapsed_seconds=time.time() - start,
                cleanup=cleanup_result, error_type=type(error).__name__, error=str(error))
            publish()
            raise
        state.update(status='process_succeeded' if returncode == 0 else 'failed', returncode=returncode,
                     end_epoch=time.time(), elapsed_seconds=time.time() - start,
                     terminal_container_observation=observed_container)
        publish()
    if returncode != 0:
        raise RuntimeError(f'{name} failed with return code {returncode}; see {log_path}')
    return state


async def main(path):
    spec = json.loads(Path(path).read_text())
    if spec['name'] == 'common':
        for name in ('data_receipt.json', 'smoke.json', 'distributed.json'):
            receipt = json.loads((ROOT / 'audit' / name).read_text())
            if receipt['status'] != 'passed':
                raise RuntimeError(f'Common training gate not passed: {name}')
    lock_path = ROOT / 'runs/jobs' / (spec['name'] + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(str(os.getpid()))
        lock.flush()
        # Dependencies are sequential; independent jobs use concurrent coroutines.
        async def stage_at(index):
            if index == len(spec['stages']):
                return
            await asyncio.gather(*(execute(job['name'], job['arguments'], job['gpus'],
                                          container=job.get('container', True)) for job in spec['stages'][index]))
            await stage_at(index + 1)
        await stage_at(0)
        save_json(ROOT / 'runs/jobs' / (spec['name'] + '_complete.json'),
                  dict(status='all_processes_succeeded', spec=str(path), end_epoch=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('spec')
    arguments = parser.parse_args()
    asyncio.run(main(arguments.spec))
