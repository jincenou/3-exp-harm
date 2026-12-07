"""Complete the previously frozen temporal metric and exclusive timing stages."""
import asyncio
import time
from jobs import ROOT, execute, save_json


async def phase(stage):
    save_json(ROOT / 'runs/finish.json', dict(status='running', stage=stage, epoch=time.time()))
    await execute('finish_' + stage,
                  ['/mnt/ojc/miniconda3/bin/python', '-B', 'code/finalize.py',
                   '--confirmation', 'reports/val_decision.json', '--stage', stage,
                   '--wait-for-benchmark-gpu'], [], container=False)


async def main():
    try:
        await phase('fvd')
        await phase('benchmark')
    except BaseException as error:
        save_json(ROOT / 'runs/finish.json', dict(status='failed', error=str(error), epoch=time.time()))
        raise
    save_json(ROOT / 'runs/finish.json', dict(status='complete', epoch=time.time()))


if __name__ == '__main__':
    asyncio.run(main())
