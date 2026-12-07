"""Run the user-authorized FID-first sequence; leave FVD/timing unstarted."""
import asyncio
import time
from jobs import ROOT, execute, save_json


async def phase(stage):
    save_json(ROOT / 'runs/fid_first.json', dict(status='running', stage=stage, epoch=time.time()))
    await execute('fid_first_' + stage,
                  ['/mnt/ojc/miniconda3/bin/python', '-B', 'code/finalize.py',
                   '--confirmation', 'reports/val_decision.json', '--stage', stage],
                  [], container=False)


async def main():
    try:
        await phase('assign')
        await phase('evaluate')
        await phase('analyze')
        await phase('distribution')
    except BaseException as error:
        save_json(ROOT / 'runs/fid_first.json', dict(status='failed', error=str(error), epoch=time.time()))
        raise
    save_json(ROOT / 'runs/fid_first.json', dict(status='complete', epoch=time.time(),
              result='reports/distribution/test/summary.json',
              remaining='FVD and exclusive inference benchmark retained for the broader experiment; awaiting user additions before launching further tests'))


if __name__ == '__main__':
    asyncio.run(main())
