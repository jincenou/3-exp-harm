import argparse, signal, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--trial')
p.add_argument('--ready')
p.add_argument('--checkpoint')
p.add_argument('--ignore', action='store_true')
p.add_argument('--finish', action='store_true')
a=p.parse_args()
def stop(signum, frame):
    time.sleep(0.12)
    Path(a.checkpoint).write_text('SIGTERM checkpoint complete')
    raise SystemExit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if a.ignore else stop)
Path(a.ready).write_text('ready')
if not a.finish:
    while True:
        time.sleep(0.1)
