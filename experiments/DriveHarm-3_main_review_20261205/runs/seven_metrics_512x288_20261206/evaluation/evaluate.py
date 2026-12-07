"""Local reproducibility entry. Existing hash-verified feature jobs are reused."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['features','asset-fid','collect','media','audit','package','all'],default='all');a=p.parse_args()
    stages=['features','asset-fid','collect','media','audit','package'] if a.stage=='all' else [a.stage]
    for stage in stages:
        if stage=='features':command=['python','-u','-m','harmonizer_eval.seven_launch','--gpus','0','1','2','3','4','5','6','7']
        elif stage=='asset-fid':command=['python','-u','-m','harmonizer_eval.seven_asset_distance']
        elif stage=='package':command=['python','-u','-m','harmonizer_eval.seven_package']
        else:
            module={'collect':'seven_collect','media':'seven_media','audit':'seven_audit'}[stage]
            command=['bash',str(ROOT/'run_eval.sh'),'--score','-m','harmonizer_eval.'+module]
        subprocess.run(command,cwd=ROOT,check=True)
        if stage=='media':
            subprocess.run(['/mnt/ojc/miniconda3/envs/splatad/bin/python','-m','harmonizer_eval.seven_plot'],cwd=ROOT,
                env=dict(os.environ,MPLCONFIGDIR=str(ROOT/'runs/seven_metrics_512x288_20261206/cache/mpl')),check=True)


if __name__=='__main__':main()
