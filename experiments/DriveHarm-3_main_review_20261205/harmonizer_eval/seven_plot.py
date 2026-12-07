"""Standalone white-background LPIPS trends using the existing plotting environment."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
RUN=ROOT/'runs/seven_metrics_512x288_20261206'


def main():
    trends=json.loads((RUN/'evaluation/time_trends.json').read_text())
    groups=['long_multi/test/30k','long_multi/test/5k','long_none/test/30k','long_none/test/5k']
    fig,axes=plt.subplots(2,4,figsize=(16,7),sharex=True,sharey='row',layout='constrained')
    for row,weights in enumerate(('official','trained3000')):
        for col,group in enumerate(groups):
            ax=axes[row,col];values=[r for r in trends if r['weights']==weights and r['condition']==group]
            for scene in ('scene-0018','scene-0103','scene-0637'):
                selected=sorted([r for r in values if r['scene']==scene],key=lambda r:r['third'])
                ax.plot([1,2,3],[r['lpips_A3_minus_A0'] for r in selected],marker='o',label=scene)
            ax.axhline(0,color='.5',lw=.7);ax.set_xticks([1,2,3],['Early','Middle','Late']);ax.grid(alpha=.15)
            ax.set_title(('Original' if row==0 else 'Fine-tuned')+' | '+group.split('/')[-1]+' '+('inserted' if 'multi' in group else 'unedited'))
            if col==0:ax.set_ylabel('LPIPS(A3, GT) - LPIPS(A0, GT)')
    axes[0,0].legend(fontsize=8)
    directory=RUN/'media';directory.mkdir(exist_ok=True)
    fig.savefig(directory/'history_time_trends.png',dpi=180,facecolor='white')
    fig.savefig(directory/'history_time_trends.pdf',facecolor='white');plt.close(fig)
    print('TRENDS_PLOTTED',flush=True)


if __name__=='__main__':main()
