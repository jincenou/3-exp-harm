"""Scientific contact sheets of unchanged prediction pixels on fixed held-out frames."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from harmonizer_eval.common import image,lines,read_json,save_json,sha

def main():
    r=Path('runs/scene_20261206');out=r/'reports/visuals';out.mkdir(parents=True,exist_ok=True)
    rows=lines(r/'shared/predicted/scoring_manifest.jsonl');selected=[]
    for scene in sorted({x['scene'] for x in rows}):
        group=[x for x in rows if x['scene']==scene and x['quality']=='30k' and x['cohort']=='long_multi']
        row=group[len(group)//2];rid=row['id'];route=row['selected_method']
        pics=[image(row['paths']['input'],row['sha256']['input']),image(row['paths']['gt'],row['sha256']['gt'])]
        labels=['Input','Real GT'];sources=[]
        for method in ['A0','common','uniform8','uniform16','E0','E1']:
            record=read_json(r/f'shared/{method}/records/{rid}.json');p=Path(record['prediction_path'])
            if sha(p)!=record['prediction_sha256']:raise RuntimeError('Prediction changed')
            with Image.open(p) as pic:pics.append(pic.copy())
            labels.append(method+(' [predicted route]' if method==route else ''))
            sources.append({'method':method,'path':str(p),'sha256':sha(p)})
        fig,axes=plt.subplots(2,4,figsize=(16,5.6),dpi=160)
        for ax,pic,label in zip(axes.flat,pics,labels):ax.imshow(pic);ax.set_title(label,fontsize=11);ax.axis('off')
        fig.suptitle(scene+' / 30k multi / fixed middle scoring frame',fontsize=12)
        fig.tight_layout();target=out/(scene+'.png');fig.savefig(target);plt.close(fig)
        selected.append({'id':rid,'scene':scene,'route':route,
                         'selection':'middle scored frame within each fixed public scene, 30k multi; before new quality scores',
                         'figure':str(target),'figure_sha256':sha(target),'prediction_sources':sources})
    save_json(r/'reports/fixed_visual_samples.json',selected)
    print('FIXED_VISUAL_SAMPLES',[(v['scene'],v['route']) for v in selected])

if __name__=='__main__':main()
