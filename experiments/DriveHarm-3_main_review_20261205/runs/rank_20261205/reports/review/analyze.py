"""Post-evaluation inspection only: saved tensors and logs; no model loading."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

OUT=Path(__file__).resolve().parent
RUN=OUT.parent.parent


def read(path):return json.loads(Path(path).read_text())
def lines(path):return list(map(json.loads,Path(path).read_text().splitlines()))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    rows=[read(p) for p in sorted((RUN/'interventions/normal/records').glob('*.json'))]
    assert len(rows)==2810
    regions={}
    for layer in ('4','9','14','19'):
        selected=[r['layers'][layer]['regions'] for r in rows
                  if all(r['layers'][layer]['regions'][k]['n']>0 for k in ('asset_intersecting_tokens','outside_asset_tokens'))]
        asset=np.array([r['asset_intersecting_tokens']['relative_mean'] for r in selected])
        background=np.array([r['outside_asset_tokens']['relative_mean'] for r in selected])
        sa=np.array([r['asset_intersecting_tokens']['strength_mean'] for r in selected])
        sb=np.array([r['outside_asset_tokens']['strength_mean'] for r in selected])
        regions[layer]={'paired_images':len(selected),'asset_relative_mean':asset.mean(0).tolist(),
            'background_relative_mean':background.mean(0).tolist(),
            'within_image_asset_minus_background_relative':(asset-background).mean(0).tolist(),
            'asset_strength_mean':float(sa.mean()),'background_strength_mean':float(sb.mean()),
            'within_image_asset_minus_background_strength':float((sa-sb).mean())}
    save(OUT/'routing_regions.json',{'status':'complete','records':2810,'layers':regions,
        'aggregation':'Equal image mean over images containing both regions; descriptive, no semantic expert labels',
        'mask_rule':'Latent cells intersecting the original asset mask via adaptive maximum pooling; background is the complement'})
    members={r['pair_id']:r for r in lines(RUN/'data/val.jsonl')};maps=sorted((RUN/'interventions/normal/visuals').glob('*.npz'))
    assert len(maps)==20
    figures=[]
    for path in maps:
        row=members[path.stem];fig=plt.figure(figsize=(18,10),layout='constrained')
        grid=fig.add_gridspec(5,9,height_ratios=[2.4,1,1,1,1])
        ax=fig.add_subplot(grid[0,:5])
        with Image.open(row['input']) as im:ax.imshow(im.convert('RGB'))
        ax.axis('off');ax.set_title('Input: '+row['scene']+' / '+row['camera'],fontsize=11)
        ax=fig.add_subplot(grid[0,5:]);ax.axis('off')
        ax.text(0,.8,'Frozen rank final3208; original validation sample\n'+path.stem+
            '\nStrength: fixed scale [0,2]\nRelative coefficients: fixed scale [0.75,1.25], neutral=1\nAll four layers use the same scales. No per-map contrast stretching.',fontsize=11)
        clipped=0;total=0
        with np.load(path,allow_pickle=False) as arrays:
            for i,layer in enumerate((4,9,14,19)):
                s=arrays[f'{layer}_strength'][0,0,:,:,0];c=arrays[f'{layer}_relative'][0,0]
                assert s.shape==(36,64) and c.shape==(36,64,8)
                for j in range(9):
                    ax=fig.add_subplot(grid[i+1,j]);data=s if j==0 else c[:,:,j-1]
                    lower,upper=(0,2) if j==0 else (.75,1.25)
                    artist=ax.imshow(data,vmin=lower,vmax=upper,cmap='viridis' if j==0 else 'coolwarm',interpolation='nearest')
                    ax.set_xticks([]);ax.set_yticks([])
                    label='s' if j==0 else 'c'+str(j)
                    ax.set_title(f'L{layer} {label}\n{data.min():.3f} .. {data.max():.3f}',fontsize=9)
                    clipped+=int(((data<lower)|(data>upper)).sum());total+=data.size
                    if j in (0,8):fig.colorbar(artist,ax=ax,fraction=.025,pad=.01)
        target=OUT/f'gates_{path.stem}.png';fig.savefig(target,dpi=100);plt.close(fig)
        figures.append({'pair_id':path.stem,'scene':row['scene'],'path':str(target),'clipped_values':clipped,'values':total})
    save(OUT/'gate_figures.json',{'status':'complete','figures':figures,'source_npz_files':20,'source_checkpoint':'rank_final3208'})
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');curves={}
    for mode in ('static','strength','rank'):
        logs=lines(RUN/f'training/{mode}/validation.jsonl')
        curves[mode]=[{'step':r['step'],'mean':r['mean'],'records':len(r['pairs'])} for r in logs]
        assert all(len(r['pairs'])==160 for r in logs)
        ax.plot([r['step'] for r in logs],[r['mean'] for r in logs],label=mode)
    ax.set(xlabel='Additional updates',ylabel='LPIPS (160 fixed validation diagnostics)',title='Training diagnostics: not full validation or test')
    ax.legend();fig.savefig(OUT/'validation_curve.png',dpi=160);plt.close(fig)
    save(OUT/'training_diagnostics.json',{'status':'complete','curves':curves,'checkpoint_selection':'fixed final3208; no minimum-score selection',
        'interpretation':'The diagnostic continues improving near the final budget; complete convergence has not been established'})
    print('SAVED_REVIEW_DIAGNOSTICS',len(figures),'gating figures',flush=True)


if __name__=='__main__':main()
