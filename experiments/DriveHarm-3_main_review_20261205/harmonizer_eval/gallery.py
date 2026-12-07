"""Fixed preflight cases, with both qualities and all six candidates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from .common import *


def main():
    keys=list(dict.fromkeys(r['id'].rsplit('__',1)[0] for r in read_json(RUN/'audit/parity_report.json')['results']))
    rows=lines(RUN/'manifests/records.jsonl')
    selected=[next(r for r in rows if r['key']==key and r['quality']==q) for key in keys for q in ('production','5k')]
    names=['gt','input',*(f't{t}' for t in GRID)]
    fig,axes=plt.subplots(len(selected),8,figsize=(28,2.2*len(selected)),layout='constrained')
    for i,row in enumerate(selected):
        for j,name in enumerate(names):
            path=RUN/'visuals'/row['id']/(name+'.png')
            with Image.open(path) as im:axes[i,j].imshow(im)
            if row['box'] is not None:
                x0,y0,x1,y1=row['box'];axes[i,j].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,lw=.7,edgecolor='#ff4040'))
            axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if i==0:axes[i,j].set_title(name)
            if j==0:axes[i,j].set_ylabel(row['experiment']+' / '+row['quality']+'\n'+row['key'][:12])
    fig.suptitle('Fixed preflight cases | red: frozen own ROI | all prediction pixels verified against formal RGB hashes')
    directory=RUN/'reports/figures';directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/'fixed_examples.png',dpi=160,bbox_inches='tight');plt.close(fig)
    save_json(RUN/'audit/gallery_members.json',{'selection':'preflight samples, paired qualities; chosen before full inference',
        'members':[{'id':r['id'],'split':r['split'],'box':r['box']} for r in selected]})
    print(directory/'fixed_examples.png',flush=True)


if __name__=='__main__':main()
