"""White-background FID figures drawn exclusively from verified numeric results."""
import argparse,json,csv
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,colors
import fidmath as fm
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau/fid')
GRID=[100,175,250,350,400]
GROUPS=[('A','production'),('A','5k'),('B','production'),('B','5k'),('next50','production')]
TYPES=['rain','night','intersection','parking','construction','congestion']
LABELS={'rain':'Rain','night':'Night','intersection':'Intersection','parking':'Parking','construction':'Construction','congestion':'Congestion'}
PALETTE={'production':'#2878B5','5k':'#D27619'}
def label(exp,version):return ('Next50' if exp=='next50' else exp)+' '+('prod' if version=='production' else '5k')
def finish(fig,path,files):
 for ext in ['png','pdf']:
  p=path.with_suffix('.'+ext);fig.savefig(p,dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.16);files.append({'path':str(p),'sha256':fm.sha(p)})
 plt.close(fig)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['A','B','next50']);a=ap.parse_args()
 folder=ROOT/'reports'/a.experiment if a.experiment else ROOT/'reports'
 report=json.load(open(folder/'summary.json'))
 verify=ROOT/'audit'/('verification_'+a.experiment+'.json' if a.experiment else 'results_verification.json')
 v=json.load(open(verify));assert v['status']=='passed' and v['summary_sha256']==fm.sha(folder/'summary.json')
 table={(s['experiment'],s['version'],s['category']):s for s in report['summaries'] if s['pool']=='main'}
 groups=[g for g in GROUPS if (*g,'all') in table];experiments=[e for e in ['A','B','next50'] if e in report['scope']]
 out=folder/'figures';out.mkdir(exist_ok=True);files=[];plotted=[]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.facecolor':'white','figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 fig,axs=plt.subplots(1,len(experiments),figsize=(max(8.5,5.2*len(experiments)),4.8),squeeze=False)
 for ax,exp in zip(axs[0],experiments):
  entries=[g for g in groups if g[0]==exp]
  for e,version in entries:
   s=table[(e,version,'all')];x=GRID;y=[s['curves'][str(t)]['fid'] for t in GRID];c=PALETTE[version]
   ax.plot(x,y,'-o',color=c,label=version,lw=2,ms=5)
   base=s['curves']['input']['fid'];ax.axhline(base,color=c,ls='--',lw=1,alpha=.75,label=version+' input')
   best=s['fid_best_tau'];ax.scatter([best],[s['curves'][str(best)]['fid']],s=120,facecolors='none',edgecolors=c,lw=2,zorder=4)
   for t,value in zip(x,y):plotted.append({'figure':'01','experiment':e,'version':version,'category':'all','timestep':t,'fid':value,'n_pairs':s['n_pairs']})
  s=table[(*entries[0],'all')]
  name={'A':'A: unedited reconstruction','B':'B: both-visible edits','next50':'Next50: production'}[exp]
  ax.set_title(name+'\n'+f"{s['n_pairs']:,} records / {s['n_scenes']} scenes / {s['n_logs']} logs",fontsize=11)
  ax.set_xticks(GRID);ax.set_xlabel('Timestep');ax.set_ylabel('FID (lower is better)');ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,fontsize=8)
 fig.suptitle('Overall FID curves and unrepaired inputs',fontsize=16,weight='bold',y=.97)
 fig.text(.5,.035,'Same paired records across candidates. Dashed: input. Ring: grid minimum. Panel y-scales differ.',ha='center',fontsize=9)
 fig.subplots_adjust(top=.79,bottom=.17,wspace=.29)
 finish(fig,out/'01_fid_overall',files)
 cmap=colors.ListedColormap(['#E9F0F7','#BDD4E7','#83ACCE','#467EA7','#18577E'])
 cmap.set_bad('#F1F1F1');norm=colors.BoundaryNorm(np.arange(-.5,5.5),cmap.N)
 fig,axs=plt.subplots(1,2,figsize=(max(9,2.1*len(groups)),6.5),squeeze=False)
 for ax,metric in zip(axs[0],['lpips','fid']):
  matrix=np.full((len(TYPES),len(groups)),np.nan)
  for row,cat in enumerate(TYPES):
   for col,g in enumerate(groups):
    s=table.get((*g,cat))
    if not s:continue
    t=s[metric+'_best_tau'];matrix[row,col]=GRID.index(t)
  im=ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto')
  ax.set_xticks(range(len(groups)),[label(*g).replace(' ','\n') for g in groups],fontsize=9)
  ax.set_yticks(range(len(TYPES)),[LABELS[c] for c in TYPES]);ax.set_title(metric.upper()+' minimum',fontsize=13)
  for row,cat in enumerate(TYPES):
   for col,g in enumerate(groups):
    s=table.get((*g,cat))
    if not s:txt='NA';color='#777777'
    else:
     t=s[metric+'_best_tau'];txt=str(t)+(' *' if s['n_logs']<3 else '')+f"\n{s['n_scenes']}s / {s['n_logs']}l";color='white' if GRID.index(t)>=3 else '#17202A'
     plotted.append({'figure':'02','metric':metric,'experiment':g[0],'version':g[1],'category':cat,'best_tau':t,'n_scenes':s['n_scenes'],'n_logs':s['n_logs']})
    ax.text(col,row,txt,ha='center',va='center',fontsize=9,color=color)
  for edge in ax.spines.values():edge.set_visible(False)
 fig.suptitle('Scene types: the best timestep depends on the metric',fontsize=16,weight='bold',y=.97)
 fig.subplots_adjust(top=.86,bottom=.20,left=.12,right=.98,wspace=.4)
 bar=fig.colorbar(im,ax=list(axs[0]),orientation='horizontal',fraction=.035,pad=.18,ticks=range(5));bar.ax.set_xticklabels(GRID);bar.set_label('Candidate timestep',fontsize=9)
 fig.text(.5,.045,'Post-hoc grid minima; s = scenes, l = logs. * Fewer than 3 logs. Overlapping description-based tags; NA = absent.',ha='center',fontsize=9)
 finish(fig,out/'02_fid_lpips_type_minima',files)
 fig,axs=plt.subplots(1,len(groups),figsize=(max(10.5,3.2*len(groups)),5.5),sharey=True,squeeze=False)
 limits=[]
 for g in groups:
  for cat in TYPES:
   s=table.get((*g,cat));p=s['cross_validation']['policies']['eligible_type_only'] if s else None
   if p:limits.append(-100*p['fid_type_gain_vs_fid_global']['relative'])
 span=max([2]+[abs(x)*1.25 for x in limits])
 for ax,g in zip(axs[0],groups):
  ax.axvline(0,color='#777777',lw=1)
  for row,cat in enumerate(TYPES):
   s=table.get((*g,cat));p=s['cross_validation']['policies']['eligible_type_only'] if s else None
   if not p:
    ax.text(.5,row,'NA',transform=ax.get_yaxis_transform(),va='center',ha='center',color='#999999',fontsize=9);continue
   change=-100*p['fid_type_gain_vs_fid_global']['relative']
   ax.plot([0,change],[row,row],color=PALETTE[g[1]],lw=2)
   ax.scatter([change],[row],color=PALETTE[g[1]],s=40,zorder=3)
   ax.annotate(f'{change:+.2f}%',(change,row),xytext=(0,-14),textcoords='offset points',ha='center',fontsize=8)
   plotted.append({'figure':'03','experiment':g[0],'version':g[1],'category':cat,'relative_fid_change_percent':change,'n_eligible_logs':p['n_logs'],'n_pairs':p['n_pairs']})
  ax.set_title(label(*g),fontsize=12);ax.set_xlim(-span,span);ax.set_ylim(5.6,-.6);ax.set_yticks(range(6),[LABELS[c] for c in TYPES]);ax.set_xlabel('FID change (%)');ax.grid(axis='x',alpha=.12)
 fig.suptitle('Does type selection beat a globally tuned timestep?',fontsize=16,weight='bold',y=.98)
 fig.text(.5,.91,'(FID type policy - FID global policy) / FID global policy. Negative is better.',ha='center',fontsize=11)
 fig.text(.5,.065,'Both choices use other acquisition logs. Pooled FID of heldout outputs; only folds with >=2 other same-type logs.',ha='center',fontsize=9)
 fig.text(.5,.03,'Exploratory analysis; no untouched-test or significance claim. Types overlap and cannot be added into one policy.',ha='center',fontsize=9)
 fig.subplots_adjust(top=.81,bottom=.20,left=.10,right=.985,wspace=.25)
 finish(fig,out/'03_fid_type_vs_global',files)
 fields=list(dict.fromkeys(k for row in plotted for k in row))
 with (out/'plotted_values.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(plotted)
 fm.save(out/'receipt.json',{'status':'rendered_pending_visual_review','created_utc':datetime.now(timezone.utc).isoformat(),
 'summary_sha256':fm.sha(folder/'summary.json'),'verification_sha256':fm.sha(verify),'script_sha256':fm.sha(__file__),
 'background':'white','files':files,'plotted_values_sha256':fm.sha(out/'plotted_values.csv')})
 print(json.dumps({'status':'rendered','folder':str(out),'files':len(files)}),flush=True)
if __name__=='__main__':main()
