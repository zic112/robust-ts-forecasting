from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
x=pd.read_csv(ROOT/'D2/final_report/m4_d2_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(8.2,3.0),layout='constrained',sharey=True)
for ax,model in zip(axs,['factor_linear','patch_graph']):
 t=x[(x.model==model)&(x.scenario=='outage')].pivot(index='dataset',columns='arm',values='rmse_pct')
 t=t.loc[['ETTh1','ETTh2','Electricity','METR-LA']]
 labels=['ETTh1','ETTh2','Electricity','METR-LA']
 for i,(arm,color) in enumerate([('adaptive','#3478a3'),('outage','#d0782c')]):
  ax.bar([j+(-.18 if i==0 else .18) for j in range(4)],t[arm],width=.35,color=color,label='Adaptive' if i==0 else 'Outage training')
 ax.axhline(0,color='#333',lw=.8)
 ax.set_title(model.replace('_',' ').title())
 ax.set_xticks(range(4),labels,rotation=35)
 ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Mean outage RMSE change (%)')
axs[1].legend(frameon=False,fontsize=8)
for ext in ('png','pdf'):fig.savefig(OUT/f'm4_architecture_outage.{ext}',dpi=300)
