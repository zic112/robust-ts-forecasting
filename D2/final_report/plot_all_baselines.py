from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
x=pd.read_csv(ROOT/'D2/final_report/combined_baselines.csv')
models=['Informer','Autoformer','iTransformer','GAT','factor_linear','trend_graph','patch_linear','patch_graph']
datasets=['ETTh1','ETTh2','Electricity','METR-LA']
fig,axs=plt.subplots(1,2,figsize=(9.0,4.1),layout='constrained')
for ax,scenario in zip(axs,['clean','outage']):
 z=x.pivot(index='model',columns='dataset',values=scenario+'_rmse').reindex(index=models,columns=datasets)
 z=z/z.min(axis=0)-1
 image=ax.imshow(z*100,cmap='YlOrRd',vmin=0,vmax=50,aspect='auto')
 ax.set_xticks(range(4),datasets,rotation=25)
 ax.set_yticks(range(8),[m.replace('_',' ').title() if '_' in m else m for m in models])
 ax.set_title('Clean' if scenario=='clean' else '48-step outage')
 for i in range(8):
  for j in range(4):
   val=z.iloc[i,j]*100
   ax.text(j,i,f'{val:.0f}%',ha='center',va='center',fontsize=6,color='white' if val>35 else '#222')
fig.colorbar(image,ax=axs,shrink=.8,label='RMSE above best model on that dataset (%)')
for ext in ('png','pdf'):fig.savefig(OUT/f'all_baseline_rankings.{ext}',dpi=300)
