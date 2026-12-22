from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
x=pd.concat([pd.read_csv(ROOT/'D2/final_report/m4_d2_summary.csv'),pd.read_csv(ROOT/'D2/final_report/m5_d2_summary.csv')],ignore_index=True)
x.to_csv(OUT/'matched_architecture_summary.csv',index=False)
models=['factor_linear','trend_graph','patch_linear','patch_graph']
datasets=['ETTh1','ETTh2','Electricity','METR-LA']
fig,axs=plt.subplots(1,2,figsize=(8.5,3.2),layout='constrained')
for ax,arm in zip(axs,['adaptive','outage']):
 q=x[(x.scenario=='outage')&(x.arm==arm)].pivot(index='model',columns='dataset',values='rmse_pct').reindex(index=models,columns=datasets)
 data=q.to_numpy(float)
 image=ax.imshow(np.ma.masked_invalid(data),cmap='RdBu_r',vmin=-35,vmax=35,aspect='auto')
 ax.set_xticks(range(4),datasets,rotation=25)
 ax.set_yticks(range(4),[z.replace('_',' ').title() for z in models])
 ax.set_title('Adaptive normalization' if arm=='adaptive' else 'Outage training')
 for i in range(4):
  for j in range(4):
   v=data[i,j]
   ax.text(j,i,'pending' if np.isnan(v) else f'{v:+.1f}%',ha='center',va='center',fontsize=7,color='white' if np.isfinite(v) and abs(v)>20 else '#222')
fig.colorbar(image,ax=axs,shrink=.85,label='Mean outage RMSE change (%)')
for ext in ['png','pdf']:fig.savefig(OUT/f'matched_all_outage.{ext}',dpi=300)
