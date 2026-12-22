from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})

# The same baseline is used for both independent training arms.
p=pd.read_csv(ROOT/'D2/runs/m4-reviewed/comparison/paired.csv')
fig,ax=plt.subplots(figsize=(7.0,3.4),layout='constrained')
for arm,color,label in [('adaptive','#3478a3','Adaptive'),('outage','#d0782c','Outage training')]:
 q=p[(p.arm==arm)&(p.scenario=='outage')&(p.severity>0)]
 y=q.groupby('severity').rmse_pct.mean().reindex([6,12,24,48])
 ax.plot(y.index,y.values,'o-',lw=2,color=color,label=label)
ax.axhline(0,color='#444',lw=.8)
ax.set_xticks([6,12,24,48])
ax.set_xlabel('Missing steps at end of input')
ax.set_ylabel('Mean paired RMSE change (%)')
ax.legend(frameon=False)
for ext in ['png','pdf']:fig.savefig(OUT/f'outage_by_length.{ext}')
plt.close(fig)

# GAT direct shrinkage plus the three completed additional backbones, same MPS device.
frames=[]
q=pd.read_csv(ROOT/'variance-study-mps/summary.csv')
q['model']='GAT'
frames.append(q)
for path in sorted((ROOT/'variance-extended-mps').glob('*/*/full/summary.csv')):
 frames.append(pd.read_csv(path))
v=pd.concat(frames,ignore_index=True)
v.to_csv(OUT/'variance_all_completed.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(9.2,4),layout='constrained',sharey=True)
for ax,dataset in zip(axs,['ETTh1','ETTh2','Electricity']):
 t=v[(v.dataset==dataset)&(v.scenario=='outage48')].set_index('model').reindex(['GAT','iTransformer','Autoformer','Informer'])
 ax.barh(t.index,t.rmse_change_pct,color=['#3a789f' if x<0 else '#cb7952' for x in t.rmse_change_pct])
 ax.axvline(0,color='#222',lw=.8)
 ax.set_title(dataset)
 ax.set_xlabel('RMSE change (%)')
 ax.invert_yaxis()
 ax.grid(axis='x',alpha=.2)
fig.suptitle('Direct variance versus pooled variance at 48 missing steps')
for ext in ['png','pdf']:fig.savefig(OUT/f'variance_outage48.{ext}')
plt.close(fig)

# External benchmark is the only shared paper task.
c=pd.read_csv(ROOT/'D2/sensorfault/compute.csv').set_index('model')
names=['Paper PatchTST','adaptive GAT','Paper DLinear','adaptive iTransformer']
fig,axs=plt.subplots(1,2,figsize=(8.0,3.0),layout='constrained')
for name,color in zip(names,['#32589f','#c85d4b','#54a06a','#9c78a0']):
 row=c.loc[name]
 axs[0].scatter(row['clean'],row['worst'],s=85,color=color,label=name.replace('Paper ','').replace('adaptive ','adaptive '))
 axs[1].bar(name.replace('Paper ','').replace('adaptive ','adaptive '),row['ms_b16'],color=color)
axs[0].set_xlabel('Clean MSE')
axs[0].set_ylabel('Worst fault MSE')
axs[0].legend(frameon=False,fontsize=7)
axs[1].set_ylabel('CPU forward time per batch of 16 (ms)')
axs[1].tick_params(axis='x',rotation=35)
for ext in ['png','pdf']:fig.savefig(OUT/f'accuracy_cost.{ext}')
plt.close(fig)
