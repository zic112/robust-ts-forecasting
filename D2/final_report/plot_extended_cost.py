from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
base=pd.read_csv(ROOT/'D2/sensorfault/compute.csv').set_index('model')
more=pd.read_csv(ROOT/'D2/final_report/new_model_compute.csv').set_index('model')
scores=pd.concat([pd.read_csv(ROOT/'matched-m4-mps/scores.csv',index_col=0),pd.read_csv(ROOT/'matched-m5-mps/scores.csv',index_col=0)])
labels=[('Paper PatchTST','PatchTST'),('Paper DLinear','DLinear'),('adaptive GAT','GAT'),('factor_linear','Factorized Linear'),('trend_graph','Trend-Graph'),('patch_linear','Patch-Linear'),('patch_graph','Patch-Graph')]
rows=[]
for key,label in labels:
 if key in more.index:
  size=float(more.loc[key,'params']);ms=float(more.loc[key,'ms_b16']);worst=float(scores.loc[key+'_adaptive','worst']);clean=float(scores.loc[key+'_adaptive','clean'])
 else:
  size=float(base.loc[key,'params']);ms=float(base.loc[key,'ms_b16']);worst=float(base.loc[key,'worst']);clean=float(base.loc[key,'clean'])
 rows.append(dict(model=label,params=int(size),ms_b16=ms,clean=clean,worst=worst))
t=pd.DataFrame(rows)
t.to_csv(OUT/'extended_cost.csv',index=False)
fig,ax=plt.subplots(figsize=(7.0,3.7),layout='constrained')
for _,r in t.iterrows():
 color='#555' if r.model in ['PatchTST','DLinear'] else '#3478a3'
 ax.scatter(r.ms_b16,r.worst,s=55,color=color)
 ax.annotate(r.model,(r.ms_b16,r.worst),xytext=(5,6),textcoords='offset points',fontsize=7)
ax.set_xscale('log')
ax.set_xlim(.1,50)
ax.set_ylim(.53,.58)
ax.set_xlabel('CPU forward time, batch of 16 (ms, log scale)')
ax.set_ylabel('Worst-fault ETTh1 MSE')
ax.grid(axis='x',alpha=.2)
for ext in ('png','pdf'):fig.savefig(OUT/f'extended_cost.{ext}',dpi=300)
