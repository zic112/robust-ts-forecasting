from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
comparison=pd.read_csv(ROOT/'D2/runs/m4-reviewed/comparison/paired.csv')
# Balanced pairwise percentages from the audited matched comparison.
fig,ax=plt.subplots(figsize=(6.7,2.6),layout='constrained')
for offset,(arm,label,color) in enumerate([('adaptive','Adaptive normalization','#3478a3'),('outage','Outage training','#d0782c')]):
    rows=comparison[comparison.arm==arm]
    vals=[]
    for scenario in ('clean','drift','regime','outage'):
        x=rows[rows.scenario==scenario]
        if scenario!='clean':x=x[x.severity>0]
        vals.append(x.groupby(['dataset','model']).rmse_pct.mean().mean())
    ax.bar([i+(-.19 if offset==0 else .19) for i in range(4)],vals,width=.36,label=label,color=color)
ax.axhline(0,color='#333333',lw=.8)
ax.set_xticks(range(4),['Clean','Drift','Regime','Outage'])
ax.set_ylabel('Mean change in RMSE (%)')
ax.legend(frameon=False,ncol=2,loc='upper center')
fig.savefig(OUT/'training_ablations.pdf')
fig.savefig(OUT/'training_ablations.png')
plt.close(fig)

scores=pd.read_csv(ROOT/'D2/sensorfault/scores.csv',index_col=0)
extra=pd.read_csv(ROOT/'matched-m4-mps/scores.csv',index_col=0)
scores=pd.concat([scores,extra])
keep=['Paper PatchTST','Paper DLinear','adaptive GAT','patch_graph_baseline','patch_graph_adaptive','factor_linear_adaptive']
fig,ax=plt.subplots(figsize=(6.7,2.8),layout='constrained')
for i,name in enumerate(keep):
    ax.scatter(scores.loc[name,'clean'],scores.loc[name,'worst'],s=55,label=name)
    ax.annotate(name.replace('Paper ','').replace('patch_graph_','Patch-Graph ').replace('factor_linear_','Factor-Linear ').replace('adaptive GAT','GAT adaptive'),(scores.loc[name,'clean'],scores.loc[name,'worst']),xytext=(5,5 if i%2 else -11),textcoords='offset points',fontsize=7)
ax.set_xlim(.415,.47)
ax.set_ylim(.53,.59)
ax.set_xlabel('Clean MSE')
ax.set_ylabel('Worst fault MSE')
fig.savefig(OUT/'sensorfault_comparison.pdf')
fig.savefig(OUT/'sensorfault_comparison.png')
plt.close(fig)
