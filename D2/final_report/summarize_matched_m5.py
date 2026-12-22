from pathlib import Path
import pandas as pd
root=Path('matched-m5-mps')
frames=[]
for ds in ('ETTh1','ETTh2','Electricity','METR-LA'):
 for model in ('trend_graph','patch_linear'):
  for arm in ('baseline','adaptive','outage'):
   p=root/ds/model/arm/'metrics.csv'
   if not p.exists():continue
   d=pd.read_csv(p)
   d=d[(((d.scenario!='regime')&(d.stratum=='all'))|((d.scenario=='regime')&(d.stratum=='transition')))&((d.scenario=='clean')|(d.severity>0))].copy()
   if d.scenario.eq('regime').any():
    d=d[(d.scenario!='regime')|(d.event.notna())]
    # Published main regime rows are pooled event summaries; keep their event labels.
   d['arm']=arm
   frames.append(d[['dataset','model','arm','scenario','severity','event','mae','rmse']])
t=pd.concat(frames)
# Mean severity scores from full per-condition metric rows, baseline matched by condition.
base=t[t.arm=='baseline'][['dataset','model','scenario','severity','event','mae','rmse']]
r=t.merge(base,on=['dataset','model','scenario','severity','event'],suffixes=('','_base'),validate='m:1')
for k in ('mae','rmse'):r[k+'_pct']=100*(r[k]/r[k+'_base']-1)
r.to_csv('D2/final_report/m5_d2_conditions.csv',index=False)
summary=r.groupby(['dataset','model','arm','scenario'])[['mae','rmse','mae_pct','rmse_pct']].mean().reset_index()
summary.to_csv('D2/final_report/m5_d2_summary.csv',index=False)
print(summary[summary.arm!='baseline'][['dataset','model','arm','scenario','rmse_pct']].round(2).to_string(index=False))
