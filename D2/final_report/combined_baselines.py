from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
rows=[]
for ds in ('ETTh1','ETTh2','Electricity','METR-LA'):
 for model in ('Informer','Autoformer','iTransformer','GAT','factor_linear','patch_graph','trend_graph','patch_linear'):
  if model in ('Informer','Autoformer','iTransformer','GAT'):
   folder=ROOT/'D2/runs'/('baseline' if ds in ('ETTh1','ETTh2') else 'baseline-extended')/ds/model
  else:
   host='m4' if model in ('factor_linear','patch_graph') else 'm5'
   folder=ROOT/f'matched-{host}-mps'/ds/model/'baseline'
  p=folder/'origins.csv'
  assert p.exists(),p
  o=pd.read_csv(p)
  result={'dataset':ds,'model':model}
  for scenario in ('clean','drift','regime','outage'):
   t=o[o.scenario==scenario].copy()
   severity=t.severity.max()
   t=t[t.severity==severity]
   if scenario=='regime':
    t=t[(t.origin+96>t.event)&(t.origin-96<t.event)]
   assert len(t)>0 and t['count'].sum()>0,(folder,scenario)
   result[scenario+'_mae']=t.sum_abs.sum()/t['count'].sum()
   result[scenario+'_rmse']=(t.sum_squared.sum()/t['count'].sum())**.5
  rows.append(result)
pd.DataFrame(rows).to_csv(ROOT/'D2/final_report/combined_baselines.csv',index=False)
print(pd.DataFrame(rows)[['dataset','model','clean_rmse','outage_rmse']].round(3).to_string(index=False))
