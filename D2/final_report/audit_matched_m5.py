from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
root=Path('matched-m5-mps')
meta=json.loads((root/'manifest.json').read_text())
assert meta['host']=='m5' and meta['device']=='mps' and meta['smoke'] is False
rows=[]
for ds in ('ETTh1','ETTh2','METR-LA','Electricity'):
 for model in ('trend_graph','patch_linear'):
  for arm in ('baseline','adaptive','outage'):
   path=root/ds/model/arm
   row=dict(dataset=ds,model=model,arm=arm,trained=(path/'best.pt').exists(),evaluated=(path/'evaluation.json').exists())
   if row['trained'] and (path/'training.json').exists():
    h=pd.read_csv(path/'training.csv')
    info=json.loads((path/'training.json').read_text())
    assert len(h)==info['recorded_epochs'] and np.isclose(h.val_mse.min(),info['best_validation_mse'])
    row['epochs']=len(h)
   if row['evaluated']:
    o=pd.read_csv(path/'origins.csv')
    assert set(o.checkpoint)=={hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()}
    assert len(o)>0 and (o['count']>=0).all() and o['count'].sum()>0
    m=pd.read_csv(path/'metrics.csv')
    assert m[['mae','rmse']].notna().all().all()
    row['origin_rows']=len(o)
    score_origins=o[(o.scenario!='regime')|((o.origin-o.event).abs()<96)]
    grouped=score_origins.groupby(['scenario','severity'])[['sum_abs','sum_squared','count']].sum()
    assert len(grouped)==16 and (grouped['count']>0).all(),path
    clean=o[(o.scenario=='clean')]
    clean_count=clean['count'].sum()
    assert clean_count>0
    clean_mae=clean.sum_abs.sum()/clean_count
    clean_rmse=np.sqrt(clean.sum_squared.sum()/clean_count)
    saved=m[(m.scenario=='clean')&(m.stratum=='all')].iloc[0]
    assert np.isclose(clean_mae,saved.mae,rtol=1e-5,atol=1e-6) and np.isclose(clean_rmse,saved.rmse,rtol=1e-5,atol=1e-6)
   rows.append(row)
f=pd.DataFrame(rows)
f.to_csv('D2/final_report/m5_coverage.csv',index=False)
print(f.to_string(index=False))
print('trained',f.trained.sum(),'evaluated',f.evaluated.sum(),'of',len(f))
s=pd.read_csv(root/'scores.csv',index_col=0)
print('benchmark rows',len(s))
print(s[['clean','mean_fault','worst']].round(4))

scenario_names=['clean','drift','attenuation','noise','spike','time_stretch','time_compress','stuck_sensor','missing_data']
for scenario in scenario_names:
 cache=json.loads((root/(scenario+'.json')).read_text())
 for model,row in s.iterrows():
  assert np.isclose(row[scenario],cache[model],atol=1e-10)
for _,row in s.iterrows():
 faults=row[scenario_names[1:]]
 assert np.isclose(faults.max(),row.worst) and np.isclose(faults.mean(),row.mean_fault)
print('all benchmark scenario caches verified')
