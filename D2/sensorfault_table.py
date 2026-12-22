"""Combine the 41 official ETTh1 entries and 12 independently evaluated D2 fits."""
from pathlib import Path
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
out=root/'sensorfault'
tables=root.parent/'SensorFault-Bench/paper_artifact/tables/default_configuration'
p=pd.read_csv(tables/'full_results.csv').query("dataset=='ETTh1'").copy()
v=pd.read_csv(tables/'scenario_summary.csv').query("dataset=='ETTh1'")
wide=v.pivot(index='run_id',columns='scenario',values='err_pert')
p=p.join(wide,on='run_id').rename(columns={'MSE_test':'clean','model_architecture':'architecture','pipeline_id':'training'})
p['source']='Paper'
d=pd.read_csv(out/'scores.csv',index_col=0)
d=d[~d.index.str.startswith('Paper')].copy()
d['architecture']=[k.split()[1] for k in d.index]
d['training']=[k.split()[0] for k in d.index]
d['source']='D2'
cols=['source','architecture','training','clean','mean_fault','worst','ratio','fault',*wide.columns]
assert len(p)==41 and len(d)==12 and len(wide.columns)==8
for df in [p,d]:
    df['worst']=df[wide.columns].max(axis=1)
    df['ratio']=df.worst/df.clean
    df['fault']=df[wide.columns].idxmax(axis=1)
    df['mean_fault']=df[wide.columns].mean(axis=1)
    assert df[cols].notna().all().all()
assert np.allclose(p.worst,p.err_pert_ws) and np.allclose(p.ratio,p.D_w)
assert np.allclose(p.mean_fault,p.err_pert_mean)
all_rows=pd.concat([p[cols],d[cols]]).sort_values('worst')
all_rows.to_csv(out/'all_53.csv',index=False)
html="""<!doctype html><meta charset="utf-8"><title>ETTh1 · SensorFault-Bench</title>
<style>body{font:15px system-ui;margin:24px;color:#15334a}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:9px;border-bottom:1px solid #ccdbe1;text-align:right}th{position:sticky;top:0;background:#15334a;color:white}tr:has(td:first-child.d2){background:#ddf5ed}tr:hover{background:#fff2c8!important}</style>
<h1>ETTh1 · SensorFault-Bench</h1>
<p>41 paper entries and 12 D2 checkpoints (green), sorted by worst fault MSE. Lower is better. Ratio = worst MSE / clean MSE. Mean fault excludes clean.</p>
<p>10,000 sampled histories · 96 → 96 · seven variables · seed 341970080. D2 used frozen checkpoints and no oracle masks. Values are standardized MSE except ratio.</p>
"""
(out/'comparison.html').write_text(html+all_rows.to_html(index=False,border=0,float_format=lambda x:f'{x:.5f}').replace('<td>D2</td>','<td class="d2">D2</td>'))
print(all_rows.query("source=='D2' or training=='baseline'")[cols[:8]].round(4).to_string(index=False))
