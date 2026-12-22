"""CPU forward cost for archived ETTh1 adaptive matched architectures."""
import time
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import run
from matched import Candidate
from interventions import adaptive_stats

ROOT=run.PROJECT
torch.set_num_threads(1)
data=run.load_data(ROOT/'data','ETTh1')
x=torch.from_numpy(run.windows(data.series,np.arange(16)+data.bounds[-1][0]+96)[0])
rows=[]
for name,host in [('factor_linear','m4'),('patch_graph','m4'),('trend_graph','m5'),('patch_linear','m5')]:
 folder=ROOT/f'matched-{host}-mps'/'ETTh1'/name/'adaptive'
 state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
 model=Candidate(name,7).eval()
 model.load_state_dict(state['model'])
 row=dict(model=name,params=sum(p.numel() for p in model.parameters()))
 with torch.inference_mode():
  for batch in (1,16):
   z=x[:batch]
   mask=torch.ones_like(z,dtype=torch.bool)
   def forward():
    mean,scale=adaptive_stats(z,mask)
    return model.forecast((z-mean)/scale)*scale+mean
   for _ in range(10):y=forward()
   assert y.shape==z.shape and torch.isfinite(y).all()
   timings=[]
   for _ in range(51):
    start=time.perf_counter_ns()
    forward()
    timings.append((time.perf_counter_ns()-start)/1e6)
   row[f'ms_b{batch}']=float(np.median(timings))
   row[f'p90_b{batch}']=float(np.percentile(timings,90))
 rows.append(row)
 print(row,flush=True)
pd.DataFrame(rows).to_csv(ROOT/'D2/final_report/new_model_compute.csv',index=False)
