from pathlib import Path
import hashlib
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2]
paths=list((ROOT/'variance-extended-mps').glob('*/*/full')) + [ROOT/'variance-study-mps'/x for x in ('ETTh1','ETTh2')]
assert len(paths)==11,len(paths)
for folder in paths:
 scores=pd.read_csv(folder/'scores.csv')
 assert len(scores)==156 and set(scores['subset'])=={'all','panel','other'},folder
 assert scores[['mae','rmse']].notna().all().all(),folder
 state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
 assert state['contract']['profile']=='full' and state['contract']['device']=='mps',folder
 digest=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
 assert set(scores.query("mode=='direct'").checkpoint)=={digest},folder
 summary=pd.read_csv(folder/'summary.csv') if 'extended' in str(folder) else None
 if summary is not None:
  assert len(summary)==5 and abs(float(summary.query("scenario=='outage48'").rmse_change_pct.iloc[0])-100*(float(summary.query("scenario=='outage48'").rmse_direct.iloc[0])/float(summary.query("scenario=='outage48'").rmse_adaptive.iloc[0])-1))<1e-8
 print(folder.relative_to(ROOT),'ok')
