"""Rebuild the M4 comparison and verify checkpoint selection against logs."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import torch
from feedback_report import generate, DATASETS, run, ARMS, baseline

root = Path(sys.argv[1])
original = (root/'comparison/paired.csv').read_bytes()
generate(root, False, ARMS[1:])
assert original == (root/'comparison/paired.csv').read_bytes()
counts = []
for ds in DATASETS:
    for name in run.MODELS:
        control = baseline(ds,name)
        ref = torch.load(control/'best.pt',weights_only=True,map_location='cpu')['contract']
        for arm in ARMS:
            folder = control if arm=='baseline' else root/arm/ds/name
            state = torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
            cfg = state['contract']
            assert all(cfg[k]==v for k,v in ref.items() if k not in ('code','platform'))
            if arm!='baseline':
                assert all(run.fingerprint(run.PROJECT/p)==h for p,h in cfg['code'].items())
                assert cfg['control_sha256']==run.fingerprint(control/'best.pt')
            history = list(csv.DictReader((folder/'training.csv').open()))
            losses = np.array([[float(r['train_mse']),float(r['val_mse'])] for r in history])
            assert np.isfinite(losses).all()
            assert losses[:,1].argmin()==state['best_epoch']
            assert np.isclose(losses[:,1].min(),state['best_loss'])
            assert len(history)==json.loads((folder/'training.json').read_text())['recorded_epochs']
            assert all(torch.isfinite(v).all() for v in state['model'].values())
            counts.append(len(history))
print(len(counts),'verified fits, epoch range', min(counts),max(counts))
