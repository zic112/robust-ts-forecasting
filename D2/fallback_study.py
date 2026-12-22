"""Fixed-checkpoint 48-step fallback replication and boundary checks."""
import argparse,json
from pathlib import Path
import run
from run import torch,np,D2,PROJECT
import pandas as pd
from ablate import stats
from protocol import origins,windows,outage_mask,outage,OFFSETS,WINDOW

@torch.inference_mode()
def score(d,name,device,gap,root):
    folder=D2/'runs/m4-reviewed/adaptive'/d.name/name
    fp=run.fingerprint(folder/'best.pt')
    assert fp==json.loads((folder/'evaluation.json').read_text())['checkpoint_sha256']
    path=root/f'{d.name}-{name}-{gap}.csv'
    if path.exists():
        saved=pd.read_csv(path)
        assert set(saved.checkpoint)=={fp}
        return saved
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert state['contract']['data']==d.metadata() and state['contract']['arm']=='adaptive'
    model=run.open_model(name,device,d).eval()
    model.load_state_dict(state['model'])
    at=origins(d.bounds[-1],4)
    mask=outage_mask(d.panel,gap,len(d.channels))
    panel=np.zeros(len(d.channels),bool)
    panel[d.panel]=True
    parts={'all':slice(None),'panel':panel,'other':~panel}
    sums={k:np.zeros(5) for k in parts}
    activated=0
    for batch in np.array_split(at,(len(at)+15)//16):
        x,y=windows(d.series,batch)
        valid=np.broadcast_to(mask,x.shape).copy()
        if d.observed is not None:
            valid &= d.observed[batch[:,None]+OFFSETS[:WINDOW]]
        active=~valid[:,-48:].any(1)&valid[:,:48].any(1)
        activated+=active.sum()
        z=torch.from_numpy(outage(x,mask)).to(device)
        obs=torch.from_numpy(valid).to(device)
        mu,sd=stats(z,obs,'adaptive')
        alt,scale=stats(z,obs,'historical')
        unchanged=torch.from_numpy(~active).to(device)
        for l,r in [(mu,alt),(sd,scale)]:
            assert torch.allclose(l.squeeze(1)[unchanged],r.squeeze(1)[unchanged],rtol=1e-5,atol=1e-6)
        def err(center,std):
            pred=model.project_targets(model.forecast((z-center)/std)*std+center).cpu().numpy()
            assert np.isfinite(pred).all()
            return np.abs(pred-y)
        base=err(mu,sd)
        other=err(alt,scale) if active.any() else base
        observed=d.target_mask(batch)
        for k,cols in parts.items():
            a,b=base[:,:,cols],other[:,:,cols]
            if observed is not None:
                v=observed[:,:,cols]
                a,b=a[v],b[v]
            sums[k]+=[a.size,a.sum(dtype=float),np.square(a).sum(dtype=float),b.sum(dtype=float),np.square(b).sum(dtype=float)]
    rows=[]
    for k,(n,a,b,c,e) in sums.items():
        rows.append(dict(dataset=d.name,model=name,gap=gap,subset=k,origins=len(at),count=int(n),activated=int(activated),
                         mae=a/n,rmse=np.sqrt(b/n),fallback_mae=c/n,fallback_rmse=np.sqrt(e/n),
                         mae_pct=100*(c/a-1),rmse_pct=100*(np.sqrt(e/b)-1),checkpoint=fp))
    assert sums['all'][0]==sums['panel'][0]+sums['other'][0]
    if gap==48:
        ref=pd.read_csv(folder/'metrics.csv').query("scenario=='outage' and severity==48 and stratum=='all'").iloc[0]
        assert int(ref.origins)==len(at)
        for metric in ['mae','rmse']:
            delta=rows[0][metric]-ref[metric]
            rows[0]['replay_'+metric+'_delta']=delta
            if not np.isclose(rows[0][metric],ref[metric],rtol=1e-4,atol=1e-5):
                print("REPLAY FLAG",d.name,name,metric,delta,flush=True)
                if device.type=='mps':raise ValueError('MPS replay differs from reference')
        # Same-device comparison is primary. Retain cross-device discrepancies for audit.

    elif d.name in run.DATASETS:
        assert activated==0
    print(d.name,name,gap,round(rows[0]['rmse_pct'],2),flush=True)
    run.write_csv(path,rows)
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['mps','cpu'],default='mps')
    args=parser.parse_args()
    if args.device=='mps' and not torch.backends.mps.is_available():parser.error('MPS unavailable')
    torch.set_num_threads(2)
    root=PROJECT/('fallback-study-'+args.device)
    with run.run_lock(root):
        meta={p:run.fingerprint(D2/p) for p in ('fallback_study.py','ablate.py','interventions.py','protocol.py')}
        meta['backbone']=run.fingerprint(PROJECT/'d2_forecasters.py')
        manifest=root/'manifest.json'
        if manifest.exists():assert json.loads(manifest.read_text())==meta
        run.json_file(manifest,meta)
        frames=[]
        for ds in ['ETTh2','ETTh1','METR-LA','Electricity']:
            data=run.load_data(PROJECT/'data',ds)
            for name in ['GAT','iTransformer','Autoformer','Informer']:
                for gap in ([48,47] if ds in run.DATASETS else [48]):
                    frames.append(score(data,name,torch.device(args.device),gap,root))
        pd.concat(frames).to_csv(root/'scores.csv',index=False)
    from fallback_report import report
    report(root)
if __name__=='__main__':main()
