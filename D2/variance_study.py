"""Matched GAT fit changing only the variance shrinkage formula."""
import argparse
from unittest.mock import patch
import ablate as a
from ablate import torch,run,np,pd,D2,PROJECT,EPS,json

standard=a.stats

def direct(x,mask,mode):
    if mode!='direct':
        return standard(x,mask,mode)
    v=mask[:,-48:]
    z=torch.where(v,x[:,-48:],0.)
    n=v.sum(1,keepdim=True).to(x.dtype)
    total=z.sum(1,keepdim=True)
    local=total/n.clamp_min(1)
    ss=torch.where(v,(z-local).square(),0.).sum(1,keepdim=True)
    return total/(n+12),((ss+12)/(n+12)+EPS).sqrt()

def check():
    x=torch.tensor([1.,3.]).repeat(1,48).unsqueeze(-1)
    for gap in [0,6,24,47,48]:
        mask=torch.ones_like(x,dtype=torch.bool)
        if gap:mask[:,-gap:]=False
        mu,s=direct(x,mask,'direct')
        old,s0=standard(x,mask,'adaptive')
        torch.testing.assert_close(mu,old)
        n=48-gap
        local=x[:,-48:][:,:n].mean() if n else torch.tensor(0.)
        w=n/(n+12)
        torch.testing.assert_close(s0.square(),s.square()+w*(1-w)*local.square())

def fit(ds,device,root,smoke):
    d=run.load_data(PROJECT/'data',ds)
    assert d.digest==json.loads((D2/'data_sources.json').read_text())[ds]['sha256']
    path=root/(ds+'-smoke' if smoke else ds)
    cfg=dict(run.contract(d,'GAT',device,smoke),arm='adaptive',estimator='direct')
    for f in ['variance_study.py','ablate.py','interventions.py','training_arms.py']:
        cfg['code']['D2/'+f]=run.fingerprint(D2/f)
    with patch.object(a,'stats',direct),patch.object(a.training_arms,'adaptive_predict',a.partial(a.training_predict,mode='direct')):
        run.train(d,'GAT',device,path,cfg)
        models={k:a.load(d,a.refpath(ds,k),device) for k in ['original','adaptive']}
        models['historical']=models['adaptive']
        models['direct']=a.load(d,path,device)
        a.evaluate(d,models,device,path,smoke)
    t=pd.read_csv(path/'scores.csv')
    assert len(t)==156 and np.isfinite(t[['mae','rmse']]).all().all()
    z=t.query("subset=='all'").copy()
    z.loc[(z.scenario=='outage')&(z.severity==48),'scenario']='outage48'
    return z.groupby(['dataset','mode','scenario'])[['mae','rmse']].mean().reset_index()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['mps','cpu'],default='mps')
    args=parser.parse_args()
    if args.device=='mps' and not torch.backends.mps.is_available():parser.error('MPS unavailable')
    torch.set_num_threads(2)
    check()
    root=PROJECT/('variance-study-'+args.device)
    with run.run_lock(root):
        frames=[]
        for ds in ['ETTh2','ETTh1']:
            fit(ds,torch.device(args.device),root,True)
            frames.append(fit(ds,torch.device(args.device),root,False))
            table=pd.concat(frames).pivot(index=['dataset','scenario'],columns='mode',values=['rmse','mae'])
            for k in ['rmse','mae']:
                table[k,'change_pct']=100*(table[k,'direct']/table[k,'adaptive']-1)
            table.columns=['_'.join(k) for k in table.columns]
            table.to_csv(root/'summary.csv')
            print(table.round(4).to_string())
