"""Paired GAT normalization and historical fallback experiments."""
import argparse, json, shutil
from functools import partial
import run
from run import torch, np, D2, PROJECT
import pandas as pd
import training_arms
from protocol import origins,windows,drift,regime,event_origins,event_strata,outage,outage_mask,SEVERITIES,OUTAGE_STEPS
from interventions import adaptive_stats,full_window_stats,EPS

HOSTS={'m5':'ETTh2','m4':'ETTh1'}
SETTINGS={'original':(96,0),'masked96':(96,0),'recent48':(48,0),'prior96':(96,12),
          'adaptive':(48,12),'historical':(48,12)}

def stats(x,mask,mode):
    if mode=='original': return full_window_stats(x)
    if mode=='adaptive': return adaptive_stats(x,mask)
    w,prior=SETTINGS[mode]
    values,valid=x[:,-w:],mask[:,-w:]
    if w==48:
        empty=~valid.any(1,keepdim=True)
        valid=torch.where(empty,mask[:,:48],valid)
        values=torch.where(empty,x[:,:48],values)
    n=valid.sum(1,keepdim=True).to(x.dtype)
    values=torch.where(valid,values,0.)
    den=(n+prior).clamp_min(1)
    center=values.sum(1,keepdim=True)/den
    if prior:
        var=((values.square().sum(1,keepdim=True)+prior)/den-center.square()).clamp_min(0)
    else:
        var=torch.where(valid,(values-center).square(),0.).sum(1,keepdim=True)/den
        var=torch.where(n==0,torch.ones_like(var),var)
    return center,(var+EPS).sqrt()

def forecast(model,x,mask,mode):
    mu,sd=stats(x,mask,mode)
    return model.project_targets(model.forecast((x-mu)/sd)*sd+mu)

def training_predict(model,x,data,at,*,mode):
    assert data.observed is None
    return forecast(model,x,torch.ones_like(x,dtype=torch.bool),mode)

def fit(data,mode,device,root,smoke):
    path=root/mode
    cfg=dict(run.contract(data,'GAT',device,smoke),arm='adaptive',estimator=mode)
    for f in ['ablate.py','training_arms.py','interventions.py']:
        cfg['code']['D2/'+f]=run.fingerprint(D2/f)
    original=training_arms.adaptive_predict
    try:
        training_arms.adaptive_predict=partial(training_predict,mode=mode)
        run.train(data,'GAT',device,path,cfg)
    finally:
        training_arms.adaptive_predict=original
    return path

def refpath(ds,mode):
    group=('baseline' if ds in run.DATASETS else 'baseline-extended') if mode=='original' else 'm4-reviewed/adaptive'
    return D2/'runs'/group/ds/'GAT'

def load(data,path,device):
    best=path/'best.pt'
    digest=run.fingerprint(best)
    state=torch.load(best,map_location='cpu',weights_only=True)
    contract=state['contract']
    current=run.contract(data,'GAT',device,contract['profile']=='smoke')
    for k in ['data','hparams','model','seed','window','batch_size','budget']:
        assert current[k]==contract[k],(k,path)
    if path.parent.name==data.name:
        assert contract['profile']=='full'
        assert json.loads((path/'evaluation.json').read_text())['checkpoint_sha256']==digest
    m=run.open_model('GAT',device,data)
    m.load_state_dict(state['model'])
    return m.eval(),digest

@torch.inference_mode()
def evaluate(data,models,device,root,smoke,fallback_only=False):
    test=data.bounds[-1]
    at=origins(test,4)
    if smoke: at=at[::25]
    c=len(data.channels)
    panel=np.zeros(c,bool)
    panel[data.panel]=True
    output=[]
    def score(scenario,level,groups):
        totals={}
        hits=0
        count=0
        for series,inputs,idx in groups:
            valid=outage_mask(data.panel,int(level) if scenario=='outage' else 0,c)
            for j in range(0,len(idx),run.BATCH):
                batch=idx[j:j+run.BATCH]
                x,y=windows(series,batch)
                if inputs is not None:x=windows(inputs,batch)[0]
                if not valid.all():x=outage(x,valid)
                t=torch.from_numpy(x).to(device)
                mask=torch.from_numpy(valid).to(device).expand_as(t)
                count+=len(batch)
                hits+=len(batch)*int((~valid[-48:].any(0)).sum())
                errors={}
                for mode,(model,digest) in models.items():
                    pred=forecast(model,t,mask,mode).cpu().numpy()
                    assert pred.shape==y.shape and np.isfinite(pred).all()
                    errors[mode]=np.abs(pred-y)
                if hits==0:
                    np.testing.assert_array_equal(errors['adaptive'],errors['historical'])
                if valid.all() and 'masked96' in errors:
                    np.testing.assert_allclose(errors['original'],errors['masked96'],rtol=2e-5,atol=2e-5)
                for mode,err in errors.items():
                    for label,block in [('all',err),('panel',err[:,:,panel]),('other',err[:,:,~panel])]:
                        totals.setdefault((mode,label),np.zeros(3))[:] += [block.size,block.sum(dtype=float),np.square(block,dtype=float).sum()]
        for (mode,label),(n,a,b) in totals.items():
            output.append(dict(dataset=data.name,mode=mode,scenario=scenario,severity=level,subset=label,
                    origins=count,empty_recent_channel_windows=hits,count=int(n),mae=a/n,rmse=np.sqrt(b/n),
                    checkpoint=models[mode][1]))
    score('clean',0,[(data.series,None,at)])
    for gap in OUTAGE_STEPS[1:]:
        score('outage',gap,[(data.series,None,at)])
    if not fallback_only:
        for level in SEVERITIES[1:]:
            score('drift',level,[(data.series,drift(data.series,test[0],data.panel,level),at)])
            groups=[]
            for event,t in event_origins(test):
                ids=t[event_strata(t,event)['transition']]
                groups.append((regime(data.series,event,level),None,ids[::8] if smoke else ids))
            score('regime',level,groups)
    frame=pd.DataFrame(output)
    if not smoke:
        for name in ('original','adaptive'):
            old=pd.read_csv(refpath(data.name,name)/'metrics.csv')
            check=old.query("stratum=='all' and (scenario=='clean' or (scenario=='outage' and severity>0))")
            fresh=frame[(frame['mode']==name)&(frame.subset=='all')&frame.scenario.isin(['clean','outage'])]
            np.testing.assert_allclose(fresh[['mae','rmse']],check[['mae','rmse']],rtol=1e-4,atol=1e-5)
    print(frame.query("scenario=='outage' and severity==48 and subset=='all'")[['mode','mae','rmse']].to_string(index=False))
    run.write_csv(root/('fallback.csv' if fallback_only else 'scores.csv'),output)

def execute(ds,device,smoke,only):
    data=run.load_data(PROJECT/'data',ds)
    assert data.observed is None and data.digest==json.loads((D2/'data_sources.json').read_text())[ds]['sha256']
    root=PROJECT/('norm-'+ds+'-'+device.type+('-smoke' if smoke else '')+('-fallback' if only else ''))
    with run.run_lock(root):
        models={k:load(data,refpath(ds,k),device) for k in ['original','adaptive']}
        models['historical']=models['adaptive']
        run.json_file(root/'meta.json',dict(dataset=ds,device=str(device),smoke=smoke,code=run.fingerprint(D2/'ablate.py')))
        print(ds,device,'historical fallback',flush=True)
        evaluate(data,models,device,root,smoke,True)
        if not only:
            models['masked96']=models['original']
            for mode in ['recent48','prior96']:
                print(ds,mode,flush=True)
                models[mode]=load(data,fit(data,mode,device,root,smoke),device)
            evaluate(data,models,device,root,smoke)
    print(shutil.make_archive(str(root),'zip',root.parent,root.name),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host',choices=['m4','m5','electricity'])
    p.add_argument('--device',choices=['mps','cpu'],default='mps')
    p.add_argument('--smoke-only',action='store_true')
    a=p.parse_args()
    if a.device=='mps' and not torch.backends.mps.is_available():p.error('MPS unavailable')
    torch.set_num_threads(2)
    for small in ([True] if a.smoke_only else [True,False]):
        execute(HOSTS.get(a.host,'Electricity'),torch.device(a.device),small,a.host=='electricity')
