"""Repeat pooled-moment training on CPU to avoid cross-device fit confounding."""
from variance_study import a,run,torch,pd,PROJECT,D2,json,np
from pathlib import Path

def main():
    torch.set_num_threads(2)
    device=torch.device('cpu')
    root=PROJECT/'variance-study-cpu'
    results=[]
    with run.run_lock(root):
        for ds in ('ETTh1','ETTh2'):
            data=run.load_data(PROJECT/'data',ds)
            direct=root/ds
            path=root/(ds+'-pooled')
            cfg=dict(run.contract(data,'GAT',device,False),arm='adaptive',estimator='pooled')
            for f in ['variance_control.py','ablate.py','interventions.py','training_arms.py']:
                cfg['code']['D2/'+f]=run.fingerprint(D2/f)
            run.train(data,'GAT',device,path,cfg)
            models={k:a.load(data,a.refpath(ds,k),device) for k in ['original','adaptive']}
            models['pooled']=a.load(data,path,device)
            models['historical']=models['adaptive']
            from unittest.mock import patch
            standard=a.stats
            def stats(x,mask,mode):
                return standard(x,mask,'adaptive' if mode=='pooled' else mode)
            with patch.object(a,'stats',stats):
                a.evaluate(data,models,device,path,False)
            def read(folder,k):
                df=pd.read_csv(folder/'scores.csv')
                df=df[(df['mode']==k)&(df.subset=='all')].copy()
                assert len(df)==13 and set(df.checkpoint)=={run.fingerprint(folder/'best.pt')}
                df.loc[(df.scenario=='outage')&(df.severity==48),'scenario']='outage48'
                return df.groupby('scenario')[['mae','rmse']].mean()
            t=read(path,'pooled').join(read(direct,'direct'),lsuffix='_pooled',rsuffix='_direct')
            for m in ['mae','rmse']:
                t[m+'_pct']=100*(t[m+'_direct']/t[m+'_pooled']-1)
            results.append(t.assign(dataset=ds))
        table=pd.concat(results)
        table.to_csv(root/'paired_cpu.csv')
        print(table.round(5))
if __name__=='__main__':main()
