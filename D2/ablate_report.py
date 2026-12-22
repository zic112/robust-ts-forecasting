"""Validate both result archives and prepare the final report tables."""
import argparse,zipfile,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import run
from interventions import fit_uncertainty
p=argparse.ArgumentParser()
p.add_argument('--device',choices=['cpu','mps'],default='mps')
p.add_argument('--masks-only',action='store_true')
a=p.parse_args()
out=run.PROJECT/('norm-results-'+a.device)
out.mkdir(exist_ok=True)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)
def masking():
    root=run.D2/'runs/interventions-all-mps'
    raw=pd.read_csv(root/'all_metrics.csv')
    df=raw.query("split=='test' and stratum=='all' and scenario in ['clean','outage']")
    pair=df.pivot(index=['dataset','model','scenario','severity'],columns='variant',values=['mae','rmse'])
    assert len(pair)==96 and not pair.isna().any().any()
    result=[]
    for (s,l),g in pair.groupby(level=['scenario','severity']):
        for k in ['mae','rmse']:
            for m in ['binary_mask','uncertainty','adaptive','combined']:
                change=100*(g[k][m]/g[k].baseline-1)
                result.append(dict(scenario=s,severity=l,metric=k,mode=m,mean_pct=change.mean(),
                    median_pct=change.median(),wins=int((change<0).sum()),pairs=len(g),
                    soft_beats_binary=int((g[k].uncertainty<g[k].binary_mask).sum())))
    r=pd.DataFrame(result)
    r.to_csv(out/'masking.csv',index=False)
    cal=[];weights=[]
    fig,ax=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
    for ds in run.SUPPORTED_DATASETS:
        c=pd.read_csv(root/ds/'GAT/validation/calibration.csv')
        c['bias_pct']=100*(c.expected_mse/c.observed_mse-1)
        cal.append(c)
        ax[0].plot(c.observed_mse,c.expected_mse,'o-',label=ds,ms=4)
        u=fit_uncertainty(run.load_data(run.PROJECT/'data',ds))
        w=(1/(1+u[:49])).mean(axis=1)
        weights.extend(dict(dataset=ds,age=i,mean_weight=x) for i,x in enumerate(w))
        ax[1].plot(w,label=ds)
    pd.concat(cal).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'reliability.csv',index=False)
    hi=max(ax[0].get_xlim()[1],ax[0].get_ylim()[1])
    ax[0].plot([0,hi],[0,hi],'--',color='gray')
    ax[0].set(xlabel='Observed validation MSE',ylabel='Estimated MSE',title='Forward-fill calibration')
    ax[1].set(xlabel='Age (steps)',ylabel='Mean reliability weight',title='Training-derived weights')
    ax[1].legend(fontsize=8)
    for m,label in [('binary_mask','Binary'),('uncertainty','Uncertainty')]:
        z=r.query("mode==@m and metric=='rmse' and scenario=='outage'")
        ax[2].plot(z.severity,z.mean_pct,'o-',label=label)
    ax[2].axhline(0,color='gray',lw=.7)
    ax[2].set(xlabel='Outage (steps)',ylabel='RMSE change (%)',title='Frozen models · 16 pairs')
    ax[2].legend()
    save(fig,'masking')

def archive(ds):
    folder=f'norm-{ds}-{a.device}'
    with zipfile.ZipFile(run.PROJECT/(folder+'.zip')) as z:
        def read(f):return z.read(folder+'/'+f)
        def csv(f):
            with z.open(folder+'/'+f) as stream:return pd.read_csv(stream)
        meta=json.loads(read('meta.json'))
        assert meta==dict(dataset=ds,smoke=False,device=a.device,code=run.fingerprint(run.D2/'ablate.py'))
        df=csv('scores.csv')
        assert len(df)==234 and not df.duplicated(['mode','scenario','severity','subset']).any()
        assert set(df.dataset)=={ds} and np.isfinite(df[['mae','rmse']]).all().all()
        for mode in df['mode'].unique():
            if mode in ['recent48','prior96']:
                digest=hashlib.sha256(read(mode+'/best.pt')).hexdigest()
                h=csv(mode+'/training.csv')
                info=json.loads(read(mode+'/training.json'))
                assert len(h)==info['recorded_epochs'] and h.val_mse.idxmin()==info['best_epoch']
                assert np.isclose(h.val_mse.min(),info['best_validation_mse'])
            else:
                group='baseline' if mode in ['original','masked96'] else 'm4-reviewed/adaptive'
                digest=run.fingerprint(run.D2/'runs'/group/ds/'GAT/best.pt')
            assert set(df.loc[df['mode']==mode,'checkpoint'])=={digest}
        archived=pd.read_csv(run.D2/'runs/m4-reviewed/comparison/paired.csv')
        archived=archived.query("dataset==@ds and model=='GAT' and arm=='adaptive' and (scenario=='clean' or severity>0)")
        for mode,prefix in [('original','baseline_'),('adaptive','')]:
            fresh=df[(df['mode']==mode)&(df.subset=='all')]
            joined=fresh.merge(archived,on=['scenario','severity'],suffixes=('_new','_old'),validate='1:1')
            assert len(joined)==13
            for metric in ['mae','rmse']:
                target=prefix+metric if prefix else metric+'_old'
                np.testing.assert_allclose(joined[metric+'_new'],joined[target],atol=1e-5,rtol=1e-4)
        return df

def tables():
    df=pd.concat([archive(ds) for ds in ['ETTh1','ETTh2']])
    df.to_csv(out/'all_scores.csv',index=False)
    long=df.query("scenario=='outage' and severity==48")
    optional=run.PROJECT/'norm-Electricity-cpu-fallback/fallback.csv'
    if optional.exists():
        extra=pd.read_csv(optional)
        long=pd.concat([long,extra.query("scenario=='outage' and severity==48")])
    long.to_csv(out/'fallback48.csv',index=False)
    z=df.query("subset=='all'").copy()
    z.loc[(z.scenario=='outage')&(z.severity==48),'scenario']='outage48'
    t=z.groupby(['dataset','mode','scenario'])[['rmse','mae']].mean().reset_index()
    t.to_csv(out/'summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for i,ds in enumerate(['ETTh1','ETTh2']):
        ax=axes[i,0]
        g=t[t.dataset==ds].pivot(index='mode',columns='scenario',values='rmse')
        print(ds,g.round(4).to_string())
        h=g.loc[['masked96','recent48','prior96','adaptive'],['clean','drift','regime','outage']]
        v=100*(h/h.loc['masked96']-1)
        lim=max(1,v.abs().max().max())
        ax.imshow(v,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
        ax.set_xticks(range(4),['Clean','Drift','Regime','Gap 6–24'])
        ax.set_yticks(range(4),['96 / 0','48 / 0','96 / 12','48 / 12'])
        ax.set(title=ds+' · RMSE change vs 96 / 0 (%)',ylabel='Window / prior')
        for j in range(4):
            for k in range(4):
                f=v.iloc[j,k]
                ax.text(k,j,f'{f:+.2f}',ha='center',va='center',color='white' if abs(f)>.55*lim else 'black')
        ax=axes[i,1]
        for m,label in [('original','Original'),('adaptive','Adaptive'),('historical','Older history')]:
            sub=df[(df.dataset==ds)&(df['mode']==m)&(df.subset=='all')&df.scenario.isin(['clean','outage'])]
            ax.plot(sub.severity,sub.rmse,'o-',label=label)
        ax.set(title=ds+' · empty-window fallback',xlabel='Missing steps',ylabel='RMSE')
        ax.legend(fontsize=8)
    save(fig,'normalization')
if __name__=='__main__':
    masking()
    if not a.masks_only:tables()
