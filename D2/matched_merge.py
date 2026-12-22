"""Audit results, accepting partial archives with explicit coverage."""
from pathlib import Path
import zipfile,json,hashlib,sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

smoke='--smoke' in sys.argv
dest=Path('matched-smoke-summary' if smoke else 'matched-results')
dest.mkdir(exist_ok=True)
curves,frames,ledger=[],[],[]
codes=set()
for host in ['m4','m5']:
    root='matched-'+host+('-smoke-cpu' if smoke else '-mps')
    with zipfile.ZipFile(root+'.zip') as z:
        def read(k):return z.read(root+'/'+k)
        def csv(k,**kw):
            with z.open(root+'/'+k) as f:return pd.read_csv(f,**kw)
        meta=json.loads(read('manifest.json'))
        assert meta['host']==host and meta['smoke']==smoke
        codes.add(json.dumps(meta['code'],sort_keys=True))
        keys=set(z.namelist())
        if root+'/scores.csv' in keys:
            df=csv('scores.csv',index_col=0)
            assert len(df)==6 and df.notna().all().all()
            frames.append(df)
        for ds in ['ETTh1','ETTh2','METR-LA','Electricity']:
            for model in (['factor_linear','patch_graph'] if host=='m4' else ['trend_graph','patch_linear']):
                for arm in ['baseline','adaptive','outage']:
                    row=dict(dataset=ds,model=model,arm=arm,complete=False)
                    ledger.append(row)
                    loc=f'{ds}/{model}/{arm}/'
                    if root+'/'+loc+'best.pt' not in keys:continue
                    info=json.loads(read(loc+'training.json'))
                    h=csv(loc+'training.csv')
                    assert len(h)==info['recorded_epochs'] and np.isclose(h.val_mse.min(),info['best_validation_mse'])
                    row.update(info)
                    if root+'/'+loc+'evaluation.json' not in keys:continue
                    o=csv(loc+'origins.csv')
                    assert set(o.checkpoint)=={hashlib.sha256(read(loc+'best.pt')).hexdigest()}
                    o=o[(o.scenario!='regime')|((o.origin-o.event).abs()<96)]
                    g=o.groupby(['scenario','severity'])[['sum_abs','sum_squared','count']].sum().reset_index()
                    assert len(g)==16
                    g['mae']=g.sum_abs/g['count']
                    g['rmse']=np.sqrt(g.sum_squared/g['count'])
                    assert np.isfinite(g[['mae','rmse']]).all().all()
                    row['complete']=True
                    curves.append(g.assign(dataset=ds,model=model,arm=arm))
assert len(codes)==1
fits=pd.DataFrame(ledger)
fits.to_csv(dest/'coverage.csv',index=False)
print('D2 completed',fits.complete.sum(),'of 48')
if frames:
    new=pd.concat(frames)
    assert new.index.is_unique
    if not smoke:
        ref=pd.read_csv(Path(__file__).parent/'sensorfault/scores.csv',index_col=0)
        v=fits.query("dataset=='ETTh1' and complete").copy()
        v.index=v.model+'_'+v.arm
        new['val']=v.best_validation_mse
        if len(new)==12:new['validation_pick']=new.index==new.val.idxmin()
        for k in ['clean','mean_fault','worst']:
            new['beats_patch_'+k]=new[k]<ref.loc['Paper PatchTST',k]
        new=pd.concat([new,ref])
    new.sort_values('worst').to_csv(dest/'benchmark.csv')
    print(new[['clean','mean_fault','worst']].sort_values('worst'))
if curves:
    g=pd.concat(curves)
    keys=['dataset','model','scenario','severity']
    b=g[g.arm=='baseline'][keys+['mae','rmse']]
    g=g.merge(b,on=keys,how='left',suffixes=('','_baseline'))
    for k in ['mae','rmse']:g[k+'_pct']=100*(g[k]/g[k+'_baseline']-1)
    g.to_csv(dest/'d2.csv',index=False)
    g[(g.scenario=='clean')|(g.severity>0)].groupby(['dataset','model','arm','scenario'])[['mae','rmse','mae_pct','rmse_pct']].mean().to_csv(dest/'summary.csv')
    for ds,part in g.groupby('dataset'):
        fig,axes=plt.subplots(4,3,figsize=(12,11),layout='constrained')
        for axrow,model in zip(axes,sorted(fits.model.unique())):
            for ax,s in zip(axrow,['drift','regime','outage']):
                for arm,t in part[(part.model==model)&(part.scenario==s)].groupby('arm'):
                    ax.plot(t.severity,t.rmse,marker='.',label=arm,color={'adaptive':'C1','baseline':'C0','outage':'C2'}[arm])
                ax.set(title=model+' · '+s,ylabel='RMSE',xlabel='Missing steps' if s=='outage' else 'Severity')
                if ax.lines:ax.legend(fontsize=7)
        fig.suptitle(ds+(' smoke only' if smoke else ' · held-out D2 evaluation'))
        fig.savefig(dest/(ds+'.png'),dpi=180)
        plt.close(fig)
