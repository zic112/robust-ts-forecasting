"""Summaries of paired within-device fallback differences."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(root):
    df=pd.read_csv(root/'scores.csv')
    assert len(df)==72 and not df.duplicated(['dataset','model','gap','subset']).any()
    assert np.isfinite(df[['mae','rmse','fallback_mae','fallback_rmse']]).all().all()
    rows=df.query("subset=='all' and gap==48").copy()
    assert len(rows)==16
    rows['flag']=False
    for k in ['mae','rmse']:
        diff=rows['replay_'+k+'_delta']
        assert diff.notna().all()
        rows['flag']|=~np.isclose(rows[k],rows[k]-diff,rtol=1e-4,atol=1e-5)
    from pathlib import Path
    source=Path(__file__).parent/'runs/m4-reviewed/comparison/paired.csv'
    ref=pd.read_csv(source).query("scenario=='outage' and severity==48 and arm=='adaptive'")
    rows=rows.merge(ref[['dataset','model','baseline_mae','baseline_rmse']],on=['dataset','model'],validate='1:1')
    assert len(rows)==16
    for k in ['mae','rmse']:
        rows['vs_baseline_'+k+'_pct']=100*(rows['fallback_'+k]/rows['baseline_'+k]-1)
    rows.to_csv(root/'pairs.csv',index=False)
    print(rows[['dataset','model','rmse','fallback_rmse','rmse_pct','flag']].round(5).to_string(index=False))
    for tag,v in [('all',rows),('strict',rows[~rows.flag])]:
        print(tag,len(v),v[['mae_pct','rmse_pct']].mean(),(v.rmse_pct<0).sum(),'lower RMSE')
    g=rows.groupby('dataset').agg(mean_mae_pct=('mae_pct','mean'),mean_rmse_pct=('rmse_pct','mean'),
            median_rmse_pct=('rmse_pct','median'),wins=('rmse_pct',lambda v:(v<0).sum()))
    g.to_csv(root/'summary.csv')
    print(g.round(3))
    b=df.query("subset=='all' and gap==47")[['dataset','model','rmse']].rename(columns={'rmse':'rmse47'}).merge(rows,on=['dataset','model'])
    b['change_47_to_48_pct']=100*(b.rmse/b.rmse47-1)
    b.to_csv(root/'boundary.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
    for ax,subset in zip(axs,['all','panel']):
        table=df[(df['subset']==subset)&(df.gap==48)].pivot(index='dataset',columns='model',values='rmse_pct')
        v=table.loc[['ETTh1','ETTh2','Electricity','METR-LA'],['GAT','iTransformer','Autoformer','Informer']]
        limit=max(1,df.rmse_pct.abs().max())
        ax.imshow(v,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(4),v.columns,fontsize=8)
        ax.set_yticks(range(4),v.index)
        ax.set_title('All sensors' if subset=='all' else 'Outage panel')
        for i in range(4):
            for j in range(4):
                val=v.iloc[i,j]
                ax.text(j,i,f'{val:+.2f}%',ha='center',va='center',color='white' if abs(val)>.58*limit else 'black')
    fig.suptitle('Older-history fallback · 48 missing steps · RMSE change vs adaptive (lower is better)')
    for ext in ['png','pdf']:fig.savefig(root/('fallback.'+ext),dpi=240)
    plt.close(fig)
