"""ETTh1 point forecast inference, matched CPU; separate historical runtimes."""
import run, torch, models, json, time, platform
import pandas as pd
import numpy as np
from interventions import adaptive_stats

torch.set_num_threads(1)
out=run.D2/'sensorfault'
p=run.BENCHMARK/'paper_artifact'
ledger=pd.read_csv(p/'compute_accounting/compute_ledger_official_runs.csv')
hp=pd.read_csv(p/'supplementary_tables/selected_clean_validation_hyperparameters.csv').query("dataset=='ETTh1' and training_seed==42").set_index('model_architecture')
w=pd.read_csv(p/'tables/default_configuration/full_results.csv').query("dataset=='ETTh1' and pipeline_id=='baseline'").set_index('model')
scores=pd.read_csv(out/'scores.csv',index_col=0).sort_values('worst')
data=run.load_data(run.PROJECT/'data','ETTh1')
x=torch.from_numpy(run.windows(data.series,np.arange(16)+data.bounds[-1][0]+96)[0])
rows=[]
print(platform.platform(),torch.__version__)
for label,r in scores.iterrows():
    a,n=label.split()
    row=dict(model=label,clean=r.clean,worst=r.worst)
    rows.append(row)
    if a=='Paper':
        records=ledger[ledger.run_id==w.loc[n,'run_id']]
        for cat,k in [('training_current_scope','paper_train_s'),('testing_current_winner','paper_eval_s')]:
            times=records[records.ledger_category==cat].evidence_duration_seconds
            if len(times):row[k]=times.item()
        if n=='Chronos2':
            row['params']=120000000
            continue
        model=getattr(models,n)(d_input_features=7,d_target_features=7,d_seq_in=96,d_seq_out=96,target_indices=list(range(7)),**json.loads(hp.loc[n,'hyperparameters_json']))
    else:
        folder=run.D2/'runs'/('baseline' if a=='baseline' else 'm4-reviewed/'+a)/'ETTh1'/n
        info=json.loads((folder/'training.json').read_text())
        row.update(epochs=info['recorded_epochs'],fit_s=info['fit_seconds'])
        model=run.open_model(n,'cpu',data)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['model'])
    model.eval()
    row['params']=sum(v.numel() for v in model.parameters())
    with torch.inference_mode():
        for b in [1,16]:
            z=x[:b]
            mask=torch.ones_like(z,dtype=torch.bool)
            def predict():
                if a=='adaptive':
                    mu,sd=adaptive_stats(z,mask)
                    return model.project_targets(model.forecast((z-mu)/sd)*sd+mu)
                return model(z)
            for _ in range(10):
                y=predict()
            assert y.shape==z.shape and y.isfinite().all()
            times=[]
            for _ in range(51):
                start=time.perf_counter_ns()
                predict()
                times.append((time.perf_counter_ns()-start)/1e6)
            row[f'ms_b{b}']=np.median(times)
            row[f'p90_b{b}']=np.percentile(times,90)
    print(label,row['params'],flush=True)
df=pd.DataFrame(rows)
df.to_csv(out/'compute.csv',index=False)
print(df.round(3).to_string(index=False))
df['mean_fault']=df.model.map(scores.mean_fault)
df['D_w']=df.model.map(scores.ratio)
df['params']=df.params.where(df.model!='Paper SeasonalNaive',0)
df['weight_KiB_fp32']=df.params/256
df.to_csv(out/'compute.csv',index=False)
