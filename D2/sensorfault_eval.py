import run, torch, json, pandas as pd, numpy as np
from testing.evaluation import _build_degradation_scenario_batch, resolve_severity_distribution
from data.perturbations import PERTURBATION_REGISTRY
from interventions import adaptive_stats

torch.set_num_threads(4)
out=run.D2/'sensorfault'
tables=run.BENCHMARK/'paper_artifact/tables/default_configuration'
full=pd.read_csv(tables/'full_results.csv')
paper=full.query("dataset=='ETTh1' and pipeline_id=='baseline'")
assert len(paper)==7
ref=paper.query("model=='SeasonalNaive'").iloc[0]
names=json.loads(ref.perturbation_scenarios_signature)
scenario=pd.read_csv(tables/'scenario_summary.csv')
rows={}
for _,r in paper.iterrows():
    rows['Paper '+r.model]=dict(clean=r.MSE_test,**scenario[scenario.run_id==r.run_id].set_index('scenario').err_pert.to_dict())
data=run.load_data(run.PROJECT/'data','ETTh1')
idx=pd.read_csv(out/'indices.csv').source_sample_idx.values
assert len(idx)==ref.n_test_samples==10000
x,y=map(torch.from_numpy,run.windows(data.series,data.bounds[-1][0]+idx+96))
models={}
for arm in ['baseline','adaptive','outage']:
    folder=run.D2/'runs'/('baseline' if arm=='baseline' else 'm4-reviewed/'+arm)
    for name in run.MODELS:
        p=folder/'ETTh1'/name
        assert run.fingerprint(p/'best.pt')==json.loads((p/'evaluation.json').read_text())['checkpoint_sha256']
        m=run.open_model(name,'cpu',data)
        state=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
        assert state['contract']['data']==data.metadata()
        m.load_state_dict(state['model'])
        models[arm+' '+name]=m.eval()
def naive(z,k):
    return z[:,-k:].repeat(1,(95+k)//k,1)[:,:96]
with torch.inference_mode():
    k=min([1,2,3,6,12,16,24,36,48,90],key=lambda k:abs((naive(x,k)-y).square().mean().item()-ref.MSE_test))
    for i,s in enumerate(['clean']+names):
        z=x
        if i:
            fault=PERTURBATION_REGISTRY[s](**({} if s=='missing_data' else dict(channel_frac=.5)))
            z,_,_,_=_build_degradation_scenario_batch(perturbation=fault,x_cpu=x,y_cpu=y,batch_sample_ids=range(len(x)),eval_data_seed=int(ref.eval_data_seed),scenario_idx=i-1,cont_idx=list(range(7)),disc_idx=[],severity_distribution=resolve_severity_distribution('uniform',key='perturbation_severity_distribution'),context_name='D2')
        check=(naive(z,k)-y).square().mean((1,2)).double().mean().item()
        print(s,k,check,rows['Paper SeasonalNaive'][s],flush=True)
        assert abs(check-rows['Paper SeasonalNaive'][s])<1e-5
        for label,m in models.items():
            scores=[]
            for a,b in zip(z.split(64),y.split(64)):
                if label.startswith('adaptive'):
                    mu,sd=adaptive_stats(a,torch.ones_like(a,dtype=torch.bool))
                    pred=m.project_targets(m.forecast((a-mu)/sd)*sd+mu)
                else:
                    pred=m(a)
                scores.append((pred-b).square().mean((1,2)))
            rows.setdefault(label,{})[s]=torch.cat(scores).double().mean().item()
        pd.DataFrame(rows).T.to_csv(out/'scores.csv')
df=pd.DataFrame(rows).T
df['worst']=df[names].max(axis=1)
df['ratio']=df.worst/df.clean
df['fault']=df[names].idxmax(axis=1)
df['mean_fault']=df[names].mean(axis=1)
assert np.isfinite(df.drop(columns='fault')).all().all()
df.to_csv(out/'scores.csv')
