"""Matched four-dataset experiment. Run one queue per Mac."""
import argparse, json, time, random, shutil, platform
import run
from run import torch, np, D2, PROJECT, SEED, write_csv, json_file, torch_file
from torch import nn
from torch.nn import functional as F
from models import PatchTST
from d2_forecasters import _GATBlock
from interventions import adaptive_stats
from protocol import windows
from testing.evaluation import _build_degradation_scenario_batch, resolve_severity_distribution
from data.perturbations import PERTURBATION_REGISTRY
import pandas as pd

QUEUES={'m5':['trend_graph','patch_linear'],'m4':['factor_linear','patch_graph']}
class Candidate(nn.Module):
    def __init__(self,kind,d_input_features,**kwargs):
        c=d_input_features
        super().__init__()
        self.model_architecture=kind
        if kind.startswith('patch'):
            self.patch=PatchTST(d_input_features=c,d_target_features=c,d_seq_in=96,d_seq_out=96,
                target_indices=list(range(c)),d_model=16,d_ff=112 if kind=='patch_linear' else 160,
                n_layers_enc=2,n_heads=4,patch_len=16,stride=4,dropout=.1,factor=1,activation='gelu')
            if kind=='patch_linear':
                self.skip=nn.Linear(96,96)
                nn.init.zeros_(self.skip.weight)
                nn.init.zeros_(self.skip.bias)
        else:
            self.trend=nn.Linear(96,96)
            self.detail=nn.Linear(96,96)
            for layer in [self.trend,self.detail]:
                nn.init.constant_(layer.weight,1/96)
                nn.init.zeros_(layer.bias)
        if kind.endswith('graph'):
            w,h=(16,88) if kind=='patch_graph' else (64,140)
            self.embed=nn.Linear(96,w)
            self.block=_GATBlock(w,h,4,.1)
            self.head=nn.Linear(w,96)
            self.register_buffer('adj',torch.ones(c,c,dtype=torch.bool))
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        if kind=='factor_linear' and c==7:
            self.left=nn.Parameter(torch.randn(7,96,26)*.05)
            self.right=nn.Parameter(torch.zeros(7,26,96))


        elif kind=='factor_linear':
            # Share temporal factors across wide panels, with individual latent gains.
            rank=round(34944/(192+c))
            self.down=nn.Linear(96,rank,bias=False)
            self.up=nn.Linear(rank,96,bias=False)
            self.gain=nn.Parameter(torch.ones(c,rank))
            nn.init.zeros_(self.up.weight)

    def forecast(self,x):
        z=x.transpose(1,2)
        k=self.model_architecture
        if k.startswith('patch'):
            tokens,n=self.patch.patch_embedding(z)
            enc,_=self.patch.encoder(tokens,attn_mask=None)
            base=self.patch.flatten_head(enc.reshape(len(x),n,*enc.shape[1:]).transpose(2,3))
            if k=='patch_linear':
                return (base+self.skip(z)).transpose(1,2)
        else:
            trend=F.avg_pool1d(F.pad(z,(8,8),mode='replicate'),17,1)
            base=self.trend(trend)+self.detail(z-trend)
            if k=='factor_linear':
                if hasattr(self,'gain'):
                    residual=self.up(self.down(z)*self.gain)
                else:
                    residual=torch.bmm(torch.bmm(z.transpose(0,1),self.left),self.right).transpose(0,1)
                return (base+residual).transpose(1,2)
        return (base+self.head(self.block(self.embed(z),self.adj))).transpose(1,2)

    def project_targets(self,y):
        return y

    def forward(self,x):
        from interventions import full_window_stats
        mu,sd=full_window_stats(x)
        return self.forecast((x-mu)/sd)*sd+mu

    def _shared_step(self,x,y):
        pred=self(x)
        return dict(pred=pred,loss=None if y is None else F.mse_loss(pred,y))


class NoMask(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,x):
        mu,sd=adaptive_stats(x,torch.ones_like(x,dtype=torch.bool))
        return self.model.forecast((x-mu)/sd)*sd+mu


def benchmark(root,models,data,device,smoke):
    source=D2/'sensorfault'
    refs=pd.read_csv(source/'scores.csv',index_col=0)
    names=list(refs.columns[:9])
    idx=pd.read_csv(source/'indices.csv').source_sample_idx.values
    if smoke: idx=idx[:128]
    assert len(idx)==(128 if smoke else 10000)
    x,y=map(torch.from_numpy,windows(data.series,data.bounds[-1][0]+idx+96))
    rows={n:{} for n in models}
    with torch.inference_mode():
        for i,s in enumerate(names):
            cache=root/(s+'.json')
            if cache.exists():
                values=json.loads(cache.read_text())
            else:
                z=x
                if i:
                    fault=PERTURBATION_REGISTRY[s](**({} if s=='missing_data' else dict(channel_frac=.5)))
                    z,_,_,_=_build_degradation_scenario_batch(perturbation=fault,x_cpu=x,y_cpu=y,
                        batch_sample_ids=range(len(x)),eval_data_seed=341970080,scenario_idx=i-1,cont_idx=list(range(7)),
                        disc_idx=[],severity_distribution=resolve_severity_distribution('uniform',key='perturbation_severity_distribution'),context_name='D2')
                control=(z[:,-24:].repeat(1,4,1)-y).square().mean().item()
                if not smoke: assert abs(control-refs.loc['Paper SeasonalNaive',s])<1e-5
                values={}
                for name,m in models.items():
                    preds=torch.cat([m(a.to(device)).cpu() for a in z.split(64)])
                    values[name]=(preds-y).square().mean((1,2)).double().mean().item()
                    assert np.isfinite(values[name])
                json_file(cache,values)
            for name in models: rows[name][s]=values[name]
            print(s,values,flush=True)
    df=pd.DataFrame(rows).T
    df['worst']=df[names[1:]].max(axis=1)
    df['mean_fault']=df[names[1:]].mean(axis=1)
    df['ratio']=df.worst/df.clean
    df['fault']=df[names[1:]].idxmax(axis=1)
    df.to_csv(root/'scores.csv')
    print(df[['clean','worst','mean_fault','fault']])

from protocol import DATASETS
ARMS=('baseline','adaptive','outage')

def register(data,names):
    for name in names:
        setattr(run.d2_forecasters,name,Candidate)
        run.HPARAMS[name]=dict(kind=name,lr=.0005)
        size=sum(p.numel() for p in Candidate(name,len(data.channels)).parameters())
        assert 51000<=size<=56500
        run.EXPECTED[name]=size
        print(data.name,name,size,flush=True)

def run_queue(host,device,smoke):
    names=QUEUES[host]
    root=PROJECT/('matched-'+host+('-smoke' if smoke else '')+'-'+device.type)
    with run.run_lock(root):
        code={p:run.fingerprint(D2/p) for p in ['matched.py','training_arms.py','interventions.py','sensorfault/indices.csv','sensorfault/scores.csv']}
        manifest=root/'manifest.json'
        cfg=dict(code=code,device=str(device),host=host,smoke=smoke,torch=str(torch.__version__))
        if manifest.exists(): assert cfg==json.loads(manifest.read_text())
        json_file(manifest,cfg)
        for ds in ('ETTh1','ETTh2','METR-LA','Electricity'):
            data=run.load_data(PROJECT/'data',ds)
            assert data.digest==json.loads((D2/'data_sources.json').read_text())[ds]['sha256']
            register(data,names)
            if smoke:
                run.validate_protocol(data)
                for name in names:
                    run.model_check(data,name,device)
            models={}
            for name in names:
                for arm in ARMS:
                    print(host,ds,name,arm,flush=True)
                    out=root/ds/name/arm
                    config=dict(run.contract(data,name,device,smoke),arm=arm,extensions=code)
                    run.train(data,name,device,out,config)
                    if smoke and ds in ('Electricity','METR-LA'):
                        # Exercise wide training and masked validation without a full scenario sweep.
                        continue
                    run.run_evaluation(data,name,device,out,config,smoke)
                    if ds=='ETTh1':
                        m=run.open_model(name,device,data)
                        m.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model'])
                        models[name+'_'+arm]=(NoMask(m) if arm=='adaptive' else m).eval()
            if ds=='ETTh1':
                benchmark(root,models,data,device,smoke)
                del models
            print('Completed',ds,flush=True)
    print(shutil.make_archive(str(root),'zip',root.parent,root.name))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host',choices=QUEUES)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=['mps','cpu'],default='mps')
    a=p.parse_args()
    if a.device=='mps' and not torch.backends.mps.is_available(): p.error('No MPS')
    torch.set_num_threads(2)
    run_queue(a.host,torch.device(a.device),a.smoke)
