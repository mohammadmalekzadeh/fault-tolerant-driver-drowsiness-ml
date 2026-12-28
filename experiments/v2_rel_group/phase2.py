"""Nested LODO for domain-robust candidates. No original files changed."""
import argparse, sys, json, time
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from run_experiments import calibrate, metrics
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--source',required=True,type=Path)
parser.add_argument('--candidate',required=True,choices=['inv_group','rel_group','combined_group','combined_class','rel_binary','dg_tcn42','dg_tcn73'])
args=parser.parse_args()
sys.path.insert(0,str(args.source.resolve()/'src'))
import train_final as T
D=np.load(ROOT/'cache.npz')
y=D['y']; dr=D['driver']; seg=D['seg']; drivers=np.unique(dr)
out=ROOT/'results'; name=args.candidate
def weights(tr,group):
    yy=y[tr]; gg=dr[tr]
    w=T.class_w(np.bincount(yy,minlength=3))[yy]
    if group:
        # Equal total weight per class, then equal weight among drivers with that class.
        for c in range(3):
            gs=np.unique(gg[yy==c])
            for g in gs:
                ix=(yy==c)&(gg==g); w[ix]=1/(len(gs)*ix.sum())
    return w/w.mean()
def classical(tr,te):
    X=D['X'] if name=='inv_group' else D['rel'] if name in ('rel_group','rel_binary') else np.hstack([D['X'],D['rel']])
    w=weights(tr,name!='combined_class')
    sc=StandardScaler().fit(X[tr]); a=sc.transform(X[tr]).clip(-12,12); b=sc.transform(X[te]).clip(-12,12)
    if name=='rel_binary':
        # Two heads: drowsy vs other, aggressive vs normal conditional on other.
        prob=[]
        for mask,target in [(np.ones(tr.sum(),bool),y[tr]==1),(y[tr]!=1,y[tr]==2)]:
            p=LogisticRegression(C=.1,max_iter=1500).fit(a[mask],target[mask],sample_weight=w[mask]).predict_proba(b)[:,1]
            prob.append(p)
        d,ag=prob
        return np.stack([(1-d)*(1-ag),d,(1-d)*ag],axis=1)
    lr=LogisticRegression(C=.3,max_iter=1500).fit(a,y[tr],sample_weight=w)
    hgb=HistGradientBoostingClassifier(max_depth=3,learning_rate=.06,max_iter=100,min_samples_leaf=20,l2_regularization=2,early_stopping=False,random_state=42).fit(X[tr],y[tr],sample_weight=w)
    return (lr.predict_proba(b)+hgb.predict_proba(X[te]))/2
def neural(tr,te):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from temporal import CausalConv, Block
    seed=int(name[-2:]); rng=np.random.default_rng(seed); torch.set_num_threads(1); torch.manual_seed(seed)
    # Smaller temporal branch + relative statistics; group/class-balanced hard targets.
    seq=D['seqrel']; X=D['rel']; raw=seq[tr].reshape(-1,10)
    x=torch.tensor(((seq-raw.mean(0))/raw.std(0).clip(1e-4)).clip(-12,12),dtype=torch.float32)
    sc=StandardScaler().fit(X[tr]); z=torch.tensor(sc.transform(X).clip(-12,12),dtype=torch.float32)
    w=torch.zeros(len(y)); w[tr]=torch.tensor(weights(tr,True),dtype=torch.float32)
    yt=torch.tensor(y).long()
    class DG(nn.Module):
        def __init__(self):
            super().__init__()
            self.t=nn.Sequential(nn.Conv1d(20,8,1),*(Block(8,d) for d in (1,2,4,8)))
            self.tp=nn.Sequential(nn.Linear(24,16),nn.GELU(),nn.Dropout(.3))
            self.s=nn.Sequential(nn.Linear(60,24),nn.GELU(),nn.Dropout(.3),nn.Linear(24,16),nn.GELU())
            self.g=nn.Sequential(nn.Linear(36,16),nn.Sigmoid())
            self.o=nn.Linear(16,3)
        def forward(self,x,z,mask,q):
            v=self.t(torch.cat([x,mask],2).transpose(1,2)); t=self.tp(torch.cat([v[:,:,-n:].mean(-1) for n in (15,30,60)],1))
            s=self.s(z); g=self.g(torch.cat([t,s,q],1));return self.o(g*t+(1-g)*s)
    model=DG(); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    groups=([0],[1,4],[2,5],[3])
    def batch(ids,augment):
        xb=x[ids].clone(); zb=z[ids].clone(); mask=torch.ones_like(xb); q=torch.ones(len(ids),4)
        if augment:
            for i,k in zip(np.flatnonzero(rng.random(len(ids))<.25),rng.integers(0,4,len(ids))):
                q[i,k]=0; mask[i,:,groups[k]]=0; xb[i,:,groups[k]]=0
                zb[i,[j+10*b for b in range(6) for j in groups[k]]]=0
        return xb,zb,mask,q
    for _ in range(12):
        model.train()
        for ids in np.array_split(rng.permutation(np.flatnonzero(tr)),int(np.ceil(tr.sum()/64))):
            loss=(F.cross_entropy(model(*batch(ids,True)),yt[ids],reduction='none')*w[ids]).sum()/w[ids].sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
    model.eval()
    with torch.no_grad(): return torch.cat([model(*batch(ids,False)).softmax(1) for ids in np.array_split(np.flatnonzero(te),int(np.ceil(te.sum()/128)))]).numpy()
def predict(tr,te):
    assert not set(dr[tr])&set(dr[te]) and not set(seg[tr])&set(seg[te])
    p=(neural if name.startswith('dg_tcn') else classical)(tr,te)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    return p
raw=np.full((len(y),3),np.nan); inner=np.full((len(drivers),len(y),3),np.nan)
for i,g in enumerate(drivers):
    raw[dr==g]=predict(dr!=g,dr==g); print(name,'outer',g,flush=True)
for i,j in combinations(range(len(drivers)),2):
    g,h=drivers[i],drivers[j]; te=(dr==g)|(dr==h); p=predict(~te,te)
    inner[i,dr==h]=p[dr[te]==h]; inner[j,dr==g]=p[dr[te]==g]
    print(name,'inner',g,h,flush=True)
np.savez_compressed(out/f'{name}_pred.npz',raw=raw,inner=inner)
