"""Small CPU-friendly candidate networks. No test-label access during fitting."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler

GROUPS=((0,), (1,4), (2,5), (3,))  # speed, x, y, z in original F.SIG order

class CausalConv(nn.Conv1d):
    def forward(self,x):
        return super().forward(F.pad(x,((self.kernel_size[0]-1)*self.dilation[0],0)))

class Block(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.net=nn.Sequential(CausalConv(width,width,3,dilation=d),nn.GELU(),nn.Dropout(.3),
                               CausalConv(width,width,3,dilation=d),nn.GELU(),nn.Dropout(.3))
    def forward(self,x): return x+self.net(x)

class Net(nn.Module):
    def __init__(self,mode,n_stat):
        super().__init__();self.mode=mode
        self.temporal=nn.Sequential(nn.Conv1d(20,16,1),*(Block(16,d) for d in (1,2,4,8)))
        self.temporal_proj=nn.Sequential(nn.Linear(48,16),nn.GELU(),nn.Dropout(.3))
        if mode!='TCN':
            self.stat=nn.Sequential(nn.Linear(n_stat,32),nn.GELU(),nn.Dropout(.3),nn.Linear(32,16),nn.GELU())
        if mode in ('RA','RA_HARD','RA_NOFAULT'):
            self.gate=nn.Sequential(nn.Linear(36,16),nn.Sigmoid())
        self.head=nn.Linear(32 if mode=='HYBRID' else 16,3)
    def forward(self,x,s,mask,quality):
        h=self.temporal(torch.cat([x,mask],dim=2).transpose(1,2))
        t=self.temporal_proj(torch.cat([h[:,:,-n:].mean(-1) for n in (15,30,60)],dim=1))
        if self.mode=='TCN': z=t
        else:
            v=self.stat(s)
            if self.mode=='HYBRID': z=torch.cat([t,v],dim=1)
            else:
                g=self.gate(torch.cat([t,v,quality],dim=1)); z=g*t+(1-g)*v
        return self.head(z)

def feature_dependencies(cols, T):
    subsets=T.get_feature_subsets(cols)
    dep=np.ones((4,len(cols)),dtype=np.float32)
    for k,name in enumerate(('noSpeed','noX','noY','noZ')):
        dep[k,subsets[name]]=0
    return dep

def fit_predict(mode,seq,stat,soft,hard,train,test,cols,T,epochs=12,seed=42,return_faults=False):
    torch.set_num_threads(1);torch.manual_seed(seed); rng=np.random.default_rng(seed)
    assert seq.shape[1:]==(60,10) and stat.shape[1]==len(cols)
    # Training-fold-only transforms; the raw history is always <= decision endpoint.
    r=seq[train].reshape(-1,10); mu=r.mean(0); sd=r.std(0).clip(1e-4)
    x=((seq-mu)/sd).clip(-12,12).astype('float32')
    sc=StandardScaler().fit(stat[train])
    z=sc.transform(stat).clip(-12,12).astype('float32')
    assert np.isfinite(x).all() and np.isfinite(z).all()
    dep=feature_dependencies(cols,T)
    net=Net(mode,len(cols)); optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    weights=torch.tensor(T.class_w(np.bincount(hard[train],minlength=3)),dtype=torch.float32)
    tr_ids=np.flatnonzero(train)
    def batch(ids,augment,fault=None):
        xb=x[ids].copy(); sb=z[ids].copy(); mask=np.ones_like(xb); q=np.ones((len(ids),4),dtype='float32')
        if fault is not None:
            for k in fault:
                q[:,k]=0; mask[:,:,GROUPS[k]]=0; xb[:,:,GROUPS[k]]=0; sb[:,dep[k].astype(bool)]=0
        if augment:
            # One complete group loss in 25% of windows; zero in scaled space, mask explicit.
            selected=np.flatnonzero(rng.random(len(ids))<.25)
            for i,k in zip(selected,rng.integers(0,4,len(selected))):
                q[i,k]=0; mask[i,:,GROUPS[k]]=0; xb[i,:,GROUPS[k]]=0; sb[i,dep[k].astype(bool)]=0
        return [torch.from_numpy(a) for a in (xb,sb,mask,q)]
    # Fixed epochs predeclared for pilot; no implicit selection on held-out drivers.
    for _ in range(epochs):
        net.train()
        for ids in np.array_split(rng.permutation(tr_ids),int(np.ceil(len(tr_ids)/64))):
            out=net(*batch(ids,mode in ('RA','RA_HARD')))
            yh=torch.from_numpy(hard[ids]).long(); ys=torch.from_numpy(soft[ids].astype('float32'))
            logp=F.log_softmax(out,dim=1)
            target=F.one_hot(yh,3).float()
            if mode in ('RA','RA_NOFAULT'): target=.75*target+.25*ys
            wt=target*weights
            loss=-(wt*logp).sum()/wt.sum()
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); optimizer.step()
    net.eval()
    ids_list=np.array_split(np.flatnonzero(test),max(1,int(np.ceil(test.sum()/128))))
    with torch.no_grad():
        def infer(fault=None):
            return torch.cat([net(*batch(ids,False,fault)).softmax(1) for ids in ids_list]).numpy()
        p=infer()
        if return_faults:
            return p,{name:infer(group) for name,group in [('noSpeed',(0,)),('noX',(1,)),('noY',(2,)),('noZ',(3,)),('noXY',(1,2))]}
    return p

def self_test():
    torch.set_num_threads(1)
    for name in ['TCN','HYBRID','RA','RA_HARD','RA_NOFAULT']:
        n=Net(name,68); n.eval()
        x=torch.randn(3,60,10);s=torch.randn(3,68)
        out=n(x,s,torch.ones_like(x),torch.ones(3,4))
        assert out.shape==(3,3) and torch.isfinite(out).all()
        # Verify causal hidden activations: future perturbations cannot alter earlier output.
        a=torch.randn(2,20,60); b=a.clone(); b[:,:,31:]+=8
        with torch.no_grad():
            assert torch.allclose(n.temporal(a)[:,:,:31], n.temporal(b)[:,:,:31],atol=1e-6)
        print(name,sum(p.numel() for p in n.parameters()))
if __name__=='__main__': self_test()
