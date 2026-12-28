"""Fixed candidate development with strictly nested leave-driver-out."""
import argparse,sys
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
root=Path(__file__).resolve().parent;out=root/'results'
p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--candidate',required=True,choices=['confidence','context','context_confidence','stable30','rank','rank_context']);a=p.parse_args()
sys.path.insert(0,str(a.source.resolve()/'src'));import train_final as T
D=np.load(root/'cache.npz');m=pd.read_csv(out/'cohort.csv');y=D['y'];dr=D['driver'];seg=D['seg'];gs=np.unique(dr)
X=D['rel'];ctx=np.load(root/'context.npy');soft=D['soft']; margin=np.sort(soft,axis=1)[:,-1]-np.sort(soft,axis=1)[:,-2]
quality=.5+.5*(margin*m.purity.to_numpy()) # bounded 0.5–1, preserves every training sample
name=a.candidate
def weights(tr,conf):
    w=np.ones(tr.sum()); yy=y[tr];gg=dr[tr];q=quality[tr] if conf else np.ones(tr.sum())
    for c in range(3):
        cg=np.unique(gg[yy==c])
        for g in cg:
            ix=(yy==c)&(gg==g);w[ix]=q[ix]/(len(cg)*q[ix].sum())
    return w/w.mean()
def select(tr):
    # Equal weight among drivers with >=5 positive/negative observations.
    scores=[]
    for c in (1,2):
        aucs=[]
        for g in np.unique(dr[tr]):
            ii=tr&(dr==g);z=y[ii]==c
            if z.sum()<5 or (~z).sum()<5:continue
            r=rankdata(X[ii],axis=0);aucs.append((r[z].sum(0)-z.sum()*(z.sum()+1)/2)/(z.sum()*(~z).sum())-.5)
        auc=np.array(aucs)
        # Reward discriminative direction consistent across training drivers.
        scores.append(np.abs(auc.mean(0))/(.05+auc.std(0)))
    chosen=[]
    for k in range(X.shape[1]):
        for s in scores:
            j=int(np.argsort(-s,kind='stable')[k])
            if j not in chosen and len(chosen)<30:chosen.append(j)
    return np.array(sorted(chosen))
chosen_rows=[]
def pred(tr,te):
    assert not set(dr[tr])&set(dr[te]) and not set(seg[tr])&set(seg[te])
    usectx=name in ('context','context_confidence','rank_context')
    A=np.hstack([X,ctx]) if usectx else X
    if name=='stable30':
        keep=select(tr);A=A[:,keep];chosen_rows.append(dict(train_drivers=','.join(map(str,np.unique(dr[tr]))),features='|'.join(D['relcols'][keep])))
    w=weights(tr,name in ('confidence','context_confidence'))
    sc=StandardScaler().fit(A[tr]); xtr=sc.transform(A[tr]).clip(-12,12);xte=sc.transform(A[te]).clip(-12,12)
    lr=LogisticRegression(C=.3,max_iter=1500).fit(xtr,y[tr],sample_weight=w)
    hgb=HistGradientBoostingClassifier(max_depth=3,learning_rate=.06,max_iter=100,min_samples_leaf=20,l2_regularization=2,early_stopping=False,random_state=42).fit(A[tr],y[tr],sample_weight=w)
    prob=(lr.predict_proba(xte)+hgb.predict_proba(A[te]))/2
    if name in ('rank','rank_context'):
        # Segment-balanced difference learning: pair positive/negative windows within training segments only.
        # Differences remove constant segment-level offsets; train with both orderings.
        rng=np.random.default_rng(42);sy=seg[tr];yy=y[tr]; dif=[];ww=[]
        for u in np.unique(sy):
            ip=np.flatnonzero((sy==u)&(yy==1));ineg=np.flatnonzero((sy==u)&(yy!=1))
            if len(ip)<3 or len(ineg)<3:continue
            n=min(256,len(ip)*len(ineg)); ii=rng.choice(len(ip)*len(ineg),n,replace=False)
            dx=xtr[ip[ii//len(ineg)]]-xtr[ineg[ii%len(ineg)]]
            dif.append(dx);ww.extend([1/n]*n)
        assert dif
        dif=np.concatenate(dif);ww=np.array(ww);ww=ww/ww.mean()
        model=LogisticRegression(C=.05,fit_intercept=False,max_iter=1500).fit(np.r_[dif,-dif],np.r_[np.ones(len(dif)),np.zeros(len(dif))],sample_weight=np.r_[ww,ww])
        # Blend ranking and absolute head; score centering only over training samples.
        z=model.decision_function(xte)-np.median(model.decision_function(xtr))
        d=expit(.5*logit(prob[:,1].clip(1e-6,1-1e-6))+.5*z)
        other=prob[:,[0,2]]/(prob[:,[0,2]].sum(1,keepdims=True))
        prob=np.stack([(1-d)*other[:,0],d,(1-d)*other[:,1]],axis=1)
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
    return prob
raw=np.full((len(y),3),np.nan);inner=np.full((len(gs),len(y),3),np.nan)
for i,g in enumerate(gs):
    raw[dr==g]=pred(dr!=g,dr==g);print(name,'outer',g,flush=True)
for i,j in combinations(range(len(gs)),2):
    g,h=gs[i],gs[j];te=(dr==g)|(dr==h);pr=pred(~te,te)
    inner[i,dr==h]=pr[dr[te]==h];inner[j,dr==g]=pr[dr[te]==g];print(name,'inner',g,h,flush=True)
np.savez_compressed(out/f'{name}_pred.npz',raw=raw,inner=inner)
if chosen_rows:pd.DataFrame(chosen_rows).to_csv(out/'stable30_features.csv',index=False)
