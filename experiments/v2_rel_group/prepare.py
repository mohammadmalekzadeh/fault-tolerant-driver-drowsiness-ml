"""Common60 unchanged labels; causal feature variants and descriptive shift analysis."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wasserstein_distance
from run_experiments import datasets
root=Path(__file__).resolve().parent
source=Path(sys.argv[1]).resolve()
m,X,seq,T=datasets(source,'common60')
import common as C, features as F
s=F.segment(C.load_all())
times=[]
for uid,idx in s.groupby('seg_uid').indices.items():
    for e in range(F.WIN-1+F.WARM,len(idx),F.STRIDE):
        if e>=59+F.WARM: times.append(s.iloc[idx[e-59:e+1]].t.to_numpy())
times=np.stack(times)
assert np.allclose(times[:,-1],m.end_t) and (np.diff(times,axis=1)>0).all()
# Relative history: first 30 samples form reference for last 30.
# Remove accelerometer offset from all 60 samples, preserving changes.
def relative(seq,times):
    z=seq.astype(float).copy()
    center=[1,2,3,4,5,6,7,8]
    z[:,:,center]-=np.median(z[:,:30,center],axis=1,keepdims=True)
    # yaw circular difference; other angles are not wrap-corrected.
    z[:,:,8]=(z[:,:,8]+180)%360-180
    a=z[:,:30]; b=z[:,30:]
    q=lambda x,p: np.quantile(x,p,axis=1)
    iqr=q(a,.75)-q(a,.25); b_iqr=q(b,.75)-q(b,.25)
    dt=np.diff(times,axis=1)
    delta=np.diff(z,axis=1); delta[:,:,8]=(delta[:,:,8]+180)%360-180
    vel=delta/dt[:,:,None]
    feats=[]; names=[]
    for v,n in [(np.median(b,axis=1)-np.median(a,axis=1),'median_change'),(b_iqr,'recent_iqr'),(iqr,'history_iqr'),
                (np.median(np.abs(vel[:,30:]),axis=1),'median_abs_derivative'),(q(np.abs(vel[:,30:]),.9),'p90_abs_derivative'),
                (np.log((b_iqr+1e-5)/(iqr+1e-5)).clip(-8,8),'log_iqr_ratio')]:
        feats.append(v); names.extend([f'{k}_{n}' for k in F.SIG])
    return z.astype('float32'),np.hstack(feats),names
seqrel,rel,names=relative(seq,times)
# numerical invariance check for static acceleration offset, no yaw perturbation
shift=seq.copy(); shift[:,:,1:6]+=np.array([.25,-.2,.3,.1,-.1])
zr,rr,_=relative(shift,times)
assert np.allclose(seqrel[:,:,1:6],zr[:,:,1:6],atol=2e-6)
# ratio near degeneracy can amplify float32 rounding; verify other direct features
assert np.allclose(rel[:,:50],rr[:,:50],atol=2e-5)
inv=[c for c in X if c not in T.LEVEL_DROP]
# causal dynamic relative representation uses only window history, no driver-wide statistics.
m.to_csv(root/'results/cohort.csv',index=False)
np.savez_compressed(root/'cache.npz',seq=seq,seqrel=seqrel,X=X[inv].to_numpy(),rel=rel,cols=inv,relcols=names,driver=m.driver,seg=m.seg,y=m.hard,soft=m[['soft_n','soft_d','soft_a']])
rows=[]; shifts=[]; label_assoc=[]
for g in sorted(m.driver.unique()):
    ix=m.driver==g; other=~ix; dt=np.diff(times[ix],axis=1)
    rows.append(dict(driver=g,n=int(ix.sum()),segments=m[ix].seg.nunique(),normal=int((m[ix].hard==0).sum()),drowsy=int((m[ix].hard==1).sum()),aggressive=int((m[ix].hard==2).sum()),drowsy_prevalence=float((m[ix].hard==1).mean()),top_median=m[ix].top.median(),purity_median=m[ix].purity.median(),dt_median=np.median(dt),dt_p05=np.quantile(dt,.05),dt_p95=np.quantile(dt,.95),duration_median=np.median(times[ix,-1]-times[ix,0])))
    # Wasserstein distance standardized by pooled other-driver IQR; not a model feature.
    for family,a,cols in [('raw',X.to_numpy(),list(X)),('relative',rel,names)]:
        for i,k in enumerate(cols):
            train=a[other,i]; test=a[ix,i]; scale=np.quantile(train,.75)-np.quantile(train,.25)
            shifts.append(dict(driver=g,family=family,feature=k,median_driver=np.median(test),median_others=np.median(train),other_iqr=scale,distance=wasserstein_distance(test,train)/max(scale,1e-6)))
            y=m.hard[ix].to_numpy()==1; r=rankdata(test); auc=(r[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
            label_assoc.append(dict(driver=g,family=family,feature=k,univariate_auc=auc))
pd.DataFrame(rows).to_csv(root/'results/driver_profile.csv',index=False)
pd.DataFrame(shifts).to_csv(root/'results/feature_shift.csv',index=False)
pd.DataFrame(label_assoc).to_csv(root/'results/label_association.csv',index=False)
(root/'results/source_hashes.json').write_text(json.dumps({str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.rglob('*')) if p.is_file() and '__pycache__' not in str(p)},indent=2))
print(pd.DataFrame(rows).to_string(index=False),flush=True)
print(pd.DataFrame(shifts).query('driver==5').sort_values('distance',ascending=False).head(15).to_string(index=False),flush=True)
