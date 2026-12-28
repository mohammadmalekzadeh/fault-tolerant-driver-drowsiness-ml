"""Recompute results solely from aligned, already-produced out-of-fold predictions."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score,confusion_matrix
root=Path(__file__).resolve().parents[1]; evidence=root/'evidence'; out=root/'results';out.mkdir(exist_ok=True)
names=['FULL','INV','RA_HARD','rel_group']
data={n:pd.read_csv(evidence/f'{n}_oof.csv') for n in names}
keys=['driver','seg','end_t','hard'];base=data['FULL']; y=base.hard.to_numpy();dr=base.driver.to_numpy();gs=np.unique(dr)
for n,d in data.items():
    assert np.array_equal(base[keys],d[keys]),n
    assert np.isfinite(d[['cal_normal','cal_drowsy','cal_aggressive']]).all().all()
    assert np.allclose(d[['cal_normal','cal_drowsy','cal_aggressive']].sum(axis=1),1)
assert len(y)==2786 and (y==1).sum()==265 and len(gs)==6
assert not base.duplicated(keys[:3]).any()
def stat(ix,pred,score):
    yy=y[ix];pp=pred[ix];ss=score[ix];z=yy==1;a=pp==1
    tp=int((z&a).sum());fp=int((~z&a).sum());fn=int((z&~a).sum());tn=int((~z&~a).sum())
    return dict(macro_f1=f1_score(yy,pp,labels=[0,1,2],average='macro',zero_division=0),recall=tp/(tp+fn),far=fp/(fp+tn),precision=tp/max(tp+fp,1),auroc=roc_auc_score(z,ss),ap=average_precision_score(z,ss),tp=tp,fp=fp,fn=fn,tn=tn)
pool={};rows=[];fold=[];cm=[]
for n,d in data.items():
    for mode in ('balanced','safety','robust'):
        if 'pred_'+mode not in d:continue
        pred=d['pred_'+mode].to_numpy(); score=d.cal_drowsy.to_numpy();pool[n,mode]=(pred,score)
        r=stat(np.arange(len(y)),pred,score); rows.append(dict(model=n,mode=mode,n=len(y),**r,worst_driver_recall=min(stat(np.flatnonzero(dr==g),pred,score)['recall'] for g in gs)))
        for g in gs:fold.append(dict(model=n,mode=mode,driver=g,n=int((dr==g).sum()),**stat(np.flatnonzero(dr==g),pred,score)))
        for i,j in np.ndindex(3,3):cm.append(dict(model=n,mode=mode,actual=i,predicted=j,n=int(confusion_matrix(y,pred,labels=[0,1,2])[i,j])))
pd.DataFrame(rows).to_csv(out/'main_metrics.csv',index=False);pd.DataFrame(fold).to_csv(out/'per_driver_metrics.csv',index=False);pd.DataFrame(cm).to_csv(out/'confusion_matrices.csv',index=False)
# Pair same modes, plus pragmatic robust-vs-safety explicitly different decision rules.
rng=np.random.default_rng(42); counts=np.array([np.bincount(v,minlength=6) for v in rng.integers(0,6,(2000,6))]);uniq,inverse=np.unique(counts,axis=0,return_inverse=True)
groups=[np.flatnonzero(dr==g) for g in gs]; indices=[np.concatenate([groups[j] for j,k in enumerate(c) for _ in range(k)]) for c in uniq]
metrics=['macro_f1','recall','far','precision','auroc','ap']; bcache={}
for key,(p,s) in pool.items():
    bcache[key]=np.array([[v[k] for k in metrics] for v in (stat(ix,p,s) for ix in indices)])[inverse]
result=[]
for model in ['FULL','INV','RA_HARD']:
    for a,b in [('balanced','balanced'),('safety','safety'),('robust','safety')]:
        k=('rel_group',a);j=(model,b); sa=stat(np.arange(len(y)),*pool[k]);sb=stat(np.arange(len(y)),*pool[j]);z=bcache[k]-bcache[j]
        for i,m in enumerate(metrics):result.append(dict(proposed_mode=a,baseline=model,baseline_mode=b,matched_policy=a==b,metric=m,delta=sa[m]-sb[m],lo=np.quantile(z[:,i],.025),hi=np.quantile(z[:,i],.975),resamples=2000,independent_clusters=6))
pd.DataFrame(result).to_csv(out/'paired_cluster_bootstrap.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print('PASS: identical 2786 keys, label order, finite probability normalization, metrics, paired grouped resampling.')
