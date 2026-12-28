"""Reproducible driver-grouped evaluation; never writes into original project."""
import argparse, hashlib, importlib, json, os, platform, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, confusion_matrix

def args():
    p=argparse.ArgumentParser()
    p.add_argument('--source', required=True, type=Path, help='Extracted original dms02_malek directory')
    p.add_argument('--out', default='results', type=Path)
    p.add_argument('--cohort', choices=['legacy30','common60'], default='legacy30')
    p.add_argument('--models', nargs='+', choices=['FULL','INV','CATBOOST','TCN','HYBRID','RA','RA_HARD','RA_NOFAULT','SEL40'], default=['FULL','INV'])
    p.add_argument('--epochs',type=int,default=12)
    return p.parse_args()

def datasets(source, cohort):
    sys.path.insert(0,str(source/'src'))
    C=importlib.import_module('common'); F=importlib.import_module('features'); T=importlib.import_module('train_final')
    C.RAW_DIR=str(source/'data/raw')
    d=C.load_all()
    assert not d.invalid.any() and np.isfinite(d[F.SIG].to_numpy()).all()
    s=F.segment(d); m,X,_=F.build(s)
    # Match the original 30-sample target, timestamp and feature vector exactly.
    # Common cohort only includes endpoints with >=60 historical samples after warm-up.
    keys=[]; seq=[]; keep=[]
    for uid, idx in s.groupby('seg_uid').indices.items():
        for e in range(F.WIN-1+F.WARM,len(idx),F.STRIDE):
            w=s.iloc[idx[e-F.WIN+1:e+1]]
            keys.append((uid,float(w.t.iloc[-1])))
            if e>=59+F.WARM:
                seq.append(s.iloc[idx[e-59:e+1]][F.SIG].to_numpy(dtype=np.float32))
                keep.append(True)
            else:
                keep.append(False)
    assert keys==list(zip(m.seg,m.end_t)), 'alignment mismatch'
    if cohort=='common60':
        m=m.loc[keep].reset_index(drop=True); X=X.loc[keep].reset_index(drop=True)
        seq=np.stack(seq); assert seq.shape==(len(m),60,10)
    else: seq=None
    assert np.allclose(m[['soft_n','soft_d','soft_a']].sum(axis=1),1)
    assert np.array_equal(m.hard.to_numpy(),m[['soft_n','soft_d','soft_a']].to_numpy().argmax(axis=1))
    assert not m.duplicated(['seg','end_t']).any()
    assert (m.groupby('seg').driver.nunique()==1).all()
    return m,X,seq,T

def metrics(y, p, pred, T):
    rec,far=T.rec_far(y,pred)
    return dict(n=len(y),drowsy_n=int((y==1).sum()),macro_f1=T.macro_f1(y,pred),
        drowsy_recall=rec,drowsy_far=far,drowsy_auroc=roc_auc_score(y==1,p[:,1]),
        drowsy_ap=average_precision_score(y==1,p[:,1]),log_loss=log_loss(y,p,labels=[0,1,2]),
        brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))))

def calibrate(P,y,seg,T):
    a=max(T.ALPHAS,key=lambda a:average_precision_score(y==1,T.ema(P,seg,a)[:,1]))
    c=T.fit_cal(T.ema(P,seg,a),y)
    assert np.isfinite(c).all() and c[0]>0
    pc=T.apply_cal(T.ema(P,seg,a),c)
    b,e=T.tune_offsets(pc,y)
    # If old finite grid has no feasible safety threshold, disable drowsy as a clearly recorded fallback.
    fallback=T.rec_far(y,T.apply_off(pc,e))[1]>.15
    if fallback: e=np.array([0.,-100.,0.])
    assert T.rec_far(y,T.apply_off(pc,e))[1]<=.15+1e-12
    return a,c,b,e,fallback

def run(name,m,X,T,out,seq=None,epochs=12):
    start=time.time(); y=m.hard.to_numpy(); dr=m.driver.to_numpy(); seg=m.seg.to_numpy()
    temporal=name in ('TCN','HYBRID','RA','RA_HARD','RA_NOFAULT')
    cols=[c for c in X.columns if name not in ('INV','TCN','HYBRID','RA','RA_HARD','RA_NOFAULT') or c not in T.LEVEL_DROP]
    X=X[cols].to_numpy(float); drivers=np.unique(dr)
    assert len(cols)==(68 if name=='INV' or temporal else 83)
    if temporal:
        assert seq is not None, 'Temporal models require common60 cohort'
        from temporal import fit_predict
    if name=='CATBOOST':
        from catboost import CatBoostClassifier
    def stable_select(tr):
        from scipy.stats import rankdata
        order={}
        for cls in (1,2):
            A=[]
            for g in np.unique(dr[tr]):
                ix=tr&(dr==g); z=y[ix]==cls
                if z.sum()<5 or (~z).sum()<5: continue
                rank=rankdata(X[ix],axis=0);n1=z.sum();n0=(~z).sum()
                A.append((rank[z].sum(0)-n1*(n1+1)/2)/(n1*n0))
            A=np.array(A); assert A.shape[0]>0
            order[cls]=np.argsort(-np.abs((A-.5).mean(0))/(A.std(0)+.02))
        chosen=[]
        for i in range(X.shape[1]):
            for cls in (1,2):
                k=int(order[cls][i])
                if k not in chosen and len(chosen)<40:chosen.append(k)
            if len(chosen)==40:break
        return np.array(sorted(chosen))
    def predict(tr,te):
        assert not set(dr[tr]) & set(dr[te]), 'driver overlap'
        assert not set(seg[tr]) & set(seg[te]), 'segment overlap'
        if temporal:
            p=fit_predict(name,seq,X,m[['soft_n','soft_d','soft_a']].to_numpy(),y,tr,te,cols,T,epochs=epochs)
        elif name=='CATBOOST':
            mod=CatBoostClassifier(iterations=200,depth=4,learning_rate=.06,l2_leaf_reg=3,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
            mod.fit(X[tr],y[tr],sample_weight=T.class_w(np.bincount(y[tr],minlength=3))[y[tr]])
            p=mod.predict_proba(X[te])
        elif name=='SEL40':
            chosen=stable_select(tr)
            p=T.pred_ens(T.train_ens(X[tr][:,chosen],y[tr]),X[te][:,chosen])
        else: p=T.pred_ens(T.train_ens(X[tr],y[tr]),X[te])
        assert p.shape==(sum(te),3) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
        return p
    raw=np.full((len(y),3),np.nan); inner={g:np.full_like(raw,np.nan) for g in drivers}
    for g in drivers:
        raw[dr==g]=predict(dr!=g,dr==g)
        print(name,'outer',g,flush=True)
    for g,h in combinations(drivers,2):
        te=(dr==g)|(dr==h); p=predict(~te,te)
        inner[g][dr==h]=p[dr[te]==h]; inner[h][dr==g]=p[dr[te]==g]
        print(name,'inner',g,h,flush=True)
    pc=np.full_like(raw,np.nan); bal=np.full(len(y),-1); safe=bal.copy(); fold=[]
    for g in drivers:
        tr=dr!=g; te=~tr
        assert np.isnan(inner[g][te]).all() and np.isfinite(inner[g][tr]).all()
        a,c,b,e,fallback=calibrate(inner[g][tr],y[tr],seg[tr],T)
        pc[te]=T.apply_cal(T.ema(raw[te],seg[te],a),c)
        bal[te]=T.apply_off(pc[te],b); safe[te]=T.apply_off(pc[te],e)
        for mode,pred in [('balanced',bal),('safety',safe)]:
            fold.append(dict(driver=int(g),mode=mode,alpha=a,temperature=float(c[0]),bias_d=float(c[1]),bias_a=float(c[2]),offset_d=float((b if mode=='balanced' else e)[1]),offset_a=float((b if mode=='balanced' else e)[2]),fallback=bool(fallback),**metrics(y[te],pc[te],pred[te],T)))
    assert np.isfinite(pc).all() and (bal>=0).all() and (safe>=0).all()
    summary=[]
    for mode,P,p in [('raw',raw,raw.argmax(1)),('balanced',pc,bal),('safety',pc,safe)]:
        summary.append(dict(model=name,mode=mode,features=(0 if name=='TCN' else 40 if name=='SEL40' else len(cols)),**metrics(y,P,p,T),worst_driver_recall=min(T.rec_far(y[dr==g],p[dr==g])[0] for g in drivers)))
    pd.DataFrame(summary).to_csv(out/f'{name}_summary.csv',index=False)
    details={'model':name,'seed':42,'epochs':epochs if temporal else None,'stat_features':0 if name=='TCN' else 40 if name=='SEL40' else len(cols),'temporal_channels':10 if temporal else 0,'software':{'sklearn':sklearn.__version__}}
    if temporal:
        import torch
        details['software']['torch']=torch.__version__
    if name=='CATBOOST':
        import catboost
        details['software']['catboost']=catboost.__version__
    (out/f'{name}_run_config.json').write_text(json.dumps(details,indent=2))
    pd.DataFrame(fold).to_csv(out/f'{name}_folds.csv',index=False)
    pred=m[['driver','seg','end_t','hard','soft_n','soft_d','soft_a']].copy()
    for j,k in enumerate(['normal','drowsy','aggressive']): pred['raw_'+k]=raw[:,j];pred['cal_'+k]=pc[:,j]
    pred['pred_balanced']=bal;pred['pred_safety']=safe
    pred.to_csv(out/f'{name}_oof.csv',index=False)
    (out/f'{name}_confusion.json').write_text(json.dumps({mode:confusion_matrix(y,p,labels=[0,1,2]).tolist() for mode,p in [('balanced',bal),('safety',safe)]},indent=2))
    print(name,'SUMMARY',pd.DataFrame(summary).to_string(index=False), 'seconds',time.time()-start,flush=True)

def main():
    a=args(); source=a.source.resolve(); out=a.out.resolve()/a.cohort; out.mkdir(parents=True,exist_ok=True)
    m,X,seq,T=datasets(source,a.cohort)
    m.to_csv(out/'cohort.csv',index=False)
    manifest={'cohort':a.cohort,'target':'argmax(mean(row-wise normalized DriveSafe ratios over last 30 samples))',
      'n':len(m),'classes':{str(k):int(v) for k,v in m.hard.value_counts().items()},
      'driver_counts':{str(k):int(v) for k,v in m.driver.value_counts().items()},
      'seed':42,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
      'input_sha256':{str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*(source/'data/raw').glob('*.csv'),*(source/'src').glob('*.py')]},
      'note':'30/60 nominal samples, no timestamp resampling; outer driver untouched during inner preprocessing, fitting, calibration and offset selection. All scores against weak labels.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('COHORT',a.cohort,len(m),m.hard.value_counts().to_dict(),flush=True)
    for name in a.models: run(name,m,X,T,out,seq,a.epochs)
if __name__=='__main__': main()
