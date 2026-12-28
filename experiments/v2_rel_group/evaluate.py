"""Nested evaluation, selection and exploratory cluster bootstrap on fixed Common60."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from run_experiments import calibrate, metrics
root=Path(__file__).resolve().parent; out=root/'results'
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'src')); import train_final as T
m=pd.read_csv(out/'cohort.csv'); y=m.hard.to_numpy();dr=m.driver.to_numpy();seg=m.seg.to_numpy(); gs=np.unique(dr)
names=['inv_group','rel_group','combined_group','combined_class','rel_binary','dg_tcn42','dg_tcn73']
pool={n:dict(np.load(out/f'{n}_pred.npz')) for n in names}
pool['dg_tcn_ensemble']={k:(pool['dg_tcn42'][k]+pool['dg_tcn73'][k])/2 for k in ('raw','inner')}
families=['inv_group','rel_group','combined_group','combined_class','rel_binary','dg_tcn_ensemble']
for n,d in pool.items():
    assert np.isfinite(d['raw']).all()
    for i,g in enumerate(gs):
        assert np.isnan(d['inner'][i,dr==g]).all() and np.isfinite(d['inner'][i,dr!=g]).all()
def robust_offset(p,y,dr):
    L=np.log(np.clip(p,1e-6,1)); best=(-1e9,np.array([0.,-100.,0.]))
    for bd in np.arange(-1,4.01,.25):
        for ba in np.arange(-1,2.01,.25):
            off=np.array([0.,bd,ba]); pred=(L+off).argmax(1)
            rec,far=T.rec_far(y,pred)
            rs,fs=np.array([T.rec_far(y[dr==g],pred[dr==g]) for g in np.unique(dr)]).T
            if far<=.15 and fs.max()<=.25:
                score=.5*rs.mean()+.5*rs.min()+.001*T.macro_f1(y,pred)
                if score>best[0]: best=(score,off)
    return best[1]
summary=[];folds=[];choices=[]; predictions={}
for name in [*pool,'nested_select']:
    pc=np.full((len(y),3),np.nan); preds={k:np.full(len(y),-1) for k in ('balanced','safety','robust')}
    for i,g in enumerate(gs):
        tr=dr!=g;te=~tr
        if name=='nested_select':
            # Choose using only held-in drivers' inner OOF scores, equal driver weight.
            scores={}
            for n in families:
                ip=pool[n]['inner'][i,tr]
                score=max(np.mean([average_precision_score(y[tr][dr[tr]==h]==1,T.ema(ip,seg[tr],a)[dr[tr]==h,1]) for h in gs if h!=g]) for a in T.ALPHAS)
                scores[n]=score
                choices.append(dict(outer_driver=g,candidate=n,inner_mean_driver_ap=score))
            n=max(scores,key=scores.get)
        else:n=name
        raw=pool[n]['raw']; inner=pool[n]['inner'][i,tr]
        a,c,b,e,f=calibrate(inner,y[tr],seg[tr],T)
        inner_cal=T.apply_cal(T.ema(inner,seg[tr],a),c)
        r=robust_offset(inner_cal,y[tr],dr[tr])
        pc[te]=T.apply_cal(T.ema(raw[te],seg[te],a),c)
        for mode,off in [('balanced',b),('safety',e),('robust',r)]:
            preds[mode][te]=T.apply_off(pc[te],off)
            rec_in,far_in=T.rec_far(y[tr],T.apply_off(inner_cal,off))
            folds.append(dict(model=name,selected=n,driver=g,mode=mode,alpha=a,temperature=c[0],bias_d=c[1],bias_a=c[2],offset_d=off[1],offset_a=off[2],inner_recall=rec_in,inner_far=far_in,**metrics(y[te],pc[te],preds[mode][te],T)))
    pred=m[['driver','seg','end_t','hard']].copy()
    for j,k in enumerate(['normal','drowsy','aggressive']):pred['cal_'+k]=pc[:,j]
    for mode,p in preds.items():
        pred['pred_'+mode]=p
        summary.append(dict(model=name,mode=mode,**metrics(y,pc,p,T),worst_driver_recall=min(T.rec_far(y[dr==g],p[dr==g])[0] for g in gs),max_driver_far=max(T.rec_far(y[dr==g],p[dr==g])[1] for g in gs)))
    pred.to_csv(out/f'{name}_oof.csv',index=False)
    (out/f'{name}_confusion.json').write_text(json.dumps({mode:confusion_matrix(y,p,labels=[0,1,2]).tolist() for mode,p in preds.items()},indent=2))
    predictions[name]=pred
    print(name,pd.DataFrame(summary).tail(3).to_string(index=False),flush=True)
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(choices).to_csv(out/'nested_choices.csv',index=False)
# Paired cluster bootstrap against exact previous INV OOF (descriptive; only 6 drivers).
base=pd.read_csv(Path(sys.argv[2])/'INV_oof.csv')
assert np.array_equal(base[['driver','seg','end_t','hard']],m[['driver','seg','end_t','hard']])
rng=np.random.default_rng(42); groups=[np.flatnonzero(dr==g) for g in gs]; samples=[np.concatenate([groups[i] for i in ids]) for ids in rng.integers(0,len(gs),(2000,len(gs)))]
rows=[]
for name,df in predictions.items():
    for mode in ('balanced','safety','robust'):
        base_mode='balanced' if mode=='balanced' else 'safety'; a=df['pred_'+mode].to_numpy();b=base['pred_'+base_mode].to_numpy()
        def delta(ix):
            r1,f1=T.rec_far(y[ix],a[ix]);r0,f0=T.rec_far(y[ix],b[ix])
            return [T.macro_f1(y[ix],a[ix])-T.macro_f1(y[ix],b[ix]),r1-r0,f1-f0]
        est=delta(np.arange(len(y))); boot=np.array([delta(ix) for ix in samples])
        for j,k in enumerate(['macro_f1','recall','far']):rows.append(dict(model=name,mode=mode,baseline='INV_'+base_mode,metric=k,difference=est[j],lo=np.quantile(boot[:,j],.025),hi=np.quantile(boot[:,j],.975)))
pd.DataFrame(rows).to_csv(out/'cluster_bootstrap.csv',index=False)
