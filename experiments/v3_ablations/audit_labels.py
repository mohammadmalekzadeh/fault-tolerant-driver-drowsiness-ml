"""Descriptive weak-label and error audit; no diagnostic outcome used as test labels."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;out=root/'results';src=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(src/'src'));import common as C,features as F
C.RAW_DIR=str(src/'data/raw'); d=C.load_all()
extra=pd.concat([pd.read_csv(src/'data/raw'/f'D{i}_merged.csv',usecols=['Type of road (motorway, trunk, secondary...)','Reliability of obtained maxspeed (0=unknown, 1=reliable, 2=used previously obtained maxspeed,3=estimated by type of road)','Maximum allowed speed of current road (km/h)']) for i in range(1,7)],ignore_index=True)
assert len(extra)==len(d);d['road']=extra['Type of road (motorway, trunk, secondary...)'].fillna('unknown');
s=F.segment(d);m=pd.read_csv(out/'cohort.csv')
rows=[];ctx=[]
for uid,idx in s.groupby('seg_uid').indices.items():
 for e in range(F.WIN-1+F.WARM,len(idx),F.STRIDE):
  if e<59+F.WARM:continue
  w=s.iloc[idx[e-29:e+1]]; hist=s.iloc[idx[e-59:e-29]]
  pr=w[['pn_n','pn_d','pn_a']].to_numpy();soft=pr.mean(0); scores=np.sort(soft)
  hard=int(soft.argmax()); votes=np.bincount(pr.argmax(1),minlength=3); r=w.road.value_counts()
  # Road context is descriptive only; no OSM fields used as model inputs.
  rows.append(dict(driver=int(w.driver.iloc[-1]),seg=uid,end_t=w.t.iloc[-1],hard=hard,margin=scores[-1]-scores[-2],entropy=-(soft*np.log(np.clip(soft,1e-12,1))).sum()/np.log(3),vote_label=int(votes.argmax()),last10_label=int(pr[-10:].mean(0).argmax()),first10_label=int(pr[:10].mean(0).argmax()),road_majority=r.index[0],road_fraction=r.iloc[0]/len(w),history_speed_median=hist.speed.median(),recent_speed_median=w.speed.median()))
  # Timestamp-aligned causal context proxy. No map, GPS coords, labels or driver id.
  a=hist[F.SIG].to_numpy(); b=w[F.SIG].to_numpy()
  hspeed=a[:,0]; bspeed=b[:,0]
  ctx.append([np.median(hspeed),np.quantile(hspeed,.1),np.quantile(hspeed,.9),np.mean(hspeed<50),np.mean(hspeed>=90),np.median(np.abs(np.diff(hspeed))),np.median(np.abs(a[:,9])),np.quantile(np.abs(a[:,9]),.9),np.median(np.abs(np.diff(a[:,1]))),np.median(np.abs(np.diff(a[:,2]))),np.median(np.abs(b[:,0]-np.median(hspeed))),np.mean(bspeed<50)-np.mean(hspeed<50)])
r=pd.DataFrame(rows)
assert np.array_equal(r[['driver','seg']],m[['driver','seg']]) and np.allclose(r.end_t,m.end_t,rtol=0,atol=1e-8)
mismatch=r.hard!=m.hard
assert (r.loc[mismatch,'margin']<1e-12).all()
r['recomputed_hard']=r.hard; r['hard']=m.hard; r['end_t']=m.end_t
r.loc[mismatch,['driver','seg','end_t','hard','recomputed_hard','margin']].to_csv(out/'numeric_ties.csv',index=False)
print('Numeric ties changing argmax due to summation order:',int(mismatch.sum()),flush=True)
r['purity']=m.purity;r['soft_d']=m.soft_d;r['tie_rows']=m.n_tie
r['vote_disagrees']=r.vote_label!=r.hard;r['last10_disagrees']=r.last10_label!=r.hard;r['first10_disagrees']=r.first10_label!=r.hard
r['low_margin']=r.margin<.15;r['mixed']=r.purity<.8
p=pd.read_csv(root/'baseline_v2/rel_group_oof.csv');assert np.array_equal(p[['driver','seg','end_t','hard']],r[['driver','seg','end_t','hard']])
r['score']=p.cal_drowsy;r['pred']=p.pred_robust;r['fn']=(r.hard==1)&(r.pred!=1);r['fp']=(r.hard!=1)&(r.pred==1);r['tp']=(r.hard==1)&(r.pred==1)
r.to_csv(out/'label_error_windows.csv',index=False)
def summarize(g):
 y=g.fn|g.tp;return pd.Series(dict(n=len(g),positives=y.sum(),margin_median=g.margin.median(),entropy_median=g.entropy.median(),purity_mean=g.purity.mean(),low_margin_count=g.low_margin.sum(),mixed_count=g.mixed.sum(),vote_disagreements=g.vote_disagrees.sum(),last10_disagreements=g.last10_disagrees.sum(),first10_disagreements=g.first10_disagrees.sum(),fn=g.fn.sum(),fp=g.fp.sum(),tp=g.tp.sum(),recall=g.tp.sum()/y.sum() if y.any() else np.nan,far=g.fp.sum()/(~y).sum() if (~y).any() else np.nan,auc=roc_auc_score(y,g.score) if y.any() and (~y).any() else np.nan))
for name,keys in [('driver_label',['driver']),('driver_class_label',['driver','hard']),('segment_error',['driver','seg']),('road_error',['road_majority']),('margin_error',['low_margin']),('purity_error',['mixed'])]:
 r.groupby(keys).apply(summarize,include_groups=True).reset_index().to_csv(out/f'{name}.csv',index=False)
np.save(root/'context.npy',np.asarray(ctx));assert np.isfinite(ctx).all()
print(summarize(r));print(r.groupby('driver').apply(summarize,include_groups=True).to_string()); print(r[r.driver==5].groupby('seg').apply(summarize,include_groups=True).to_string())
