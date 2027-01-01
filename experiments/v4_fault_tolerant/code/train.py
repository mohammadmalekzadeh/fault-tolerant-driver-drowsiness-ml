"""Outer and shared inner pair-exclusion fits; no test labels used to fit."""
import sys,time,pickle,json
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
root=Path(__file__).resolve().parent;out=root/'results';D=np.load(root/'data.npz')
y=D['y'];dr=D['dr'];seg=D['seg'];soft=D['soft'];gs=np.unique(dr)
m=pd.read_csv(out/'cohort.csv');assert np.array_equal(y,m.hard) and np.array_equal(dr,m.driver)
purity=m.purity.to_numpy();quality=(np.sort(soft,axis=1)[:,-1]-np.sort(soft,axis=1)[:,-2])*purity
X=D['clean'];cases=['clean','N03','N04','N05','N06','N12']
kind=sys.argv[1];regime=sys.argv[2] if len(sys.argv)>2 else 'clean'
if regime!='clean':cases=['clean']
if kind in ('A','B'):cases=['clean']
def sample(tr):
 ids=np.flatnonzero(tr);rng=np.random.default_rng(2027)
 if regime=='N07':
  # Keep a contiguous first or last half of each training segment, alternating deterministically.
  chunks=[]
  for j,g in enumerate(np.unique(seg[ids])):
   z=ids[seg[ids]==g];n=max(1,len(z)//2);chunks.append(z[:n] if j%2==0 else z[-n:])
  ids=np.sort(np.concatenate(chunks))
 if regime=='N09':
  pos=ids[y[ids]==1];drop=rng.choice(pos,len(pos)//2,replace=False);ids=ids[~np.isin(ids,drop)]
 yy=y[ids].copy();ss=soft[ids].copy()
 if regime=='N08':
  idx=rng.choice(len(ids),int(.2*len(ids)),replace=False);flip=rng.choice([1,2],len(idx))
  for j,k in zip(idx,flip):ss[j]=np.roll(ss[j],k); yy[j]=(yy[j]+k)%3
 assert len(np.unique(yy))==3
 return ids,yy,ss
def weights(yy,gg):
 w=np.empty(len(yy))
 for c in range(3):
  cg=np.unique(gg[yy==c])
  for g in cg:
   ix=(yy==c)&(gg==g);w[ix]=1/(len(cg)*ix.sum())
 return w/w.mean()
cols=np.tile(np.isin(np.arange(10),[0] if kind=='A' else [0,1,2,3] if kind=='B' else np.arange(10)),6)
maskkind=kind=='mask'
def arrange(key,ids):
 a=D[key][ids][:,cols]
 if maskkind:a=np.hstack([a,D['mask_'+key][ids].astype(float)])
 return a
def fit(tr,te):
 assert not set(dr[tr])&set(dr[te]) and not set(seg[tr])&set(seg[te])
 ti,yy,ss=sample(tr);w=weights(yy,dr[ti]);A=arrange('clean',ti)
 if maskkind:
  A=np.vstack([A,arrange('aug0',ti),arrange('aug1',ti)])
  yy=np.tile(yy,3);ss=np.tile(ss,(3,1));w=np.tile(w,3)/3
  q=np.tile(quality[ti],3)
 med=np.nanmedian(A,axis=0);assert np.isfinite(med).all()
 sc=StandardScaler().fit(np.where(np.isfinite(A),A,med))
 def lrinput(a):return sc.transform(np.where(np.isfinite(a),a,med)).clip(-12,12)
 a=lrinput(A);lr=LogisticRegression(C=.3,max_iter=1500).fit(a,yy,sample_weight=w*(3 if maskkind else 1))
 hgb=HistGradientBoostingClassifier(max_depth=3,learning_rate=.06,max_iter=100,min_samples_leaf=20,l2_regularization=2,early_stopping=False,random_state=42).fit(A,yy,sample_weight=w*(3 if maskkind else 1))
 if maskkind:
  # soft target using imperfect scores, not hidden clean labels (including N08).
  lam=.5*(1-q);t=(1-lam[:,None])*np.eye(3)[yy]+lam[:,None]*ss
  lrsoft=LogisticRegression(C=.3,max_iter=1500).fit(np.repeat(a,3,axis=0),np.tile(np.arange(3),len(yy)),sample_weight=(w[:,None]*3*t).ravel())
 pp={};ids=np.flatnonzero(te)
 for key in cases:
  B=arrange(key,ids);bl=lrinput(B);h=hgb.predict_proba(B);pp[(key,'hard')]=(lr.predict_proba(bl)+h)/2
  if maskkind:pp[(key,'soft')]=(lrsoft.predict_proba(bl)+h)/2
 return pp
keys=[(k,v) for k in cases for v in (['hard','soft'] if maskkind else ['hard'])]
raw={k:np.full((len(y),3),np.nan) for k in keys};inner={k:np.full((len(gs),len(y),3),np.nan) for k in keys}
for i,g in enumerate(gs):
 te=dr==g;pr=fit(~te,te)
 for k in keys:raw[k][te]=pr[k]
 print(kind,regime,'outer',g,flush=True)
for i,j in combinations(range(len(gs)),2):
 g,h=gs[i],gs[j];te=(dr==g)|(dr==h);pr=fit(~te,te)
 for k in keys:inner[k][i,dr==h]=pr[k][dr[te]==h];inner[k][j,dr==g]=pr[k][dr[te]==g]
 print(kind,regime,'inner',g,h,flush=True)
for k in keys:
 name=f'{kind}_{regime}_{k[0]}_{k[1]}'
 np.savez_compressed(out/f'{name}_pred.npz',raw=raw[k],inner=inner[k])
print('DONE',kind,regime,flush=True)
