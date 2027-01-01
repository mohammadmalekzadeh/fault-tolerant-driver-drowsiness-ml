from pathlib import Path
import sys,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve();sys.path.insert(0,str(src/'src'))
import common as C,features as F
C.RAW_DIR=str(src/'data/raw');s=F.segment(C.load_all())
m=pd.read_csv(root/'results/cohort.csv');D=np.load(root/'data.npz') if (root/'data.npz').exists() else None
m2,_,seq,_=__import__('run_experiments').datasets(src,'common60')
assert np.array_equal(m2[['driver','seg','hard']].to_numpy(),m[['driver','seg','hard']].to_numpy()) and np.allclose(m2.end_t,m.end_t,rtol=0,atol=1e-8)
y=m2.hard.to_numpy();dr=m2.driver.to_numpy();seg=m2.seg.to_numpy();soft=m2[['soft_n','soft_d','soft_a']].to_numpy()
inds=[];keys=[]
for uid,idx in s.groupby('seg_uid').indices.items():
 for e in range(F.WIN-1+F.WARM,len(idx),F.STRIDE):
  if e>=59+F.WARM:
   ii=idx[e-59:e+1];inds.append(ii);keys.append((uid,s.t.iloc[ii[-1]]))
inds=np.array(inds);assert np.array_equal(np.array(keys)[:,0],m.seg) and np.allclose(np.array(keys)[:,1],m.end_t,rtol=0,atol=1e-8)
x=s[F.SIG].to_numpy(dtype=np.float32);times=s.t.to_numpy()[inds];assert np.array_equal(x[inds],seq)
def relative(z):
 z=z[inds].astype(float); mask=np.isfinite(z).all(1); z=np.where(mask[:,None,:],z,0.)
 z[:,:,1:9]-=np.median(z[:,:30,1:9],axis=1,keepdims=True)
 z[:,:,8]=(z[:,:,8]+180)%360-180
 a=z[:,:30]; b=z[:,30:]; q=lambda x,p:np.quantile(x,p,axis=1)
 ai=q(a,.75)-q(a,.25);bi=q(b,.75)-q(b,.25)
 d=np.diff(z,axis=1);d[:,:,8]=(d[:,:,8]+180)%360-180;v=np.abs(d/np.diff(times,axis=1)[:,:,None])
 X=np.hstack([np.median(b,axis=1)-np.median(a,axis=1),bi,ai,np.median(v[:,30:],axis=1),q(v[:,30:],.9),np.log((bi+1e-5)/(ai+1e-5)).clip(-8,8)])
 return np.where(np.tile(mask,(1,6)),X,np.nan),mask
clean,mask=relative(x);assert D is None or np.allclose(clean,D['clean'],rtol=0,atol=1e-10)
data={'clean':clean,'mask_clean':mask}
groups=s.groupby('seg_uid').indices
def corrupt(kind,train=False,seed=421):
 z=x.copy();rng=np.random.default_rng(seed)
 for uid,ii in groups.items():
  k=kind if kind!='mix' else rng.choice(['noise','speed','axis','gain','combined','A','B'])
  q=z[ii].copy();n=len(q)
  if k in ('noise','combined'):q[:,1:6]+=rng.normal(0,.015 if train else .035,(n,5))
  if k in ('gain','combined'):q[:,0:6]*=(1.15 if train else 1.30)
  if k in ('speed','combined'):
   start=n//3;length=min(100,max(30,n//5));q[start:start+length,0]=np.nan
  if k in ('axis','combined'):
   chans=[1,4] if not train else rng.choice([[1,4],[2,5]])
   q[:,chans]=np.nan
  if k=='A':q[:,1:]=np.nan
  if k=='B':q[:,4:]=np.nan
  z[ii]=q
 return relative(z)
for name,kind in [('N03','noise'),('N04','speed'),('N05','axis'),('N06','gain'),('N12','combined')]:
 data[name],data['mask_'+name]=corrupt(kind,seed=2027)
for n in range(2):
 data['aug'+str(n)],data['mask_aug'+str(n)]=corrupt('mix',True,seed=708+n)
if D is not None:
 for k,v in {**data,'y':y,'dr':dr,'seg':seg,'soft':soft}.items():assert np.allclose(v,D[k],rtol=0,atol=1e-10,equal_nan=True),k
 D.close()
np.savez_compressed(root/'data.npz',**data,y=y,dr=dr,seg=seg,soft=soft)
print('identical features',clean.shape,'missing test windows',{k:int((~data['mask_'+k]).any(1).sum()) for k in ['N03','N04','N05','N06','N12']},flush=True)
