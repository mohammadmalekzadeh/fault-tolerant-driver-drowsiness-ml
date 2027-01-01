import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix
from run_experiments import calibrate,metrics
root=Path(__file__).resolve().parent;out=root/'results';D=np.load(root/'data.npz')
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'src'));import train_final as T
m=pd.read_csv(out/'cohort.csv');y=m.hard.to_numpy();dr=m.driver.to_numpy();seg=m.seg.to_numpy();gs=np.unique(dr)
def robust_offset(p,y,dr):
 L=np.log(np.clip(p,1e-6,1));best=(-1e9,np.array([0.,-100.,0.]))
 for bd in np.arange(-1,4.01,.25):
  for ba in np.arange(-1,2.01,.25):
   off=np.array([0.,bd,ba]); pred=(L+off).argmax(1)
   rec,far=T.rec_far(y,pred)
   rs,fs=np.array([T.rec_far(y[dr==g],pred[dr==g]) for g in np.unique(dr)]).T
   if far<=.15 and fs.max()<=.25:
    score=.5*rs.mean()+.5*rs.min()+.001*T.macro_f1(y,pred)
    if score>best[0]:best=(score,off)
 return best[1]
def load(k,r,s,v='hard'):
 return dict(np.load(out/f'{k}_{r}_{s}_{v}_pred.npz'))
def pool(n,r,s):
 if n in ('A','B','C'):return load(n,r,s)
 k,v=n.split('_');p=load('mask',r,s,v)
 if k=='mask':return p
 c=load('C',r,s);w=D['mask_'+s].all(1)[:,None]*.5
 return dict(raw=w*c['raw']+(1-w)*p['raw'],inner=w[None]*c['inner']+(1-w[None])*p['inner'])
def ent(p):return -(p*np.log(np.clip(p,1e-12,1))).sum(1)/np.log(3)
def met(yy,pp,pred):
 z=metrics(yy,pp,pred,T);cm=confusion_matrix(yy,pred,labels=[0,1,2]);tp=cm[1,1];fp=cm[:,1].sum()-tp
 return dict(**z,accuracy=accuracy_score(yy,pred),balanced_accuracy=balanced_accuracy_score(yy,pred),precision=tp/max(1,tp+fp),TP=tp,FP=fp,FN=cm[1,:].sum()-tp,TN=cm.sum()-cm[1,:].sum()-fp)
rows=[];folds=[];unc=[];predictions={}
for regime in ['clean','N07','N08','N09']:
 if not (out/f'C_{regime}_clean_hard_pred.npz').exists() or not (out/f'mask_{regime}_clean_soft_pred.npz').exists():continue
 for name in (['A','B','C','mask_hard','mask_soft','UMRG_hard','UMRG_soft'] if regime=='clean' else ['C','UMRG_hard','UMRG_soft']):
  p=pool(name,regime,'clean');pars=[];scenarios=['clean','N03','N04','N05','N06','N12'] if regime=='clean' and name not in ('A','B') else ['clean']
  for i,g in enumerate(gs):
   tr=dr!=g;te=~tr;inner=p['inner'][i,tr]
   assert np.isnan(p['inner'][i,te]).all() and np.isfinite(inner).all()
   a,c,b,e,f=calibrate(inner,y[tr],seg[tr],T)
   ic=T.apply_cal(T.ema(inner,seg[tr],a),c)
   r=robust_offset(ic,y[tr],dr[tr]);q=np.quantile(ent(ic),.9)
   pars.append((a,c,b,r,q))
  for s in scenarios:
   case=regime if regime!='clean' else s; raw=pool(name,regime,s)['raw'];pc=np.zeros_like(raw);pr={k:np.zeros(len(y),int) for k in ['balanced','robust']};covered=np.zeros(len(y),bool)
   for i,g in enumerate(gs):
    te=dr==g;a,c,b,r,q=pars[i];pc[te]=T.apply_cal(T.ema(raw[te],seg[te],a),c);covered[te]=ent(pc[te])<=q
    for mode,off in [('balanced',b),('robust',r)]:
     pr[mode][te]=T.apply_off(pc[te],off)
     folds.append(dict(scenario=case,model=name,driver=g,mode=mode,alpha=a,temperature=c[0],offset_d=off[1],offset_a=off[2],entropy_threshold=q,**met(y[te],pc[te],pr[mode][te])))
   d=m[['driver','seg','end_t','hard']].copy()
   for j,k in enumerate(['normal','drowsy','aggressive']):d['cal_'+k]=pc[:,j]
   d['covered']=covered;d['entropy']=ent(pc)
   for mode,pred in pr.items():
    d['pred_'+mode]=pred;rows.append(dict(scenario=case,model=name,mode=mode,**met(y,pc,pred),worst_driver_recall=min(T.rec_far(y[dr==g],pred[dr==g])[0] for g in gs)))
    if case=='clean':
     for label,ix in [('all',np.ones(len(y),bool)),('higher_agreement',(m.purity>=.8)&((np.sort(D['soft'],axis=1)[:,-1]-np.sort(D['soft'],axis=1)[:,-2])>=.15)),('ambiguous',~((m.purity>=.8)&((np.sort(D['soft'],axis=1)[:,-1]-np.sort(D['soft'],axis=1)[:,-2])>=.15)))]:
      z=ix&covered;unc.append(dict(model=name,mode=mode,stratum=label,n=sum(ix),coverage=z.sum()/ix.sum(),full_error=np.mean(pred[ix]!=y[ix]),selective_error=np.mean(pred[z]!=y[z]),selective_f1=T.macro_f1(y[z],pred[z])))
   d.to_csv(out/f'{case}_{name}_oof.csv',index=False)
   if case=='clean':predictions[name]=pr
  print(regime,name,'DONE',flush=True)
  pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(unc).to_csv(out/'uncertainty.csv',index=False)
rng=np.random.default_rng(42);count=np.array([np.bincount(z,minlength=6) for z in rng.integers(0,6,(2000,6))])
def f1(cm):
 den=cm.sum(-1)+cm.sum(-2);return np.mean(np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype=float),where=den!=0),axis=-1)
def cms(p):return np.array([confusion_matrix(y[dr==g],p[dr==g],labels=[0,1,2]) for g in gs])
boot=[]
for name,pr in predictions.items():
 for mode,pred in pr.items():
  a=cms(pred);b=cms(predictions['C'][mode]);diff=f1(np.einsum('ij,jkl->ikl',count,a))-f1(np.einsum('ij,jkl->ikl',count,b))
  boot.append(dict(model=name,mode=mode,delta=f1(a.sum(0))-f1(b.sum(0)),lo=np.quantile(diff,.025),hi=np.quantile(diff,.975),clusters=6,resamples=2000))
pd.DataFrame(boot).to_csv(out/'paired_f1_ci.csv',index=False)
