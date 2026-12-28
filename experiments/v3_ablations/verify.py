import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;out=root/'results';source=Path(sys.argv[1])
m=pd.read_csv(out/'cohort.csv'); y=m.hard.to_numpy();dr=m.driver.to_numpy()
assert len(m)==2786 and (y==1).sum()==265 and len(np.unique(dr))==6
assert not m.duplicated(['seg','end_t']).any()
for f,h in json.loads((out/'source_hashes.json').read_text()).items():assert hashlib.sha256((source/f).read_bytes()).hexdigest()==h,f
s=pd.read_csv(out/'summary.csv');folds=pd.read_csv(out/'folds.csv')
for n in s.model.unique():
 d=pd.read_csv(out/f'{n}_oof.csv')
 assert np.array_equal(d[['driver','seg','end_t','hard']],m[['driver','seg','end_t','hard']])
 p=d[['cal_normal','cal_drowsy','cal_aggressive']].to_numpy()
 assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
 for mode in ('balanced','safety','robust','strict10'):
  a=d['pred_'+mode].to_numpy(); row=s[(s.model==n)&(s['mode']==mode)].iloc[0]
  assert np.isclose(row.macro_f1,f1_score(y,a,average='macro'))
  assert np.isclose(row.drowsy_far,((a==1)&(y!=1)).sum()/(y!=1).sum())
  assert np.isclose(row.drowsy_recall,((a==1)&(y==1)).sum()/(y==1).sum())
  assert np.isclose(row.drowsy_auroc,roc_auc_score(y==1,p[:,1]))
  assert np.isclose(row.drowsy_ap,average_precision_score(y==1,p[:,1]))
  if mode!='balanced':assert (folds[(folds.model==n)&(folds['mode']==mode)].inner_far<= (.10 if mode=='strict10' else .15)+1e-12).all()
c=pd.read_csv(out/'nested_choices.csv')
for g in np.unique(dr):
 selected=folds[(folds.model=='nested_select')&(folds.driver==g)].selected.unique()
 scores=c[c.outer_driver==g];assert len(selected)==1 and selected[0]==scores.loc[scores.inner_mean_driver_ap.idxmax(),'candidate']
print('PASS: source hashes, cohort keys, probability normalization, metrics, inner FAR constraints, nested selection')
