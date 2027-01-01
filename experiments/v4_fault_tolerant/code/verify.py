import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;out=root/'results';source=Path(sys.argv[1])
m=pd.read_csv(out/'cohort.csv');y=m.hard.to_numpy();dr=m.driver.to_numpy()
assert len(m)==2786 and (y==1).sum()==265 and len(np.unique(dr))==6
assert not m.duplicated(['seg','end_t']).any()
for f,h in json.loads((out/'source_hashes.json').read_text()).items():assert hashlib.sha256((source/f).read_bytes()).hexdigest()==h,f
s=pd.read_csv(out/'summary.csv');assert len(s)==82
for _,r in s.iterrows():
 d=pd.read_csv(out/f'{r.scenario}_{r.model}_oof.csv');assert np.array_equal(d[['driver','seg','end_t','hard']],m[['driver','seg','end_t','hard']])
 p=d[['cal_normal','cal_drowsy','cal_aggressive']].to_numpy();assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
 a=d['pred_'+r['mode']].to_numpy()
 assert np.isclose(r.macro_f1,f1_score(y,a,average='macro'))
 assert np.isclose(r.drowsy_far,((a==1)&(y!=1)).sum()/(y!=1).sum())
 assert np.isclose(r.drowsy_recall,((a==1)&(y==1)).sum()/(y==1).sum())
 assert np.isclose(r.drowsy_auroc,roc_auc_score(y==1,p[:,1]))
 assert np.isclose(r.drowsy_ap,average_precision_score(y==1,p[:,1]))
b=np.load(root/'baseline_v2/rel_group_pred.npz'); c=np.load(out/'C_clean_clean_hard_pred.npz')
for k in b.files:assert np.allclose(b[k],c[k],atol=1e-8,rtol=0,equal_nan=True)
for path in out.glob('*_pred.npz'):
 d=np.load(path);assert np.isfinite(d['raw']).all() and np.allclose(d['raw'].sum(1),1)
 for i,g in enumerate(np.unique(dr)):
  assert np.isnan(d['inner'][i,dr==g]).all() and np.isfinite(d['inner'][i,dr!=g]).all()
print('PASS: original source hashes, fixed cohort, 82 metric rows independently recomputed, baseline raw match, inner fold masks')
