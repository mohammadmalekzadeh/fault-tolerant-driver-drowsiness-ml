"""Known synthetic channel-loss masks; clean nested fold calibration frozen.
No claim of real fault detection; this evaluates only robustness conditional on a correct mask.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from run_experiments import datasets,metrics
from temporal import fit_predict

def main():
    a=argparse.ArgumentParser();a.add_argument('--source',required=True,type=Path);a.add_argument('--results',required=True,type=Path);a.add_argument('--model',choices=['TCN','HYBRID','RA'],required=True);a.add_argument('--epochs',type=int,default=12);a=a.parse_args()
    m,X,seq,T=datasets(a.source.resolve(),'common60'); cols=[c for c in X.columns if c not in T.LEVEL_DROP]
    X=X[cols].to_numpy(float);y=m.hard.to_numpy();dr=m.driver.to_numpy();seg=m.seg.to_numpy();soft=m[['soft_n','soft_d','soft_a']].to_numpy()
    clean=pd.read_csv(a.results/f'{a.model}_oof.csv'); fold=pd.read_csv(a.results/f'{a.model}_folds.csv').query('mode=="balanced"').set_index('driver')
    assert np.array_equal(clean.hard,y) and np.array_equal(clean.seg,seg) and np.allclose(clean.end_t,m.end_t)
    predictions={n:np.full((len(y),3),np.nan) for n in ('noSpeed','noX','noY','noZ','noXY')}
    decisions={n:np.full(len(y),-1) for n in predictions}
    for g in np.unique(dr):
        tr=dr!=g;te=~tr
        p,faults=fit_predict(a.model,seq,X,soft,y,tr,te,cols,T,epochs=a.epochs,return_faults=True)
        assert np.allclose(p,clean.loc[te,['raw_normal','raw_drowsy','raw_aggressive']].to_numpy(),atol=2e-6),'clean replay mismatch'
        r=fold.loc[g];c=np.array([r.temperature,r.bias_d,r.bias_a]);b=np.array([0,r.offset_d,r.offset_a])
        for n,v in faults.items():
            predictions[n][te]=T.apply_cal(T.ema(v,seg[te],r.alpha),c)
            decisions[n][te]=T.apply_off(predictions[n][te],b)
        print(a.model,'fault fold',g,flush=True)
    rows=[]
    for n,p in predictions.items():
        rows.append(dict(model=a.model,fault=n,**metrics(y,p,decisions[n],T),worst_driver_recall=min(T.rec_far(y[dr==g],decisions[n][dr==g])[0] for g in np.unique(dr))))
    pd.DataFrame(rows).to_csv(a.results/f'{a.model}_synthetic_faults.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':main()
