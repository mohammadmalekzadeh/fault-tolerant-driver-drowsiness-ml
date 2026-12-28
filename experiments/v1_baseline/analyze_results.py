"""Descriptive driver/segment metrics from OOF predictions; no model selection on test."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def describe(folder):
    rows=[]; fold_tables={}
    for f in sorted(folder.glob('*_oof.csv')):
        name=f.name.removesuffix('_oof.csv')
        p=pd.read_csv(f); fold_tables[name]=pd.read_csv(folder/f'{name}_folds.csv')
        for mode in ('balanced','safety'):
            eligible=[]; false_events=0; hours=0.
            for _,g in p.groupby('seg',sort=False):
                g=g.sort_values('end_t'); z=g.hard.to_numpy()==1
                score=g.cal_drowsy.to_numpy(); alarm=g['pred_'+mode].to_numpy()==1
                if z.sum()>=10 and (~z).sum()>=10:
                    eligible.append((roc_auc_score(z,score),int(z.sum())))
                # Count alarm episodes where fewer than half windows have weak drowsy labels.
                starts=np.flatnonzero(np.diff(np.r_[False,alarm].astype(int))==1)
                ends=np.flatnonzero(np.diff(np.r_[alarm,False].astype(int))==-1)+1
                false_events+=sum(z[a:b].mean()<.5 for a,b in zip(starts,ends))
                hours+=(g.end_t.iloc[-1]-g.end_t.iloc[0]+10)/3600
            auc=np.average([x[0] for x in eligible],weights=[x[1] for x in eligible]) if eligible else np.nan
            f0=fold_tables[name]; f0=f0[f0['mode']==mode]
            rows.append(dict(model=name,mode=mode,within_segment_auroc=auc,eligible_segments=len(eligible),
                false_episodes=false_events,monitored_hours=hours,false_episodes_per_hour=false_events/hours,
                mean_driver_macro_f1=f0.macro_f1.mean(),mean_driver_recall=f0.drowsy_recall.mean(),
                worst_driver_auroc=f0.drowsy_auroc.min(),worst_driver_recall=f0.drowsy_recall.min()))
    pd.DataFrame(rows).to_csv(folder/'event_driver_metrics.csv',index=False)
    pairs=[]
    if 'FULL' in fold_tables:
        base=fold_tables['FULL'].query('mode=="balanced"').set_index('driver')
        for name,f in fold_tables.items():
            if name=='FULL': continue
            other=f.query('mode=="balanced"').set_index('driver')
            for metric in ('macro_f1','drowsy_recall','drowsy_ap'):
                delta=(other[metric]-base[metric]).to_numpy()
                # Exact two-sided sign-flip diagnostic under symmetry; 6 drivers only,
                # exploratory, no correction for multiplicity or cross-fold dependence.
                null=np.array([(delta*np.array(sign)).mean() for sign in product([-1,1],repeat=len(delta))])
                pairs.append(dict(model=name,metric=metric,mean_driver_delta=delta.mean(),
                                  positive_drivers=int((delta>0).sum()),p_exploratory=(np.abs(null)>=abs(delta.mean())-1e-12).mean()))
        pd.DataFrame(pairs).to_csv(folder/'paired_driver_exploratory.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);describe(a.parse_args().folder)
