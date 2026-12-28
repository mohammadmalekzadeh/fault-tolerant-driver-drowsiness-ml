"""Checks on completed output files (no new model training)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def verify(path):
    m=pd.read_csv(path/'cohort.csv')
    key=['driver','seg','end_t']
    assert not m.duplicated(key).any()
    assert m.groupby('seg').driver.nunique().max()==1
    assert np.array_equal(m.hard,m[['soft_n','soft_d','soft_a']].to_numpy().argmax(axis=1))
    models=[]
    for f in path.glob('*_oof.csv'):
        p=pd.read_csv(f)
        pd.testing.assert_frame_equal(p[key+['hard']],m[key+['hard']])
        for prefix in ['raw_','cal_']:
            a=p[[prefix+c for c in ('normal','drowsy','aggressive')]].to_numpy()
            assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1)
        for mode in ['balanced','safety']:
            pred=p['pred_'+mode].to_numpy();assert set(pred)<=set(range(3))
            cm=np.bincount(m.hard.to_numpy()*3+pred,minlength=9).reshape(3,3)
            name=f.name.removesuffix('_oof.csv')
            expected=json.loads((path/f'{name}_confusion.json').read_text())[mode]
            assert np.array_equal(cm,expected)
            tab=pd.read_csv(path/f'{name}_summary.csv').set_index('mode')
            assert np.isclose(tab.loc[mode,'drowsy_recall'],cm[1,1]/cm[1,:].sum())
            assert np.isclose(tab.loc[mode,'drowsy_far'],(cm[0,1]+cm[2,1])/(cm[0,:].sum()+cm[2,:].sum()))
        folds=pd.read_csv(path/f'{name}_folds.csv')
        assert len(folds)==12 and folds.groupby('mode').driver.nunique().eq(6).all()
        models.append(name)
    print(path, len(m), 'rows; validated models:', ', '.join(sorted(models)))
    assert models
if __name__=='__main__':
    import sys
    for p in sys.argv[1:]: verify(Path(p))
