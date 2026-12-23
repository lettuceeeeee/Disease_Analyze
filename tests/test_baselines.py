import numpy as np
import pandas as pd
import pytest
from src.baselines import metrics, DEST, INPUTS, DIAGNOSTICS, GRIDS


def test_boundary_tie():
    s = metrics([1,0,1,0],[3,2,2,1],k=2)
    assert s['hits20']==1.5
    assert s['auroc']==.875
    assert metrics([1,0,1,0],[1]*4,k=2)['ap']==.5


@pytest.mark.skipif(not (DEST/'initial/summary.csv').exists(), reason='local runs only')
def test_oof():
    cv = pd.read_csv(INPUTS[1]).set_index('entrez')
    for run in ('initial','tuned'):
        folder = DEST/run
        if run=='tuned' and not (folder/'oof.csv').exists():
            continue
        rows = pd.read_csv(folder/'oof.csv')
        summary = pd.read_csv(folder/'summary.csv').set_index('model')
        assert set(rows.model)==set(GRIDS).union(DIAGNOSTICS if run=='initial' else [])
        for name,group in rows.groupby('model'):
            preds = group.set_index('entrez')
            assert preds.index.is_unique and set(preds.index)==set(cv.index)
            preds = preds.loc[cv.index]
            assert preds.label.equals(cv.label) and preds.fold.equals(cv.valid_fold)
            aucs = []
            for _,g in preds.groupby('fold'):
                ranks = g.score.rank()
                n = g.label.sum()
                aucs.append((ranks[g.label.eq(1)].sum()-n*(n+1)/2)/(n*(len(g)-n)))
            assert np.mean(aucs)==pytest.approx(summary.loc[name,'auroc'])
