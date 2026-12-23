import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.ablation import SETS, subset, OUT
from src.correction_analysis import counts, bootstrap_auc, top_weights, OUTPUT
from src.features.fusion import MODEL
from src.propagation_cv import RESULTS


def test_weighted_auc_ties():
    y = np.array([1,1,1,0,0,0])
    scores = np.array([1,2,3,1,2,1])
    w = counts(np.random.default_rng(7),y,12)
    expected = [roc_auc_score(y,scores,sample_weight=row) for row in w]
    np.testing.assert_allclose(bootstrap_auc(y,scores,w),expected)
    np.testing.assert_allclose(top_weights(scores,2),[0,.5,1,0,.5,0])


def test_subsets():
    x = pd.DataFrame([range(7)],columns=MODEL)
    v = x+1
    assert len(SETS)==7
    for group in SETS:
        (a,_,b,_), = subset(([(x,None,v,None)],),group)[0]
        assert len(a.columns)==4*('N' in group)+2*('E' in group)+('G' in group)
        assert ('go_similarity' in b.columns)==('G' in group)
        pd.testing.assert_frame_equal(b,a+1)


@pytest.mark.skipif(not (OUTPUT/'partial.csv').exists(),reason='local data required')
def test_partial_endpoints():
    original = pd.read_csv(RESULTS/'full/summary.csv').set_index('method')
    table = pd.read_csv(OUTPUT/'partial.csv')
    assert len(table)==36
    for _,row in table[table.weight.isin([0,1])].iterrows():
        name = 'RWR' if row.weight==0 else row.variant
        if row.carrier!='RWR':
            name = row.carrier+'_'+name
        np.testing.assert_allclose(row.auroc, original.loc[name,'auroc'])


@pytest.mark.skipif(not (OUT/'fixed/summary.csv').exists(),reason='local data required')
def test_ablation_outputs():
    from src.features.fusion import SPLITS
    import json
    cv = pd.read_csv(SPLITS/'cv_go.csv').set_index('entrez')
    for mode in ['fixed','retuned']:
        folder = OUT/mode
        if not (folder/'status.json').exists() or json.loads((folder/'status.json').read_text())['state']!='completed':
            continue
        df = pd.read_csv(folder/'oof.csv')
        groups = df.groupby(['model','features'])
        assert len(groups)==14
        report = pd.read_csv(folder/'summary.csv').set_index(['model','features'])
        for key,rows in groups:
            aligned = rows.set_index('entrez').loc[cv.index]
            assert aligned.label.equals(cv.label) and aligned.fold.equals(cv.valid_fold)
            aucs = [roc_auc_score(g.label,g.score) for _,g in rows.groupby('fold')]
            assert report.loc[key,'auroc']==pytest.approx(np.mean(aucs))
