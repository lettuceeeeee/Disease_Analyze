import json
import numpy as np
import pandas as pd
import pytest

from src.recovery import OUTPUT, candidate_set, recovery
from src.features.fusion import SPLITS, read
from src.robustness import resample
from src.expression_sensitivity import expression


def test_candidate_exclusions():
    ids = pd.Index(list('abcdef'))
    assert candidate_set(ids,ids[:2],ids[2:3],ids[3:4],ids[4:]).tolist()==list('cef')
    for bad in ['def','aef','efc','e']:
        with pytest.raises(ValueError):
            candidate_set(ids,ids[:2],ids[2:3],ids[3:4],pd.Index(list(bad)))


def test_tied_ranks():
    stats = recovery([1]*10+[0]*190,np.ones(200))
    assert stats['hits20']==pytest.approx(1)
    assert stats['recall100']==pytest.approx(.5)
    assert stats['enrichment20']==pytest.approx(1)


def test_replacement_controls():
    ids = pd.Index(list('abcdefghi'))
    fit = pd.DataFrame({'node':[0,1,2,3],'label':[1,0,1,0]},index=ids[:4])
    out = resample(fit,ids[4:7],ids.difference(ids[[0,2]]),ids,123,1)
    assert out.index[::2].tolist()==['a','c']
    assert out.index.intersection(ids[4:7]).empty
    assert out.index.is_unique and out.label.sum()==2


def test_expression_pairing():
    de = pd.DataFrame(dict(log2FC=[-2],p_value=[.01],fdr=[.08],
                           adjusted_log2FC=[1],adjusted_p=[.001],adjusted_fdr=[.04]))
    assert expression(de,'absolute').iloc[0].tolist()==[2,2]
    assert expression(de,'age_sex').iloc[0].tolist()==[1,3]
    assert expression(de,'fdr_mask').iloc[0].tolist()==[0,0]


@pytest.mark.skipif(not (OUTPUT/'summary.csv').exists(),reason='local outputs required')
def test_recovery_exports():
    assert json.loads((OUTPUT/'status.json').read_text())['state']=='completed'
    cv = read(SPLITS/'cv_go.csv')
    outer = pd.read_csv(SPLITS/'outer_go.csv',usecols=['entrez'],dtype=str)
    metrics = pd.read_csv(OUTPUT/'fold_metrics.csv')
    for k in range(5):
        data = read(OUTPUT/f'candidates_{k}.csv')
        held = cv[cv.valid_fold==k]
        pos = held.index[held.label==1]
        assert set(data.index.intersection(outer.entrez))==set(held.index)
        assert set(data.index[data.source=='hidden_positive'])==set(pos)
        assert len(data)==12393+len(held)
        for _,row in metrics[metrics.fold==k].iterrows():
            # 用最小及最大名次重新核算跨越第 20 名的并列命中。
            values = data[row.method]
            left = values.rank(method='min',ascending=False).loc[pos]
            right = values.rank(method='max',ascending=False).loc[pos]
            expected = ((21-left)/(right-left+1)).clip(0,1).sum()
            assert expected==pytest.approx(row.hits20)
