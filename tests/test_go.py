import numpy as np
import pandas as pd
import pytest
from src.dataset import split, SPLITS, FEATURES, DATA
from src.features.go_similarity import incidence, similarity, fold_scores


def test_self_empty_and_order():
    ids = pd.Index(['1','2','3','4'])
    pairs = pd.DataFrame({'entrez':['1','1','2','2','4','4'],
                          'go_id':['a','b','b','b','a','b']})
    m,_ = incidence(ids,pairs)
    np.testing.assert_allclose(similarity(m,[0,1,2,3],[0,1,2],batch=1),[.25,.25,0,.5])
    np.testing.assert_allclose(similarity(m,[3,1],[2,1,0]),[.5,.25])
    with pytest.raises(ValueError):
        similarity(m, [0], [0,0])


def test_split():
    u = pd.DataFrame({'entrez':range(100),'positive':np.arange(100)<40,
                      'negative_pool':np.arange(100)>=40})
    train,test,fold = split(u,42,.3,5)
    assert not set(train.index)&set(test.index)
    assert train.sum()==28 and test.sum()==12
    for x,y in zip((train,test,fold),split(u,42,.3,5)):
        pd.testing.assert_series_equal(x,y)


def test_held_out_labels():
    m,_ = incidence(pd.Index(range(6)),pd.DataFrame({'entrez':range(6),'go_id':list('ababaa')}))
    y = pd.Series([1,1,0,0,1,0])
    a = fold_scores(m,y.iloc[:4],range(6))
    y.iloc[4:] = [0,1]
    np.testing.assert_array_equal(a,fold_scores(m,y.iloc[:4],range(6)))


@pytest.mark.skipif(not (SPLITS/'cv_go.csv').exists(), reason='requires local dataset')
def test_export_against_sets():
    outer = pd.read_csv(SPLITS/'outer_go.csv').set_index('entrez')
    cv = pd.read_csv(SPLITS/'cv_go.csv').set_index('entrez')
    assert outer.index.is_unique and cv.index.is_unique
    assert set(cv.index)==set(outer[outer.split=='train'].index)
    pd.testing.assert_series_equal(cv.label,outer.loc[cv.index,'label'])
    terms = pd.read_csv(DATA/'gene_go_bp.csv').groupby('entrez').go_id.agg(set).to_dict()
    for k in [None,0,1,2,3,4]:
        fit = cv if k is None else cv[cv.valid_fold!=k]
        held = outer[outer.split=='test'] if k is None else cv[cv.valid_fold==k]
        refs = set(fit[fit.label==1].index)
        scores = outer.go_similarity if k is None else cv[f'go_fold_{k}']
        assert not refs.intersection(held.index)
        for gene in list(sorted(refs)[:10])+list(held.index[:10]):
            a = terms.get(gene,set())
            others = refs-{gene}
            expected = sum(len(a & terms.get(b,set()))/max(1,len(a | terms.get(b,set())))
                           for b in others)/len(others)
            assert scores[gene] == pytest.approx(expected, abs=1e-12)
