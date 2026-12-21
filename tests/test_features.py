import numpy as np
import pandas as pd
import pytest

from src.features.fusion import (aligned, read, compare, cv_fold, BASE, MODEL,
                                 OUT, TABLES, SPLITS)


def test_align():
    df = pd.DataFrame({'x':[1,2]}, index=['1','2'])
    assert aligned(df,df.index[::-1]).x.tolist() == [2,1]
    with pytest.raises(ValueError):
        aligned(df, pd.Index(['1','3']))
    with pytest.raises(ValueError):
        aligned(df, pd.Index(['1','1']))


def test_ties():
    x = pd.DataFrame({'a':[2,1,1,0], 'b':[0,0,0,0]})
    result = compare(x,pd.Series([1,1,0,0]))
    np.testing.assert_allclose(result.cliffs_delta,[.75,0.])
    assert result.q_bh['b'] == 1


@pytest.mark.skipif(not (OUT/'features.csv').exists(), reason='local outputs required')
def test_files():
    base, data = read(OUT/'base_features.csv'), read(OUT/'features.csv')
    outer, cv = read(SPLITS/'outer_go.csv'), read(SPLITS/'cv_go.csv')
    assert len(base)==18999 and len(data)==6606
    assert data.columns.tolist()==MODEL+['label']
    pd.testing.assert_frame_equal(data[BASE],base.loc[data.index])
    pd.testing.assert_frame_equal(data[['go_similarity','label']],outer[['go_similarity','label']])
    for k in range(5):
        fit,y,val,v = cv_fold(base.iloc[::-1],cv,k)
        assert list(fit)==list(val)==MODEL
        assert set(fit.index)|set(val.index)==set(outer.index[outer.split=='train'])
        assert set(val.index)==set(cv.index[cv.valid_fold==k])
        for x,t in [(fit,y),(val,v)]:
            pd.testing.assert_frame_equal(x[BASE],base.loc[x.index])
            pd.testing.assert_series_equal(t,data.loc[x.index,'label'])
            np.testing.assert_allclose(x.go_similarity,cv.loc[x.index,f'go_fold_{k}'])
    summary = pd.read_csv(TABLES/'feature_statistics.csv',index_col=0)
    np.testing.assert_allclose(summary['mean'],data.loc[cv.index,MODEL].mean())
    assert summary['count'].eq(4624).all()
    assert pd.read_csv(TABLES/'feature_missingness.csv').missing.eq(0).all()
