from prepare import resolve
from prepare import probe_id
from expression_qc import differential, AD
import pandas as pd
import numpy as np


def test_mapping_priority():
    assert resolve('A', {'A': {'1'}}, {'A': {'2'}}) == ('1', 'official')
    assert resolve('B', {}, {'B': {'2'}}) == ('2', 'alias')
    assert resolve('C', {}, {'C': {'1','2'}}) == (None, 'ambiguous')
    assert resolve('D', {}, {}) == (None, 'missing')


def test_probe_history():
    history = {'1':'2','2':'3','4':'-','5':'5'}
    assert probe_id('1',{'3'},history) == ('3','merged')
    assert probe_id('4',{'3'},history) == (None,'withdrawn')
    assert probe_id('5',{'3'},history) == (None,'unresolved')


def test_scale_and_adjustment():
    s = pd.DataFrame({'disease status':[AD]*6+['non-demented']*6,
                      'age_years':[60,65,70,72,76,80]*2,
                      'gender':['male','female']*6})
    noise = np.array([0,.01,-.03,.02,.03,-.03]*2)
    values = np.where(s['disease status']==AD,np.log10(2),0)+noise
    y = pd.DataFrame([values,-values])
    de = differential(y,s)
    np.testing.assert_allclose(de.log2FC,[1,-1])
    np.testing.assert_allclose(de.adjusted_log2FC,[1,-1])
    y.iloc[0,0] = np.nan
    assert differential(y,s).AD_n.tolist() == [5,6]
