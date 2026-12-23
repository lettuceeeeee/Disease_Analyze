import numpy as np
import pandas as pd
import pytest
from src.weighted import weighted_transition, propagate
from src.propagation import transition, calibrated


def test_weighted_edges():
    a,b,c = [0,0],[1,2],[700,900]
    mat = weighted_transition(4,a,b,c,1)
    np.testing.assert_allclose(mat.toarray()[:,0],[0,7/16,9/16,0])
    assert mat[3,3]==1
    np.testing.assert_allclose(weighted_transition(4,a,b,c,0).toarray(),
                               transition(4,a,b)[0].toarray())
    with pytest.raises(ValueError):
        weighted_transition(4,a,b,[690,999],1)


def test_calibration_agrees():
    graph = weighted_transition(5,[0,1,2],[1,2,3],[700,800,900],3)
    fit = pd.DataFrame({'node':[0,1],'label':[1,0]})
    q = np.array([2,3,4])
    groups = np.zeros(2)
    raw,corr,usable,_,_ = propagate(graph,fit,q,groups,.5,137,0,40)
    ref,mask,_ = calibrated(graph,fit.node.values,fit.label.values,q,groups,raw,
                            np.random.default_rng([137,0,1]),40)
    np.testing.assert_array_equal(ref,corr)
    np.testing.assert_array_equal(mask,usable)
    assert not usable[-1]
    with pytest.raises(ValueError):
        propagate(graph,fit,np.array([1]),groups,.7,137,0,10)
