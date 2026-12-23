import numpy as np
import pandas as pd
import pytest

from src.adaptive import (bootstrap_indices, channels, learn, apply_weights, inner_splits,
                          predict, METHODS)
from src.propagation import percentile


def test_strict_negative_bootstrap():
    y = np.tile([0,1],25)
    idx = bootstrap_indices(y,np.random.default_rng(23))
    np.testing.assert_array_equal(y[idx],y)
    np.testing.assert_array_equal(idx[y==1],np.flatnonzero(y==1))
    assert len(set(idx[y==0]))<25
    with pytest.raises(ValueError):
        bootstrap_indices(np.zeros(7),np.random.default_rng(42))


def test_inner_validation():
    fit = pd.DataFrame({'label':np.tile([0,1],32)})
    hidden = []
    for a,b in inner_splits(fit,137,1):
        assert not set(a).intersection(b)
        hidden.extend(b)
    assert sorted(hidden)==list(range(len(fit)))


def test_positive_slopes_and_isolates():
    rng = np.random.default_rng(32)
    group = np.tile(np.arange(3),100)
    z = rng.normal(size=(300,4))
    y = (z[:,0]-z[:,2]>0).astype(int)
    w = learn(z,group,y,3)
    assert np.all(w[:,1:]>=0)
    assert np.all(w[:,1]>w[:,3])
    assert np.all(apply_weights(z+[1,0,0,0],group,w)>=apply_weights(z,group,w))
    frame = pd.DataFrame(dict(single=[.1,.2,.6],bag=[.2,.1,.3],raw=[0,0,.001],
                              corr=[.5,.5,.7],usable=[False,False,True],
                              degree=[0,0,21],neighbors=[0,0,7]))
    values,b = channels(frame)
    assert np.isfinite(values).all()
    assert (values[:2,1:]==0).all()
    s = predict(frame,{'global':w[:1,:4],'adaptive':w[:,:4],'adaptive_local':w})
    assert set(s)==set(METHODS)
    assert s['adaptive_local'][0]>s['adaptive_local'][1]
    np.testing.assert_allclose(s['bag_fixed'][:2],percentile(frame.bag)[:2])
