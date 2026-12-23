import numpy as np
import pytest
from src.round4 import transform, selection_sets, select, GRID, DEFAULT
from src.adaptive import learn


def test_neighbor_gate():
    z = np.ones((4,4))
    degree = np.array([0,1,15,16])
    values,band = transform(z,degree,(16,2,'high'))
    np.testing.assert_array_equal(values[:,3],[0,0,0,1])
    np.testing.assert_array_equal(band,[0,1,1,2])
    assert z.min()==1
    assert transform(z,degree,(16,10,'off'))[0].shape==(4,3)


def test_nested_selection():
    rng = np.random.default_rng(25)
    folds = np.arange(160).reshape(4,40)
    y = np.tile([0,1],80)
    x = rng.normal(size=(160,4))
    degree = rng.integers(0,50,len(y))
    double = {(a,b):x[folds[b]]+a for a in range(4) for b in range(4) if a!=b}
    parts = selection_sets(folds,x,double,degree,y)
    for j,(z,d,target,v,vd,vy) in enumerate(parts):
        np.testing.assert_allclose(z,np.delete(x,folds[j],axis=0)+j)
        np.testing.assert_array_equal(v,x[folds[j]])
    config,table = select(parts)
    assert config in GRID and len(table)==27 and table.chosen.sum()==1
    assert table.loc[table.chosen,'auroc'].iloc[0]==table.auroc.max()
    with pytest.raises(ValueError):
        selection_sets([folds[0],folds[0],*folds[2:]],x,double,degree,y)


def test_default_reproduces_previous():
    z = np.random.default_rng(33).normal(size=(90,4))
    band = np.arange(90)%3
    y = np.arange(90)%2
    np.testing.assert_array_equal(learn(z,band,y,3),learn(z,band,y,3,shrink=DEFAULT[1]))


def test_completed_run():
    import json
    import pandas as pd
    from src.round4 import OUT, PRIOR, FIELDS
    status = OUT/'status.json'
    if not status.exists() or json.loads(status.read_text())['state']!='completed':
        pytest.skip('requires completed local round 4')
    grid = pd.read_csv(OUT/'search.csv')
    assert len(grid)==405
    for _,part in grid.groupby(['seed','fold']):
        assert len(part)==27 and part.chosen.sum()==1
        top = part.sort_values(['auroc','auprc','ap'],ascending=False).iloc[0]
        assert top.chosen
    df = pd.read_csv(OUT/'fold_metrics.csv')
    assert len(df)==210
    keys = ['scope','seed','fold']
    base = pd.read_csv(PRIOR/'fold_metrics.csv').query("method=='adaptive_local'")
    actual = df.query("method=='v7'")
    pd.testing.assert_frame_equal(actual.set_index(keys)[FIELDS].sort_index(),
                                  base.set_index(keys)[FIELDS].sort_index(),atol=1e-11,rtol=0)
    pd.testing.assert_frame_equal(df.groupby(['scope','method'])[FIELDS].mean(),
                                  pd.read_csv(OUT/'summary.csv',index_col=[0,1]),atol=1e-12,rtol=0)
