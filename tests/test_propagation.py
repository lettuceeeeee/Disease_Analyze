import json
import numpy as np
import pandas as pd
import pytest
from src.propagation import transition, walk, strata, seed_batches, calibrated, fuse
from src.propagation_cv import RESULTS, SPLITS, run_fold


@pytest.mark.parametrize("r", [.3,.5,.7])
def test_walk_matches_linear_system(r):
    # 不等度链、无种子分量、孤点，第二列只在孤点上重启。
    mat,d = transition(6,[0,1,3],[1,2,4])
    np.testing.assert_array_equal(d,[1,2,1,1,1,0])
    seeds = np.eye(6)[:,[0,5]]
    p,_,err = walk(mat,seeds,r)
    t = np.array([[0,.5,0],[1,0,1],[0,.5,0]])
    exact = np.linalg.solve(np.eye(3)-(1-r)*t, r*seeds[:3])
    np.testing.assert_allclose(p[:3],exact,atol=3e-10)
    np.testing.assert_array_equal(p[3:],seeds[3:])
    assert err < 1e-10
    with pytest.raises(RuntimeError):
        walk(mat,seeds,max_iter=1)


def test_matching_and_exclusion():
    d = np.array([0,1,4,5,15,16,63,64,500])
    assert strata(d).tolist()==[0,1,1,2,2,3,3,4,4]
    groups = strata(d,d)
    y = np.array([1,0,1,1,0,0,0,1,1])
    train = np.arange(len(d))+1
    batches = list(seed_batches(11,train,y,groups,np.random.default_rng(5),35))
    all_seeds = np.column_stack(batches)
    assert all_seeds.shape==(11,35) and not all_seeds[[0,10]].any()
    for group in np.unique(groups):
        mask = groups==group
        assert (all_seeds[train[mask]].sum(axis=0)==y[mask].sum()).all()
    assert len(np.unique(all_seeds,axis=1))>1


def test_unreachable_and_ties():
    mat,_ = transition(4,[0,1],[2,2])
    train = np.array([0,1])
    fit = np.array([1,0])
    q = np.array([2,3])
    actual = walk(mat,np.eye(4)[:,[0]])[0][q,0]
    res,usable,_ = calibrated(mat,train,fit,q,np.array([0,0]),actual,np.random.default_rng(3),8)
    np.testing.assert_allclose(res,[.5,.5])
    assert usable.tolist()==[True,False]
    np.testing.assert_allclose(fuse([1,2],res,usable),[.375,.75])
    with pytest.raises(ValueError):
        calibrated(mat,train,fit,train,np.array([0,0]),actual,np.random.default_rng(3),8)


def test_only_fold_training_seeds():
    mat,d = transition(6,[0,1,2,3,4],[1,2,3,4,5])
    fit = pd.DataFrame({'node':[0,1,3,4],'label':[1,0,1,0]})
    q = np.array([2,5])
    scores,_,_ = run_fold(mat,d,d,fit,q,0,42,10)
    expected = walk(mat,np.array([[1,0,0,1,0,0]]).T)[0]
    np.testing.assert_allclose(scores['RWR'],expected[q,0])
    with pytest.raises(ValueError):
        run_fold(mat,d,d,fit,np.array([0,2]),0,42,10)


@pytest.mark.parametrize("mode", ["pilot","full"])
def test_saved_predictions(mode):
    folder = RESULTS/mode
    path = folder/'status.json'
    if not path.exists() or json.loads(path.read_text())['state']!='completed':
        pytest.skip("local experiment not yet complete")
    df = pd.read_csv(folder/'oof.csv').set_index('entrez')
    cv = pd.read_csv(SPLITS/'cv_go.csv').set_index('entrez')
    assert df.index.is_unique and set(df.index)==set(cv.index)
    pd.testing.assert_frame_equal(df.loc[cv.index,['valid_fold','label']],cv[['valid_fold','label']])
    for _,rows in df.groupby('valid_fold'):
        for mode in ['RWR','degree_corrected','joint_corrected']:
            assert rows[mode].between(0,1).all()
            assert not rows.loc[rows.degree==0,'usable_'+mode].any()
            for name in ['LR','XGB']:
                expected = fuse(rows[name],rows[mode],rows['usable_'+mode])
                np.testing.assert_allclose(rows[name+'_'+mode],expected)
