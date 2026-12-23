import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import holdout as h
from src.correction_analysis import counts


def test_pairing_including_ties():
    y = np.tile([0,1], 15)
    s = pd.DataFrame({h.MAIN:np.arange(30)%4, 'ref':np.arange(30)%5})
    w = counts(np.random.default_rng(42), y, 25)
    delta = [roc_auc_score(y,s[h.MAIN],sample_weight=row) -
             roc_auc_score(y,s.ref,sample_weight=row) for row in w]
    row = h.paired(y,s,25,['ref']).iloc[0]
    np.testing.assert_allclose([row.lower95,row.upper95],np.quantile(delta,[.025,.975]))
    assert row.primary and row.repeats==25


def test_threshold_and_empty_group():
    y = np.tile([0,1], 15)
    s = pd.DataFrame(dict(degree=y, SVM=2*y-1, XGB=np.full(len(y),.4)))
    summary,native,groups = h.summarize(y,s)
    assert summary.loc['SVM','f1']==1
    assert summary.loc['XGB','tp']==15
    assert native.set_index('method').loc['XGB','tp']==0
    assert groups.auroc.isna().all()


def test_prevent_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(h,'OUT',tmp_path)
    monkeypatch.setattr(h,'PLAN',tmp_path/'protocol.json')
    monkeypatch.setattr(h,'protocol',lambda: dict(seed=42))
    h.freeze()
    key = h.verify()
    with pytest.raises(ValueError):
        h.freeze()
    (tmp_path/'started.json').touch()
    with pytest.raises(FileExistsError):
        h.run()
    assert h.verify()==key
    monkeypatch.setattr(h,'protocol',lambda: dict(seed=41))
    with pytest.raises(ValueError):
        h.verify()


@pytest.mark.skipif(not (h.OUT/'status.json').exists(),reason='requires completed run')
def test_sealed_outputs():
    status = json.loads((h.OUT/'status.json').read_text())
    if status['state']=='running':
        pytest.skip('Evaluation still running')
    assert status['state']=='completed'
    sealed = json.loads((h.OUT/'sealed.json').read_text())
    assert h.digest(h.PLAN)==status['protocol_sha256']==sealed['protocol_sha256']
    for name, key in list(sealed['files'].items())+list(status['outputs'].items()):
        assert h.digest(h.ROOT/name)==key
    pred = h.read(h.OUT/'predictions.csv')
    assert len(pred)==1982 and 'label' not in pred
    summary = pd.read_csv(h.OUT/'summary.csv',index_col='method')
    assert set(pred.columns)==set(summary.index)
    assert summary[['tp','fp','tn','fn']].sum(axis=1).eq(1982).all()
    diffs = pd.read_csv(h.OUT/'paired_auc.csv')
    assert diffs.reference.tolist()==h.REFERENCES and diffs.primary.sum()==1
    np.testing.assert_allclose(diffs.delta_auroc,summary.loc[h.MAIN,'auroc']-
                              summary.loc[diffs.reference,'auroc'].values)
    winner = status['course_winner']
    assert summary.loc[winner,'auroc']==summary.loc[h.COURSE,'auroc'].max()
    assert h.digest(h.OUT/'trained_model.pkl')==h.digest(h.OUT/'models'/f'{winner}.pkl')
