import json
import pickle
import numpy as np
import pandas as pd
import pytest

from src import final_model as fm


def test_paired_identical():
    y = np.tile([0,1],30)
    data = pd.DataFrame({m:y for m in [fm.NAME,*fm.REFS]})
    pairs = fm.differences(y,data,20)
    assert (pairs[['delta_auroc','lower95','upper95']]==0).all().all()


@pytest.mark.skipif(not (fm.OUT/'summary.csv').exists(),reason='local final run required')
def test_final_export():
    status = json.loads((fm.OUT/'status.json').read_text())
    assert status['state']=='completed'
    for name,key in status['outputs'].items():
        assert fm.digest(fm.ROOT/name)==key
    with fm.FILE.open('rb') as f:
        model = pickle.load(f)
    s = fm.read(fm.OUT/'predictions.csv')
    assert len(model['reference_ids'])==2312 and len(s)==1982
    assert len(model['models'])==20
    reordered = fm.predict(model,s.index[::-1])
    np.testing.assert_allclose(reordered.loc[s.index],s[fm.NAME],rtol=0,atol=1e-12)
    for invalid in [model['train_ids'][:1], [s.index[0]]*2, ['unknown']]:
        with pytest.raises(ValueError):
            fm.predict(model,invalid)
    stats = pd.read_csv(fm.OUT/'summary.csv',index_col='method')
    paired = pd.read_csv(fm.OUT/'paired_auc.csv')
    assert paired.repeats.eq(5000).all()
    np.testing.assert_allclose(paired.delta_auroc,
                               stats.loc[fm.NAME,'auroc']-stats.loc[paired.reference,'auroc'])
