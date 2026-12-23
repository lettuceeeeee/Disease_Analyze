"""V7 最终拟合与原测试集补充评价。所有输出独立保存。"""
import json
import logging
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import holdout
from .adaptive import (channels, components, apply_weights, inner_splits, learn,
                       weighted_transition, GROUPS, CHANNELS)
from .baselines import write_status
from .correction_analysis import counts, bootstrap_auc
from .features.fusion import ROOT, DATA, MODEL, read, check
from .features.network import digest, write_json
from .recovery import features, prepare

OUT = ROOT/'results/final_v7'
BAGS = 20
SEED = 42
NAME = 'V7_bags20'
REFS = ['XGB_partial_joint', 'XGB_RWR', 'XGB']
FILE = OUT/'trained_model.pkl'


def design():
    """在训练前校验首次测试与上游输入，登记固定参数。"""
    key = holdout.verify()
    prior = json.loads((holdout.OUT/'status.json').read_text())
    check(prior['state']=='completed' and key==prior['protocol_sha256'],'Original run changed')
    for path, value in prior['outputs'].items():
        check(digest(ROOT/path)==value, 'Changed original output')
    modules = [ROOT/'src'/f'{s}.py' for s in ['final_model','adaptive','weighted','refine']]
    return dict(original_protocol=key, source=holdout.hashes(modules),
                prior_outputs=prior['outputs'], model=NAME, features=MODEL,
                xgb=holdout.PARAMS['XGB'], seed=SEED, bags=BAGS, inner_folds=4,
                weight_power=1, restart=.5, degree_exponent=.5, permutations=200,
                degree_threshold=16, shrink=10, channels=CHANNELS, groups=GROUPS,
                bootstrap=5000, references=REFS, metric='AUROC difference',
                note='Supplementary evaluation on the previously used holdout. No retuning.')


def fit_model(data, spec):
    _,_,_,cv,seed,base,matrix,test,_,_,params = data
    check(seed==SEED and params['XGB']==spec['xgb'] and len(cv)==4624
          and cv.label.sum()==2312 and cv.index.intersection(test).empty,'Bad development set')
    fit = cv[['node','label']]
    edges = pd.read_csv(DATA/'ppi_edges.csv',dtype={'a':str,'b':str})
    graph = weighted_transition(len(base),base.index.get_indexer(edges.a),
                                base.index.get_indexer(edges.b),edges.score,1)
    z = np.full((len(fit),4),np.nan)
    band = np.full(len(fit),-1)
    audits = []
    # 外层编号 5 专用于最终训练，内层分数逐折变换，权重仅从折外预测学习。
    for j,(a,b) in enumerate(inner_splits(fit,SEED,5)):
        check(np.isnan(z[b]).all(),'Repeated validation rows')
        part,info = components(data,graph,fit.iloc[a],fit.index[b],SEED,30+j,extra_bags=(BAGS,))
        z[b],band[b] = channels(part.assign(bag=part.bag_20))
        audits.append(info)
        logging.info('Inner fold %s complete',j)
    check(np.isfinite(z).all() and min(band)>=0,'Incomplete cross fitting')
    weights = learn(z,band,fit.label.values,3,shrink=10)
    pd.DataFrame(weights,index=GROUPS,columns=['intercept',*CHANNELS]).to_csv(
        OUT/'coefficients.csv',index_label='group')
    # 保存固定网络内所有未拟合节点的原始通道。按本次候选集重算百分位。
    ids = base.index.difference(fit.index,sort=False)
    models = []
    table,info = components(data,graph,fit,ids,SEED,5,extra_bags=(BAGS,),fitted_bags=models)
    audits.append(info)
    check(len(models)==BAGS and max(a['delta'] for a in audits)<1e-10,'Incomplete fit')
    pd.DataFrame(audits).to_csv(OUT/'diagnostics.csv',index=False)
    _,x = features(base,matrix,fit,ids)
    bundle = dict(spec=spec,models=models,weights=weights,features=x,
                  network=table[['raw','corr','usable','degree','neighbors']],
                  train_ids=fit.index,reference_ids=fit.index[fit.label==1])
    block = table.loc[test]
    expected = apply_weights(*channels(block.assign(bag=block.bag_20)),weights)
    return bundle,expected


def predict(bundle, ids):
    """给同一候选集一起打分。仅支持固定图中未参与拟合的 Entrez ID。"""
    ids = pd.Index(ids,dtype=str)
    check(len(ids)>0 and ids.is_unique and ids.isin(bundle['network'].index).all()
          and ids.intersection(bundle['train_ids']).empty,'Unknown, duplicate or training IDs')
    x = bundle['features'].loc[ids,MODEL]
    check(len(bundle['models'])==BAGS,'Missing learners')
    bag = np.mean([m.predict_proba(x)[:,1] for m in bundle['models']],axis=0,dtype=float)
    z,band = channels(bundle['network'].loc[ids].assign(bag=bag))
    s = apply_weights(z,band,bundle['weights'])
    check(np.isfinite(s).all(),'Invalid ranking')
    return pd.Series(s,index=ids,name=NAME)


def differences(y,scores,repeats=5000):
    """固定模型和排名，按标签分层、有放回地配对抽取基因。"""
    rng = np.random.default_rng(SEED)
    stats = {m:[] for m in [NAME,*REFS]}
    for start in range(0,repeats,200):
        w = counts(rng,y,min(200,repeats-start))
        for m in stats:
            stats[m].append(bootstrap_auc(y,scores[m].values,w))
    rows = []
    for m in REFS:
        diff = np.concatenate(stats[NAME])-np.concatenate(stats[m])
        lo,hi = np.quantile(diff,[.025,.975])
        delta = roc_auc_score(y,scores[NAME])-roc_auc_score(y,scores[m])
        rows.append(dict(model=NAME,reference=m,delta_auroc=delta,lower95=lo,upper95=hi,
                         repeats=repeats))
    return pd.DataFrame(rows)


def run():
    spec = design()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'protocol.json').open('x',encoding='utf8') as f:
        json.dump(dict(frozen_utc=holdout.now(),**spec),f,indent=2)
    logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    start = perf_counter()
    try:
        write_status(OUT,'running',stage='training')
        data = prepare()
        test = data[7]
        bundle,expected = fit_model(data,spec)
        with FILE.open('xb') as f:
            pickle.dump(bundle,f,protocol=5)
        with FILE.open('rb') as f:
            restored = pickle.load(f)
        actual = predict(restored,test)
        np.testing.assert_allclose(actual.values,expected,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(actual.rank(),pd.Series(expected).rank())
        prior = read(holdout.OUT/'predictions.csv')
        check(prior.index.equals(test),'Misaligned old scores')
        scores = prior[[*REFS,'degree']].copy()
        scores[NAME] = actual
        scores.to_csv(OUT/'predictions.csv',index_label='entrez')
        saved = read(OUT/'predictions.csv')
        pd.testing.assert_frame_equal(scores,saved,check_exact=True)
        check(design()==spec,'Input or code changed')
        seal = holdout.hashes([FILE,OUT/'predictions.csv',OUT/'protocol.json',
                               OUT/'coefficients.csv',OUT/'diagnostics.csv'])
        write_json(OUT/'sealed.json',dict(saved_utc=holdout.now(),files=seal))
        write_status(OUT,'running',stage='supplementary_evaluation')
        logging.info('Reload verified. Predictions sealed.')
        outer = read(holdout.OUTER)
        labels = outer.loc[outer.split=='test','label']
        check(labels.index.equals(test) and set(labels)=={0,1} and labels.sum()==991,
              'Misaligned test labels')
        summary,_,groups = holdout.summarize(labels.values,saved)
        original = pd.read_csv(holdout.OUT/'summary.csv',index_col='method')
        np.testing.assert_allclose(summary.loc[REFS],original.loc[REFS],atol=1e-12,rtol=0)
        pairs = differences(labels.values,saved)
        summary.to_csv(OUT/'summary.csv')
        groups.to_csv(OUT/'subgroups.csv',index=False)
        pairs.to_csv(OUT/'paired_auc.csv',index=False)
        check(design()==spec and all(digest(ROOT/p)==v for p,v in seal.items()),'Changed files')
        write_status(OUT,'completed',seconds=perf_counter()-start,completed_utc=holdout.now(),
                     outputs=holdout.hashes([*OUT.glob('*.csv'),FILE,OUT/'sealed.json']))
        logging.info('Completed')
    except Exception as exc:
        logging.exception('Supplementary evaluation failed')
        write_status(OUT,'failed',error=str(exc))
        raise


if __name__=='__main__':
    run()
