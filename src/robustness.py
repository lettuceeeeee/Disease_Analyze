"""独立改变置换种子或训练负例。仅在开发折验证，不进行超参数调整。"""
import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .baselines import estimator, write_status
from .features.fusion import ROOT, DATA, read, check
from .correction_analysis import top_weights
from .recovery import OUTPUT as RECOVERY, prepare, features, combine, recovery, SOURCES
from .features.network import digest
from .propagation_cv import RESULTS, run_fold

OUT = ROOT/'results/robustness'
PERM_SEEDS = (107,211,307)
NEG_SEEDS = tuple(range(1001,1011))
MODELS = ('LR','XGB')
FIELDS = ['auroc','ap','hits20','hits100','spearman','overlap20']


def resample(fit, forbidden, pool, ids, seed, fold):
    """保持正例及训练行顺序不变，等量替换训练负例。"""
    eligible = pool.difference(forbidden,sort=False)
    y = fit.label.to_numpy()
    indices = fit.index.to_numpy(copy=True)
    indices[y==0] = np.random.default_rng([seed,fold]).choice(
        eligible.to_numpy(),(y==0).sum(),replace=False)
    result = pd.DataFrame({'node':ids.get_indexer(indices),'label':y},index=indices)
    check(result.index.is_unique and result.node.ge(0).all()
          and result.index.intersection(forbidden).empty,'Contaminated resample')
    return result


def comparison(y,scores,original):
    stats = recovery(y,scores)
    stats['spearman'] = spearmanr(scores,original).statistic
    stats['overlap20'] = np.minimum(top_weights(scores),top_weights(original)).sum()/20
    return stats


def trial(data, pool, previous, kind, seed, k, repeats=200):
    mat,degree,terms,cv,model_seed,base,matrix,test,bg,_,params = data
    fit = cv.loc[cv.valid_fold!=k,['node','label']]
    val = cv[cv.valid_fold==k]
    if kind=='permutation':
        # 只打乱置换参考，不重新拟合分类器，候选集合与扩展实验完全一致。
        ref = read(RECOVERY/f'candidates_{k}.csv')
        query = val.index.append(bg)
        check(ref.index.equals(query),'Unexpected recovery IDs')
        ml = {m:ref[m].values for m in MODELS}
        target = ref.source.eq('hidden_positive').astype(int).values
        perm_seed = seed
    else:
        # 保持验证基因不变。扩展背景中有基因可能成为训练负例，故只在平衡折评价。
        query = val.index
        fit = resample(fit, test.union(query),pool,base.index,seed,k)
        x,v = features(base,matrix,fit,query)
        ml = {m:estimator(m,params[m],model_seed).fit(x,fit.label).predict_proba(v)[:,1]
              for m in MODELS}
        ref = previous.loc[query].copy()
        for m in MODELS:
            for key in ('degree','joint'):
                ref[m+'_partial_'+key] = .5*(ref[m+'_RWR']+ref[m+'_'+key+'_corrected'])
        target = val.label.to_numpy()
        perm_seed = model_seed
    check(query.intersection(test).empty and fit.index.intersection(test).empty,'Test ID used')
    scores,masks,_ = run_fold(mat,degree,terms,fit,base.index.get_indexer(query),k,perm_seed,repeats)
    np.testing.assert_allclose(scores['RWR'],ref.RWR.values,atol=1e-12)
    all_scores = combine(scores,masks,ml)
    rows = []
    suffixes = ('_partial_degree','_partial_joint') if kind=='permutation' else (
        '', '_RWR', '_partial_degree','_partial_joint')
    for name in MODELS:
        for suffix in suffixes:
            method = name+suffix
            row = comparison(target,all_scores[method],ref[method].values)
            rows.append(dict(kind=kind,seed=seed,fold=k,method=method,**row))
    return rows


def run():
    start = perf_counter()
    status = json.loads((RECOVERY/'status.json').read_text())
    check(status['state']=='completed' and all(digest(p)==status['inputs'][str(p.relative_to(ROOT))]
          for p in SOURCES),'Missing or outdated recovery data')
    data = prepare()
    u = read(DATA/'gene_universe.csv')
    pool = u.index[u.negative_pool]
    previous = read(RESULTS/'full/oof.csv')
    records = []
    done = 0
    total = 5*(len(PERM_SEEDS)+len(NEG_SEEDS))
    for kind, seeds in [('permutation',PERM_SEEDS), ('negative',NEG_SEEDS)]:
        for seed in seeds:
            for k in range(5):
                logging.info('%s seed=%d fold=%d',kind,seed,k)
                records.extend(trial(data,pool,previous,kind,seed,k))
                done += 1
                df = pd.DataFrame(records)
                df.to_csv(OUT/'fold_metrics.csv',index=False)
                write_status(OUT,'running',completed=done,total=total,kind=kind)
            means = df.groupby(['kind','seed','method'])[FIELDS].mean()
            means.to_csv(OUT/'by_seed.csv')
    check(np.isfinite(df[FIELDS]).all().all(),'Invalid metric')
    summary = means.groupby(level=['kind','method']).agg(['mean','std','min','max'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    summary.to_csv(OUT/'summary.csv')
    write_status(OUT,'completed',completed=done,total=total,seconds=perf_counter()-start,
                 negative_seeds=NEG_SEEDS,permutation_seeds=PERM_SEEDS)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(OUT,'running',completed=0)
    try:
        run()
    except Exception as exc:
        logging.exception('Robustness check failed')
        write_status(OUT,'failed',error=str(exc))
        raise
