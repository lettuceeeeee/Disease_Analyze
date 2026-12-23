"""扩展候选排名。仅使用开发折标签，独立测试 ID 只用于排除。"""
import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from .baselines import estimator, metrics, write_status
from .correction_analysis import top_weights
from .features.fusion import ROOT, OUT, SPLITS, BASE, read, check, aligned
from .features.go_similarity import similarity
from .features.network import digest
from .propagation import fuse
from .propagation_cv import FILES, RESULTS, TUNED, load, run_fold

OUTPUT = ROOT/'results/recovery'
SOURCES = FILES + [OUT/'go_incidence.npz', SPLITS/'outer_go.csv', TUNED/'summary.csv',
                   RESULTS/'full/oof.csv']


def prepare():
    mat, degree, terms, cv, seed = load()
    ids = read(OUT/'network_nodes.csv').index
    base = aligned(read(OUT/'base_features.csv'), ids)[BASE]
    matrix = sparse.load_npz(OUT/'go_incidence.npz')
    check(read(OUT/'go_gene_index.csv').index.equals(ids), 'GO gene order changed')
    np.testing.assert_array_equal(np.diff(matrix.indptr),terms)
    outer = pd.read_csv(SPLITS/'outer_go.csv',usecols=['entrez','split'],
                        dtype={'entrez':str}).set_index('entrez')
    test = outer.index[outer.split.eq('test')]
    background = ids.difference(outer.index,sort=False)
    check(outer.index.is_unique and len(test)==1982 and len(background)==12393
          and set(outer.index[outer.split.eq('train')])==set(cv.index), 'Outer split mismatch')
    np.testing.assert_array_equal(ids[cv.node], cv.index)
    fold_go = aligned(read(SPLITS/'cv_go.csv'), cv.index)
    params = pd.read_csv(TUNED/'summary.csv').set_index('model').params.map(json.loads)
    return mat,degree,terms,cv,seed,base,matrix,test,background,fold_go,params


def candidate_set(ids, fit, valid, test, background):
    query = valid.append(background)
    check(query.is_unique and not len(query.intersection(test)) and
          not len(query.intersection(fit)) and not len(fit.intersection(test)) and
          set(query.union(fit).union(test)) == set(ids), 'Split contamination')
    return query


def features(base, matrix, train, query):
    """训练正例自身不计入参照。验证和扩展背景使用同一组训练正例。"""
    ids = base.index
    positives = ids.get_indexer(train.index[train.label.eq(1)])
    subset = train.index.append(query)
    check(subset.is_unique, 'Fit and prediction genes overlap')
    frame = base.loc[subset].copy()
    frame['go_similarity'] = similarity(matrix, ids.get_indexer(subset), positives)
    return frame.loc[train.index], frame.loc[query]


def combine(scores, masks, ml):
    """所有秩变换都在当前完整候选列表中重算。"""
    result = dict(scores)
    for model,values in ml.items():
        result[model] = values
        if model not in ('XGB','LR'):
            continue
        raw = fuse(values,scores['RWR'],masks['RWR'])
        result[model+'_RWR'] = raw
        for kind in ('degree','joint'):
            name = kind+'_corrected'
            corrected = fuse(values,scores[name],masks[name])
            result[model+'_'+name] = corrected
            result[model+'_partial_'+kind] = .5*(raw+corrected)
    return result


def recovery(y,score):
    """未标记项仅作为竞争背景。命中数只认可留出的已知正例。"""
    y = np.asarray(y,dtype=int)
    score = np.asarray(score)
    check(len(y)==len(score) and np.isfinite(score).all() and y.sum()>0, 'Invalid rank list')
    result = metrics(y,score)
    result['median_hidden_rank'] = np.median(rankdata(-score)[y==1])
    for k in (20,50,100):
        expected = k*y.mean()
        hits = float(top_weights(score,k) @ y)
        result.update({f'hits{k}':hits, f'recall{k}':hits/y.sum(),f'precision{k}':hits/k,
                       f'enrichment{k}':hits/expected})
    return result


def experiment(data,k,prior):
    mat,degree,terms,cv,seed,base,matrix,test,bg,fold_go,params = data
    fit = cv.loc[cv.valid_fold!=k,['node','label']]
    val = cv.loc[cv.valid_fold==k]
    ids = candidate_set(base.index,fit.index,val.index,test,bg)
    query = base.index.get_indexer(ids)
    x,v = features(base,matrix,fit,ids)
    for part in (x,v.loc[val.index]):
        np.testing.assert_allclose(part.go_similarity,fold_go.loc[part.index,f'go_fold_{k}'],atol=1e-12)
    ml = {}
    for m in ('LR','RF','SVM','XGB'):
        model = estimator(m,params[m],seed).fit(x, fit.label)
        ml[m] = model.decision_function(v) if m=='SVM' else model.predict_proba(v)[:,1]
    scores,masks,audit = run_fold(mat,degree,terms,fit,query,k,seed,200)
    for name in ('LR','XGB','RWR','degree_corrected','joint_corrected'):
        values = ml[name] if name in ml else scores[name]
        np.testing.assert_allclose(values[:len(val)],prior.loc[val.index,name],atol=1e-10)
    final = combine(scores,masks,ml)
    final.update(degree=degree[query],go_count=terms[query])
    ranking = pd.DataFrame(final,index=ids)
    ranking['fold'] = k
    ranking['source'] = 'unlabeled_background'
    ranking.loc[val.index,'source'] = np.where(val.label==1,'hidden_positive','sampled_control')
    y = ranking.source.eq('hidden_positive').to_numpy()
    rows = [dict(method=m, fold=k, candidates=len(y), hidden=int(y.sum()),
                 random_hits20=20*y.mean(), **recovery(y,s)) for m,s in final.items()]
    return ranking,rows,audit


def run():
    start = perf_counter()
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in SOURCES}
    data = prepare()
    prior = read(RESULTS/'full/oof.csv')
    rows, diagnostics = [], []
    for k in range(5):
        logging.info('Starting expanded fold %d', k)
        ranking, results, audit = experiment(data,k,prior)
        ranking.to_csv(OUTPUT/f'candidates_{k}.csv',index_label='entrez')
        rows.extend(results)
        diagnostics.extend(audit)
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT/'fold_metrics.csv', index=False)
        pd.DataFrame(diagnostics).to_csv(OUTPUT/'diagnostics.csv',index=False)
        logging.info('Fold %d passed: %d candidates',k,len(ranking))
        write_status(OUTPUT,'running',completed_folds=k+1)
    check(all(hashes[str(p.relative_to(ROOT))]==digest(p) for p in SOURCES),'Inputs changed')
    summary = df.drop(columns=['fold','candidates','hidden']).groupby('method').mean()
    summary['hits20_sd'] = df.groupby('method').hits20.std()
    summary.to_csv(OUTPUT/'summary.csv')
    write_status(OUTPUT,'completed',completed_folds=5,seconds=perf_counter()-start,inputs=hashes)
    print(summary[['hits20','hits50','hits100','ap','auroc']].round(4))


if __name__=='__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=OUTPUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(OUTPUT,'running',completed_folds=0)
    try:
        run()
    except Exception as exc:
        logging.exception('Recovery failed')
        write_status(OUTPUT,'failed',error=str(exc))
        raise
