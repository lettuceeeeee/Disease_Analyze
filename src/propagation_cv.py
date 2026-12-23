"""训练集五折实验。默认 50 次试跑，--full 使用 200 次置换。"""
import argparse
import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from .baselines import DEST, INPUTS, METRICS, metrics, write_status
from .features.fusion import ROOT, DATA, OUT, SPLITS, check, read, aligned
from .features.network import digest
from .propagation import calibrated, fuse, strata, transition, walk

TUNED = DEST / 'tuned'
FILES = INPUTS + [DATA/'ppi_edges.csv', TUNED/'oof.csv', TUNED/'status.json']
RESULTS = ROOT/'results/propagation'


def load():
    status = json.loads((TUNED/'status.json').read_text())
    check(status['state']=='completed' and status['total']==55, 'Incomplete grid')
    check(all(status['inputs'][p.name]==digest(p) for p in INPUTS), 'Stale grid')
    nodes = read(OUT/'network_nodes.csv')
    idx = nodes.index
    terms = aligned(read(OUT/'go_gene_index.csv'),idx).term_count.to_numpy()
    edges = pd.read_csv(DATA/'ppi_edges.csv',dtype=str)
    mat, degree = transition(len(idx),idx.get_indexer(edges.a),idx.get_indexer(edges.b))
    np.testing.assert_array_equal(nodes.degree,degree)
    cv = read(SPLITS/'cv_go.csv')[['valid_fold','label']].copy()
    cv['node'] = idx.get_indexer(cv.index)
    check(cv.node.ge(0).all() and len(cv)==4624, 'Unknown gene')
    scores = pd.read_csv(TUNED/'oof.csv',dtype={'entrez':str})
    for name in ['LR','XGB']:
        s = aligned(scores[scores.model==name].set_index('entrez'),cv.index)
        check(s.label.equals(cv.label) and s.fold.equals(cv.valid_fold), 'OOF mismatch')
        cv[name] = s.score
    return mat,degree,terms,cv,status['seed']


def run_fold(mat, degree, terms, fit, query, k, seed, repeats):
    """fit 是本折拟合行。query 只有图索引，无法用到验证基因的标签。"""
    train = fit.node.to_numpy()
    y = fit.label.to_numpy()
    check(not np.intersect1d(query,train).size,'Validation genes in seed pool')
    seeds = np.zeros((len(degree),1))
    seeds[train,0] = y
    scores, diagnostics, masks = {}, [], {}
    for restart, name in [(.5,'RWR'),(.3,'RWR_03'),(.7,'RWR_07')]:
        values, it, delta = walk(mat,seeds,restart)
        scores[name] = values[query,0]
        masks[name] = scores[name]>0
        diagnostics.append(dict(method=name, max_steps=it,max_delta=delta))
    for i, name in enumerate(['degree_corrected','joint_corrected']):
        groups = strata(degree[train],terms[train] if i else None)
        rng = np.random.default_rng([seed,k,i])
        scores[name], masks[name], info = calibrated(
            mat,train,y,query,groups,scores['RWR'],rng,repeats)
        diagnostics.append(dict(method=name,**info))
    for d in diagnostics:
        d.update(fold=k, seeds=int(y.sum()), fallback=int((~masks[d['method']]).sum()))
    return scores,masks,diagnostics


def evaluate(frame, methods, k):
    rows = []
    for name in methods:
        y,s = frame.label.to_numpy(),frame[name].to_numpy()
        row = dict(method=name,fold=k,**metrics(y,s))
        for group,mask in [('isolated',frame.degree==0),
                           ('low',frame.degree.between(1,15)),('high',frame.degree>=16)]:
            labels = y[mask]
            row[group+'_n'] = len(labels)
            row[group+'_positives'] = int(labels.sum())
            if len(np.unique(labels))==2:
                row[group+'_auroc'] = roc_auc_score(labels,s[mask])
                row[group+'_ap'] = average_precision_score(labels,s[mask])
        rows.append(row)
    return rows


def run(folder,repeats):
    start = perf_counter()
    hashes = {p.name:digest(p) for p in FILES}
    mat,degree,terms,cv,seed = load()
    all_rows, audits, predictions = [], [], []
    for k in range(5):
        t = perf_counter()
        fit = cv.loc[cv.valid_fold!=k,['node','label']]
        v = cv[cv.valid_fold==k].copy()
        query = v.node.to_numpy()
        logging.info('Starting fold %d, %d seeds, %d validation genes',k,fit.label.sum(),len(v))
        scores,masks,checks = run_fold(mat,degree,terms,fit,query,k,seed,repeats)
        audits.extend(checks)
        v['degree'] = degree[query]
        for name in ['LR','XGB']:
            ml = v[name].to_numpy()
            for variant in ['RWR','degree_corrected','joint_corrected']:
                scores[name+'_'+variant] = fuse(ml,scores[variant],masks[variant])
        for name, values in scores.items():
            v[name] = values
        all_rows.extend(evaluate(v,['LR','XGB','degree',*scores],k))
        for name, usable in masks.items():
            v['usable_'+name] = usable
        predictions.append(v.drop(columns='node'))
        report = pd.DataFrame(all_rows)
        report.to_csv(folder/'fold_metrics.csv',index=False)
        pd.DataFrame(audits).to_csv(folder/'diagnostics.csv',index=False)
        logging.info('Fold %d complete in %.2fs', k,perf_counter()-t)
        write_status(folder,'running',completed_folds=k+1,repeats=repeats)
    out = pd.concat(predictions)
    check(out.index.is_unique and set(out.index)==set(cv.index), 'Incomplete OOF')
    check(np.isfinite(report[METRICS].values).all(), 'Invalid metrics')
    check(hashes=={p.name:digest(p) for p in FILES},'Inputs changed')
    ref = pd.read_csv(TUNED/'summary.csv').set_index('model')
    summary = report.groupby('method')[METRICS+['low_auroc','high_auroc']].mean()
    for name in ['LR','XGB']:
        np.testing.assert_allclose(summary.loc[name,METRICS].values,
                                   ref.loc[name,METRICS].to_numpy(dtype=float),atol=1e-10)
    summary['auroc_sd'] = report.groupby('method').auroc.std()
    out.to_csv(folder/'oof.csv')
    summary.to_csv(folder/'summary.csv')
    elapsed = perf_counter()-start
    write_status(folder,'completed',seconds=elapsed,completed_folds=5,repeats=repeats,
                 seed=seed,inputs=hashes)
    print(summary[['auroc','ap','hits20','low_auroc','high_auroc']].round(5))
    print('elapsed',elapsed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args = parser.parse_args()
    folder = RESULTS/('full' if args.full else 'pilot')
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=folder/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(folder,'running',completed_folds=0)
    try:
        run(folder,200 if args.full else 50)
    except Exception as exc:
        logging.exception('Propagation failed')
        write_status(folder,'failed',error=str(exc))
        raise
