"""仅用训练集的五折基线及网格搜索。python -m src.baselines [--search]"""
import argparse
import json
import logging
import os
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features.fusion import ROOT, OUT, SPLITS, DATA, MODEL, read, cv_fold, check
from .features.network import digest

DEST = ROOT / 'results' / 'baselines'
GRIDS = {
    'LR': dict(C=[.01,.1,1,10,100]),
    'SVM': dict(C=[.1,1,10,100],gamma=['scale',.01,.1,1]),
    'RF': dict(n_estimators=[500],max_depth=[5,10,None],min_samples_leaf=[15,5,1],
               max_features=['sqrt',1.0]),
    'XGB': dict(n_estimators=[100,300],max_depth=[2,4],learning_rate=[.03,.1],
                min_child_weight=[5,1])
}
DIAGNOSTICS = ['degree','go_count','coverage']
METRICS = ['auroc','ap','auprc','hits20','precision20','recall20']
INPUTS = [OUT/'base_features.csv', SPLITS/'cv_go.csv', OUT/'go_gene_index.csv',
          OUT/'network_nodes.csv', DATA/'gene_inputs.csv', ROOT/'config.yaml']


def estimator(name, params, seed):
    if name in ('LR','coverage'):
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000,random_state=seed,**params))
    if name == 'SVM':
        return make_pipeline(StandardScaler(), SVC(kernel='rbf',**params))
    if name == 'RF':
        return RandomForestClassifier(n_jobs=4,random_state=seed,**params)
    if name == 'XGB':
        return xgboost.XGBClassifier(tree_method='hist',n_jobs=4,random_state=seed,
                                     eval_metric='logloss',**params)
    raise ValueError(name)


def metrics(y, scores, k=20):
    """边界并列按剩余席位比例折算。AP 和梯形 PR 面积分开报告。"""
    y, s = np.asarray(y), np.asarray(scores)
    check(len(y)>=k>0 and np.isfinite(s).all() and set(y)=={0,1}, 'invalid predictions')
    cut = np.partition(s,-k)[-k]
    above, tied = s>cut, s==cut
    hits = y[above].sum() + (k-above.sum()) * y[tied].mean()
    p,r,_ = precision_recall_curve(y,s)
    return dict(auroc=roc_auc_score(y,s), ap=average_precision_score(y,s),
                auprc=auc(r,p), hits20=hits, precision20=hits/k, recall20=hits/y.sum())


def inputs():
    cv = read(SPLITS/'cv_go.csv')
    check(len(cv)==4624 and cv.label.sum()==2312 and set(cv.valid_fold)==set(range(5)),
          'unexpected training split')
    base = read(OUT/'base_features.csv').loc[cv.index]
    aux = read(DATA/'gene_inputs.csv').loc[cv.index,['active','has_go','has_expression']].astype(int)
    degree = read(OUT/'network_nodes.csv').degree
    counts = read(OUT/'go_gene_index.csv').term_count
    folds = [cv_fold(base,cv,k) for k in range(5)]
    for x,y,v,w in folds:
        check(list(x)==MODEL and list(v)==MODEL and not len(x.index.intersection(v.index))
              and x.index.equals(y.index) and v.index.equals(w.index), 'bad CV data')
    return folds,aux,degree,counts


def evaluate(name,params,data,seed):
    folds,aux,degree,counts = data
    predictions, rows = [], []
    for k,(x,y,v,w) in enumerate(folds):
        t = perf_counter()
        if name in ('degree','go_count'):
            scores = (degree if name=='degree' else counts).loc[v.index].values
        else:
            if name=='coverage':
                x,v = aux.loc[x.index],aux.loc[v.index]
            model = estimator(name,params,seed)
            model.fit(x,y)
            scores = model.decision_function(v) if name=='SVM' else model.predict_proba(v)[:,1]
        rows.append(dict(fold=k,seconds=perf_counter()-t,**metrics(w,scores)))
        predictions.append(pd.DataFrame(dict(entrez=w.index,fold=k,label=w.values,score=scores)))
    oof = pd.concat(predictions,ignore_index=True)
    check(oof.entrez.is_unique and len(oof)==4624, 'OOF mismatch')
    return pd.DataFrame(rows),oof


def write_status(folder, state, **info):
    tmp = folder/'status.tmp'
    tmp.write_text(json.dumps(dict(state=state,pid=os.getpid(),**info),indent=2),encoding='utf8')
    tmp.replace(folder/'status.json')


def run(search,folder):
    t = perf_counter()
    hashes = {p.name:digest(p) for p in INPUTS}
    seed = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))['seed']
    data = inputs()
    jobs = {name:list(ParameterGrid(grid)) for name,grid in GRIDS.items()} if search else {
        name:[{}] for name in [*DIAGNOSTICS,*GRIDS]}
    total = sum(map(len,jobs.values()))
    records, selected, predictions, details = [], [], [], []
    for name,grid in jobs.items():
        best = None
        for params in grid:
            folds,oof = evaluate(name,params,data,seed)
            row = dict(model=name,params=json.dumps(params,sort_keys=True),seconds=folds.seconds.sum())
            for m in METRICS:
                row[m] = folds[m].mean()
                row[m+'_sd'] = folds[m].std()
            records.append(row)
            key = (row['auroc'],row['ap'])
            if best is None or key > best[0]:
                best = key,row,oof,folds
            pd.DataFrame(records).to_csv(folder/'search.csv',index=False)
            write_status(folder,'running',completed=len(records),total=total,model=name)
            logging.info('%d/%d %s %s AUROC %.5f',len(records),total,name,params,row['auroc'])
        _,winner,oof,folds = best
        selected.append(winner)
        predictions.append(oof.assign(model=name))
        details.append(folds.assign(model=name))
    check(hashes=={p.name:digest(p) for p in INPUTS},'Inputs changed')
    table = pd.DataFrame(selected).sort_values(['auroc','ap'],ascending=False)
    table.to_csv(folder/'summary.csv',index=False)
    pd.concat(details).to_csv(folder/'fold_metrics.csv',index=False)
    pd.concat(predictions).to_csv(folder/'oof.csv',index=False)
    write_status(folder,'completed',total=total,seconds=perf_counter()-t,seed=seed,
                 inputs=hashes,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
    print(table[['model','auroc','auroc_sd','ap','auprc','hits20','seconds']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--search',action='store_true')
    args = parser.parse_args()
    folder = DEST / ('tuned' if args.search else 'initial')
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=folder/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(folder,'running',completed=0)
    try:
        run(args.search,folder)
    except Exception as exc:
        logging.exception('Failed')
        write_status(folder,'failed',error=str(exc))
        raise
