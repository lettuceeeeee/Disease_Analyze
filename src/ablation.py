"""七组特征消融，限制在开发集五折。默认固定参数，--retune 为各组独立搜索。"""
import argparse
import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from .baselines import GRIDS, INPUTS, METRICS, inputs, evaluate, write_status
from .features.fusion import check, ROOT, COLUMNS, EXPR
from .features.network import digest
from .propagation_cv import TUNED

GROUPS = {'N':COLUMNS, 'E':EXPR, 'G':['go_similarity']}
SETS = ('N','E','G','NE','NG','EG','NEG')
OUT = ROOT/'results/ablation'


def subset(data, group):
    """先构建各折专用的 GO 列再选特征。其余行序、样本和标签均不变。"""
    cols = [c for part in group for c in GROUPS[part]]
    folds, *other = data
    selected = [(x[cols],y,v[cols],w) for x,y,v,w in folds]
    return (selected,*other)


def run(folder,retune):
    start = perf_counter()
    cfg = json.loads((TUNED/'status.json').read_text())
    check(cfg['state']=='completed', 'Grid not complete')
    check(all(cfg['inputs'][p.name]==digest(p) for p in INPUTS), 'Baseline inputs changed')
    base = pd.read_csv(TUNED/'summary.csv').set_index('model')
    data = inputs()
    jobs = {m:list(ParameterGrid(GRIDS[m])) if retune else [json.loads(base.loc[m,'params'])]
            for m in ('LR','XGB')}
    total = sum(map(len,jobs.values()))*len(SETS)
    records, winners, details, predictions = [], [], [], []
    for name, grid in jobs.items():
        for group in SETS:
            reduced = subset(data,group)
            best = None
            for params in grid:
                folds,oof = evaluate(name,params,reduced,cfg['seed'])
                row = dict(model=name,features=group,params=json.dumps(params,sort_keys=True))
                row.update({key:folds[key].mean() for key in METRICS})
                row.update(auroc_sd=folds.auroc.std(),seconds=folds.seconds.sum())
                records.append(row)
                key = (row['auroc'],row['ap'])
                if best is None or key>best[0]:
                    best = key,row,folds,oof
            _,winner,folds,oof = best
            if group=='NEG':
                np.testing.assert_allclose([winner[m] for m in METRICS],
                                           base.loc[name,METRICS].to_numpy(float),atol=1e-9)
            winners.append(winner)
            details.append(folds.assign(model=name,features=group))
            predictions.append(oof.assign(model=name,features=group))
            pd.DataFrame(records).to_csv(folder/'search.csv',index=False)
            write_status(folder,'running',completed=len(records),total=total)
            logging.info('%s %s AUROC %.5f, %d/%d',name,group,winner['auroc'],len(records),total)
    check(all(cfg['inputs'][p.name]==digest(p) for p in INPUTS), 'Inputs changed')
    table = pd.DataFrame(winners)
    table['difference_from_all'] = table.auroc-table.model.map(base.auroc)
    table.to_csv(folder/'summary.csv',index=False)
    pd.concat(details).to_csv(folder/'fold_metrics.csv',index=False)
    pd.concat(predictions).to_csv(folder/'oof.csv',index=False)
    write_status(folder,'completed',total=total,seconds=perf_counter()-start,
                 seed=cfg['seed'],inputs=cfg['inputs'])
    print(table.pivot(index='features',columns='model',values='auroc').loc[list(SETS)].round(5))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--retune',action='store_true')
    args = parser.parse_args()
    folder = OUT/('retuned' if args.retune else 'fixed')
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=folder/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(folder,'running',completed=0)
    try:
        run(folder,args.retune)
    except Exception as exc:
        logging.exception('Ablation failed')
        write_status(folder,'failed',error=str(exc))
        raise
