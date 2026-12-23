"""只在开发集上调整现有模型的传播分数和融合权重。"""
import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .baselines import estimator, write_status
from .features.fusion import ROOT, read, check
from .propagation import percentile
from .propagation_cv import RESULTS, run_fold
from .recovery import prepare, features, candidate_set, recovery, OUTPUT

OUT = ROOT/'results/refinement'
SEEDS = [137, 233, 359]
OLD = (0., .5, .25)
NEW = (.5, .4, .1)


def fusion(xgb, propagation, degree, joint_rank, config):
    """joint_rank 已对不可达节点执行回退。原始传播先按节点度数折减再排序。"""
    alpha, w, c = config
    check(0 <= alpha <= 1 and min(w,c,1-w-c)>=0, 'Invalid weights')
    ml = percentile(xgb)
    adjusted = propagation / np.maximum(1, degree)**alpha
    net = np.where(propagation>0, percentile(adjusted), ml)
    return w*ml + (1-w-c)*net + c*joint_rank


def assess(frame, target, seed, fold, scope, joint_rank, configs):
    for config in configs:
        a,w,c = config
        scores = fusion(frame.XGB.values, frame.RWR.values, frame.degree.values,
                        joint_rank, config)
        if config == OLD:
            np.testing.assert_allclose(scores,frame.XGB_partial_joint,rtol=0,atol=1e-12)
            scores = frame.XGB_partial_joint.values
        yield dict(seed=seed,fold=fold,scope=scope,alpha=a,ml=w,joint=c,
                   **recovery(target,scores))


def screen():
    from scipy.stats import rankdata
    table = read(RESULTS/'full/oof.csv')
    rows = []
    for k,b in table.groupby('valid_fold'):
        y = b.label.values==1
        n = y.sum()
        ml = percentile(b.XGB)
        joint = np.where(b.usable_joint_corrected,percentile(b.joint_corrected),ml)
        for name in ('RWR','RWR_07'):
            for a in (0,.25,.5,.75,1):
                for i in range(2,7):
                    for j in range(1,min(6,10-i)):
                        s = fusion(b.XGB.values,b[name].values,b.degree.values,joint,(a,i/10,j/10))
                        auc = (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
                        rows.append([k,name,a,i/10,j/10,auc])
    df = pd.DataFrame(rows,columns=['fold','propagation','alpha','ml','joint','auroc'])
    grid = df.groupby(['propagation','alpha','ml','joint']).auroc.mean().sort_values(ascending=False)
    grid.to_csv(OUT/'screen.csv')
    check(grid.index[0]==('RWR',*NEW),'Screen differs')
    print(grid.head())
    for scope in ('balanced','expanded'):
        rows = []
        for k,b in table.groupby('valid_fold'):
            if scope=='expanded':
                b = read(OUTPUT/f'candidates_{k}.csv')
                y = b.source.eq('hidden_positive').astype(int).values
            else:
                b = b.copy()
                b['XGB_partial_joint'] = .5*(b.XGB_RWR+b.XGB_joint_corrected)
                y = b.label.values
            # 由已缓存的等权融合反解校正支路百分位，保留不可达回退。
            joint = 2*b.XGB_joint_corrected.values-percentile(b.XGB)
            rows.extend(assess(b,y,42,k,scope,joint,[OLD,NEW]))
        t = pd.DataFrame(rows)
        t.to_csv(OUT/f'{scope}_screen.csv',index=False)
        print(scope,t.groupby('alpha')[['auroc','ap','hits20','hits100']].mean())


def repeat():
    start = perf_counter()
    mat,degree,terms,cv,seed,base,matrix,test,bg,_,params = prepare()
    rows = []
    for split_seed in SEEDS:
        splits = StratifiedKFold(5, shuffle=True, random_state=split_seed)
        for k,(i,j) in enumerate(splits.split(cv,cv.label)):
            logging.info('seed %s fold %s',split_seed,k)
            fit,val = cv.iloc[i],cv.iloc[j]
            ids = candidate_set(base.index,fit.index,val.index,test,bg)
            query = base.index.get_indexer(ids)
            x,v = features(base,matrix,fit,ids)
            clf = estimator('XGB',params['XGB'],seed).fit(x,fit.label)
            ml = clf.predict_proba(v)[:,1]
            scores,masks,_ = run_fold(mat,degree,terms,fit,query,k,split_seed,200)
            for scope,n in [('balanced',len(val)),('expanded',len(ids))]:
                y = np.r_[val.label.values,np.zeros(n-len(val),dtype=int)]
                raw = scores['RWR'][:n]
                m = percentile(ml[:n])
                network = np.where(raw>0,percentile(raw),m)
                joint = np.where(masks['joint_corrected'][:n],
                                 percentile(scores['joint_corrected'][:n]),m)
                old = .5*(.5*(m+network)+.5*(m+joint))
                b = pd.DataFrame(dict(XGB=ml[:n],degree=degree[query[:n]],RWR=raw,
                                      XGB_partial_joint=old))
                rows.extend(assess(b,y,split_seed,k,scope,joint,[OLD,NEW]))
            df = pd.DataFrame(rows)
            df.to_csv(OUT/'fold_metrics.csv',index=False)
            write_status(OUT,'running',completed=len(rows)//4,total=len(SEEDS)*5)
    cols = ['auroc','ap','auprc','hits20','hits100']
    check(len(df)==60 and np.isfinite(df[cols]).all().all(),'Incomplete metrics')
    df.groupby(['scope','seed','alpha','ml','joint'])[cols].mean().to_csv(OUT/'by_seed.csv')
    df.groupby(['scope','alpha','ml','joint'])[cols].mean().to_csv(OUT/'summary.csv')
    write_status(OUT,'completed',seconds=perf_counter()-start,completed=15,total=15)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--screen',action='store_true')
    OUT.mkdir(parents=True,exist_ok=True)
    if parser.parse_args().screen:
        screen()
    else:
        logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
        write_status(OUT,'running',completed=0,total=15)
        try:
            repeat()
        except Exception as exc:
            logging.exception('Failed')
            write_status(OUT,'failed',error=str(exc))
            raise
