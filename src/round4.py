"""第四轮。外层评价，内层选参数，再留出一折产生融合训练分数。"""
from itertools import product, combinations
from time import perf_counter
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .adaptive import (OUT as PRIOR, INNER, SEEDS, channels, components, learn, apply_weights,
                       inner_splits, prepare, candidate_set, recovery, weighted_transition)
from .baselines import metrics, write_status
from .features.fusion import ROOT, DATA, check
from .features.network import digest, write_json
from .weighted import FIELDS, propagate
from .propagation import strata

OUT = ROOT/'results/round4'
DEFAULT = (16,10,'all')
GRID = list(product((16,8,32),(10,2,50),('all','high','off')))
SPECS = {'v7':('main',DEFAULT), 'high_only':('main',(16,10,'high')),
         'no_local':('main',(16,10,'off')), 'unweighted':('plain',DEFAULT),
         'bags5':('bag_5',DEFAULT), 'bags20':('bag_20',DEFAULT)}
ORDER = ['auroc','auprc','ap']


def transform(z,degree,config):
    cut,_,mode = config
    band = np.digitize(degree,[1,cut])
    if mode=='off':
        z = z[:,:3]
    elif mode=='high':
        z = z.copy()
        z[band!=2,3] = 0.
    return z,band


def train(z,degree,y,config):
    x,b = transform(z,degree,config)
    return learn(x,b,y,3,shrink=config[1])


def select(splits):
    """对每个候选按内层四折等权平均。相同成绩优先保留原配置。"""
    rows = []
    for config in GRID:
        values = []
        for z,d,y,v,vd,vy in splits:
            w = train(z,d,y,config)
            s = apply_weights(*transform(v,vd,config),w)
            stat = metrics(vy,s)
            values.append([stat[m] for m in ORDER])
        rows.append(dict(cut=config[0],shrink=config[1],local=config[2],
                         **dict(zip(ORDER,np.mean(values,axis=0)))))
    table = pd.DataFrame(rows)
    check(len(splits)==INNER and np.isfinite(table[ORDER]).all().all(),'Invalid search')
    best = max(range(len(rows)),key=lambda i:tuple(rows[i][m] for m in ORDER))
    table['chosen'] = table.index==best
    return GRID[best],table


def make_variants(data,graph,fit,ids,seed,stream,audit):
    frame,info = components(data,graph,fit,ids,seed,stream,extra_bags=(5,20))
    audit.append(dict(graph='weighted',**info))
    # 只改变边权，复用完全相同的分类器及直接邻居数。
    mat,degree,terms = data[:3]
    groups = strata(degree[fit.node],terms[fit.node])
    raw,corr,use,it,err = propagate(mat,fit,data[5].index.get_indexer(ids),groups,.5,seed,stream)
    audit.append(dict(graph='plain',**{**info,'steps':it,'delta':err}))
    return {'main':frame, 'plain':frame.assign(raw=raw,corr=corr,usable=use),
            'bag_5':frame.assign(bag=frame.bag_5),'bag_20':frame.assign(bag=frame.bag_20)}


def selection_sets(folds,values,double,degree,y):
    """验证折 j 的融合训练行 b 均由排除 j 和 b 的模型生成。"""
    out = []
    for j,idx in enumerate(folds):
        others = [b for b in range(INNER) if b!=j]
        ids = np.concatenate([folds[b] for b in others])
        z = np.vstack([double[j,b] for b in others])
        check(len(ids)+len(idx)==len(y) and len(np.unique(np.r_[ids,idx]))==len(y),
              'Overlapping inner fold')
        out.append((z,degree[ids],y[ids],values[idx],degree[idx],y[idx]))
    return out


def tune(data,graph,fit,seed,k,audit):
    folds = [b for _,b in inner_splits(fit,seed,k)]
    degree = data[1][fit.node]
    y = fit.label.to_numpy()
    oof = {}
    for j,idx in enumerate(folds):
        sub = fit.drop(fit.index[idx])
        variants = make_variants(data,graph,sub,fit.index[idx],seed,10+INNER*k+j,audit)
        for key,t in variants.items():
            if key not in oof:
                oof[key] = np.full((len(fit),4),np.nan)
            oof[key][idx] = channels(t)[0]
        logging.info('seed=%d fold=%d inner %d complete',seed,k,j)
    check(all(np.isfinite(z).all() for z in oof.values()),'Missing inner prediction')
    double = {}
    for pair,(a,b) in enumerate(combinations(range(INNER),2)):
        ids = fit.index[np.r_[folds[a],folds[b]]]
        frame,info = components(data,graph,fit.drop(ids),ids,seed,100+10*k+pair)
        audit.append(dict(graph='weighted_pair',**info))
        # 两个留出折共享一次拟合，百分位在各自折内单独计算。
        for j,h in ((a,b),(b,a)):
            double[j,h] = channels(frame.loc[fit.index[folds[h]]])[0]
        logging.info('seed=%d fold=%d pair %d complete',seed,k,pair)
    config,search = select(selection_sets(folds,oof['main'],double,degree,y))
    specs = dict(SPECS,selected=('main',config))
    models = {name:(key,c,train(oof[key],degree,y,c)) for name,(key,c) in specs.items()}
    return models,search


def evaluate(variants,models,scope,n):
    z = {key:channels(t.iloc[:n])[0] for key,t in variants.items()}
    deg = variants['main'].degree.to_numpy()[:n]
    return pd.DataFrame({name:apply_weights(*transform(z[key],deg,c),w)
                         for name,(key,c,w) in models.items()},index=variants['main'].index[:n])


def export(df):
    check(len(df)==210 and not df.duplicated(['seed','fold','scope','method']).any()
          and np.isfinite(df[FIELDS]).all().all(),'Incomplete metrics')
    df.groupby(['scope','seed','method'])[FIELDS].mean().to_csv(OUT/'by_seed.csv')
    df.groupby(['scope','method'])[FIELDS].mean().to_csv(OUT/'summary.csv')
    pairs = []
    for scope,s in df.groupby('scope'):
        ref = s[s.method=='v7'].set_index(['seed','fold'])[FIELDS]
        for name,t in s.groupby('method'):
            d = t.set_index(['seed','fold'])[FIELDS]-ref
            for m in FIELDS:
                pairs.append(dict(scope=scope,method=name,metric=m,delta=d[m].mean(),
                                  wins=(d[m]>0).sum(),losses=(d[m]<0).sum(),ties=(d[m]==0).sum()))
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)


def run():
    start = perf_counter()
    file = PRIOR/'fold_metrics.csv'
    ref = pd.read_csv(file).query("method=='adaptive_local'").set_index(['seed','fold','scope'])
    check(len(ref)==30 and ref.index.is_unique,'Bad reference')
    write_json(OUT/'design.json',dict(seeds=SEEDS,grid=GRID,controls=SPECS,selection=ORDER,
               outer=5,inner=INNER,subfolds=3,prior_sha256=digest(file),permutations=200))
    data = prepare()
    _,_,_,cv,_,base,_,test,bg,_,_ = data
    e = pd.read_csv(DATA/'ppi_edges.csv',dtype={'a':str,'b':str})
    graph = weighted_transition(len(base),base.index.get_indexer(e.a),base.index.get_indexer(e.b),e.score,1)
    rows,searches,audits,coefs = [],[],[],[]
    for seed in SEEDS:
        folds = StratifiedKFold(5,shuffle=True,random_state=seed)
        for k,(i,j) in enumerate(folds.split(cv,cv.label)):
            logging.info('seed=%d fold=%d started',seed,k)
            fit,val = cv.iloc[i],cv.iloc[j]
            audit = []
            models,search = tune(data,graph,fit,seed,k,audit)
            searches.append(search.assign(seed=seed,fold=k))
            pd.concat(searches).to_csv(OUT/'search.csv',index=False)
            logging.info('selection locked %s',models['selected'][1])
            for name,(_,_,w) in models.items():
                for g,vec in enumerate(w):
                    coefs.append(dict(seed=seed,fold=k,method=name,group=g,
                                      **dict(zip(['intercept','ml','network','joint','local'],vec))))
            ids = candidate_set(base.index,fit.index,val.index,test,bg)
            variants = make_variants(data,graph,fit,ids,seed,k,audit)
            for scope,n in [('balanced',len(val)),('expanded',len(ids))]:
                scores = evaluate(variants,models,scope,n)
                y = np.r_[val.label.values,np.zeros(n-len(val),dtype=int)]
                for name,s in scores.items():
                    stat = recovery(y,s.values)
                    if name=='v7':
                        np.testing.assert_allclose([stat[m] for m in FIELDS],
                            ref.loc[(seed,k,scope),FIELDS].values,atol=1e-11,rtol=0)
                    rows.append(dict(seed=seed,fold=k,scope=scope,method=name,**stat))
                scores.to_csv(OUT/f'{scope}_{seed}_{k}.csv',index_label='entrez')
            audits.extend(dict(seed=seed,fold=k,**row) for row in audit)
            df = pd.DataFrame(rows)
            df.to_csv(OUT/'fold_metrics.csv',index=False)
            pd.DataFrame(audits).to_csv(OUT/'diagnostics.csv',index=False)
            pd.DataFrame(coefs).to_csv(OUT/'coefficients.csv',index=False)
            write_status(OUT,'running',completed=len(searches),total=15,seconds=perf_counter()-start)
    check(len(audits)==240 and max(x['delta'] for x in audits)<1e-10,'Incomplete propagation')
    export(df)
    write_status(OUT,'completed',completed=15,total=15,seconds=perf_counter()-start)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(OUT,'running',completed=0,total=15)
    try:
        run()
    except Exception as exc:
        logging.exception('Round 4 failed')
        write_status(OUT,'failed',error=str(exc))
        raise
