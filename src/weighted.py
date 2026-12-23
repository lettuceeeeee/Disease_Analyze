"""仅开发集：比较 STRING 边权、重启概率及多尺度融合。"""
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold

from .baselines import estimator, write_status
from .features.fusion import ROOT, DATA, check
from .propagation import walk, strata, seed_batches, percentile
from .recovery import prepare, features, candidate_set, recovery
from .refine import fusion, NEW, SEEDS, OUT as PRIOR

OUT = ROOT/'results/weighted'
POWERS = (0,1,3)
RATES = (.5,.3,.7,.85)
FIELDS = ['auroc','ap','auprc','hits20','hits50','hits100']
BASE = 'p0_r0.5'


def weighted_transition(n,a,b,confidence,power):
    """无向边对称赋权，按出发点的边权总和归一化。孤点保留自环。"""
    a,b = np.asarray(a),np.asarray(b)
    c = np.asarray(confidence,dtype=float)
    check(a.shape==b.shape==c.shape and np.all(a!=b) and power>=0
          and np.all((c>=700)&(c<=1000)), 'Invalid STRING edges')
    w = (c/1000)**power
    mat = sparse.csr_matrix((np.r_[w,w], (np.r_[a,b],np.r_[b,a])),shape=(n,n))
    check(mat.nnz==2*len(w),'Duplicate edge')
    strength = np.asarray(mat.sum(axis=0)).ravel()
    mat = mat + sparse.diags((strength==0).astype(float),format='csr')
    mat.data /= np.where(strength>0,strength,1.)[mat.indices]
    np.testing.assert_allclose(np.asarray(mat.sum(axis=0)),1.,atol=1e-12,rtol=0)
    return mat


def propagate(mat, fit, query, groups, rate, seed, k, repeats=200):
    """相同折的所有配置使用完全相同的置换标签，真实和置换传播使用同一转移矩阵及重启率。"""
    train,y = fit.node.to_numpy(),fit.label.to_numpy()
    check(not np.intersect1d(train,query).size,'Leaked seed')
    start = np.zeros((mat.shape[0],1))
    start[train,0] = y
    scores,steps,error = walk(mat,start,rate)
    raw = scores[query,0]
    usable = raw>0
    wins = np.zeros(len(query))
    rng = np.random.default_rng([seed,k,1])
    for seeds in seed_batches(len(start),train,y,groups,rng,repeats):
        perm,it,delta = walk(mat,seeds,rate)
        ref = perm[query]
        tie = np.isclose(ref,raw[:,None],rtol=1e-8,atol=0.)
        wins += ((ref<raw[:,None]) & ~tie).sum(axis=1)+.5*tie.sum(axis=1)
        usable |= (ref>0).any(axis=1)
        steps,error = max(steps,it),max(error,delta)
    return raw,wins/repeats,usable,steps,error


def run():
    start = perf_counter()
    prior = pd.read_csv(PRIOR/'fold_metrics.csv').query('alpha==0.5').set_index(['seed','fold','scope'])
    check(len(prior)==30 and prior.index.is_unique,'Invalid reference')
    mat,degree,terms,cv,seed,base,matrix,test,bg,_,params = prepare()
    edges = pd.read_csv(DATA/'ppi_edges.csv',dtype={'a':str,'b':str})
    a,b = base.index.get_indexer(edges.a),base.index.get_indexer(edges.b)
    mats = {p:weighted_transition(len(base),a,b,edges.score,p) for p in POWERS}
    check((mat!=mats[0]).nnz==0,'Unweighted graph mismatch')
    total = len(SEEDS)*5*len(POWERS)*len(RATES)
    rows,audits = [],[]
    for seed_id in SEEDS:
        folds = StratifiedKFold(5,shuffle=True,random_state=seed_id)
        for k,(i,j) in enumerate(folds.split(cv,cv.label)):
            fit,val = cv.iloc[i],cv.iloc[j]
            ids = candidate_set(base.index,fit.index,val.index,test,bg)
            query = base.index.get_indexer(ids)
            x,v = features(base,matrix,fit,ids)
            ml = estimator('XGB',params['XGB'],seed).fit(x,fit.label).predict_proba(v)[:,1]
            groups = strata(degree[fit.node],terms[fit.node])
            sizes = {'balanced':len(val),'expanded':len(ids)}
            for p,graph in mats.items():
                scales = {s:[] for s in sizes}
                for rate in RATES:
                    name = f'p{p}_r{rate}'
                    logging.info('seed=%d fold=%d %s',seed_id,k,name)
                    raw,corr,use,it,err = propagate(graph,fit,query,groups,rate,seed_id,k)
                    audits.append(dict(seed=seed_id,fold=k,method=name,steps=it,delta=err))
                    for scope,n in sizes.items():
                        joint = np.where(use[:n],percentile(corr[:n]),percentile(ml[:n]))
                        # 保留原来的度数折减，单独考察转移概率变化的影响。
                        s = fusion(ml[:n],raw[:n],degree[query[:n]],joint,NEW)
                        scales[scope].append(s)
                        y = np.r_[val.label.values,np.zeros(n-len(val),dtype=int)]
                        record = dict(seed=seed_id,fold=k,scope=scope)
                        result = recovery(y,s)
                        if name==BASE:
                            ref = prior.loc[(seed_id,k,scope),FIELDS]
                            np.testing.assert_allclose([result[f] for f in FIELDS],ref.values,
                                                       atol=1e-11,rtol=0)
                        rows.append(dict(**record,method=name,**result))
                        if rate==RATES[-1]:
                            mixed = np.mean(scales[scope],axis=0)
                            rows.append(dict(**record,method=f'p{p}_multi',**recovery(y,mixed)))
                    df = pd.DataFrame(rows)
                    df.to_csv(OUT/'fold_metrics.csv',index=False)
                    pd.DataFrame(audits).to_csv(OUT/'diagnostics.csv',index=False)
                    write_status(OUT,'running',completed=len(audits),total=total,
                                 seconds=perf_counter()-start)
    check(len(df)==450 and np.isfinite(df[FIELDS]).all().all(),'Incomplete results')
    df.groupby(['scope','seed','method'])[FIELDS].mean().to_csv(OUT/'by_seed.csv')
    df.groupby(['scope','method'])[FIELDS].mean().to_csv(OUT/'summary.csv')
    pairs = df.set_index(['scope','seed','fold','method'])[FIELDS]
    delta = pairs - pairs.xs(BASE,level='method').reindex(pairs.index.droplevel('method')).values
    delta.groupby(['scope','method']).mean().to_csv(OUT/'paired_mean.csv')
    (delta>0).groupby(['scope','method']).sum().to_csv(OUT/'win_folds.csv')
    write_status(OUT,'completed',completed=len(audits),total=total,seconds=perf_counter()-start)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(OUT,'running',completed=0)
    try:
        run()
    except Exception as exc:
        logging.exception('Weighted propagation failed')
        write_status(OUT,'failed',error=str(exc))
        raise
