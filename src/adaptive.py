"""开发集内负例集成与折外学习融合权重。不会读取独立测试标签。"""
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from sklearn.model_selection import StratifiedKFold

from .baselines import estimator, write_status
from .features.fusion import ROOT, DATA, check
from .features.network import digest, write_json
from .propagation import strata, percentile
from .recovery import prepare, candidate_set, features, recovery
from .refine import SEEDS, NEW, fusion
from .weighted import weighted_transition, propagate, FIELDS, OUT as PRIOR

OUT = ROOT/'results/adaptive'
BAGS = 10
INNER = 4
CHANNELS = ['xgb', 'propagation', 'joint', 'one_hop']
METHODS = ['seven', 'seven_bag', 'weighted', 'bag_fixed', 'global', 'adaptive', 'adaptive_local']
GROUPS = ['isolated','low','high']


def bootstrap_indices(y, rng):
    """保留所有正例，训练负例有放回抽取原数量。每个子模型沿用本折类别规模。"""
    y = np.asarray(y)
    check(set(y)=={0,1},'Invalid training labels')
    idx = np.arange(len(y))
    neg = idx[y==0]
    idx[neg] = rng.choice(neg, size=len(neg), replace=True)
    return idx


def components(data, graph, fit, ids, seed, stream, extra_bags=(), fitted_bags=None):
    """当前拟合集唯一决定参考正例和置换池。仅 XGB 在拟合集内重抽负例。"""
    _,degree,terms,_,model_seed,base,matrix,test,_,_,params = data
    # 最终导出时仅允许完整开发集拟合后对测试 ID 打分，开发折仍拒绝测试 ID。
    final_export = fitted_bags is not None and fit[['node','label']].equals(data[3][['node','label']])
    check((ids.intersection(test).empty or final_export) and fit.index.intersection(test).empty
          and fit.index.intersection(ids).empty, 'Forbidden gene')
    query = base.index.get_indexer(ids)
    check((query>=0).all() and ids.is_unique,'Unknown or duplicate candidate')
    x,v = features(base,matrix,fit,ids)
    labels = fit.label.to_numpy()
    rng = np.random.default_rng([seed,stream,73])
    predictions = []
    check(all(n>=1 for n in extra_bags),'Invalid ensemble size')
    for i in range(max((BAGS,*extra_bags))+1):
        idx = np.arange(len(fit)) if i==0 else bootstrap_indices(labels,rng)
        clf = estimator('XGB',params['XGB'],model_seed)
        clf.fit(x.iloc[idx],labels[idx])
        predictions.append(clf.predict_proba(v)[:,1])
        if i and fitted_bags is not None:
            fitted_bags.append(clf)
    groups = strata(degree[fit.node],terms[fit.node])
    raw,corr,use,steps,err = propagate(graph,fit,query,groups,.5,seed,stream)
    # 一跳信号只计当前拟合正例的直接邻居。转移矩阵的非零模式表示原图邻接关系。
    pos = fit.node.to_numpy()[labels==1]
    neighbors = graph[query][:,pos].getnnz(axis=1)
    table = pd.DataFrame(dict(single=predictions[0],bag=np.mean(predictions[1:BAGS+1],axis=0,dtype=float),
                              raw=raw,corr=corr,usable=use,degree=degree[query],neighbors=neighbors),
                         index=ids)
    for n in extra_bags:
        table[f'bag_{n}'] = np.mean(predictions[1:n+1],axis=0,dtype=float)
    check(np.isfinite(table.to_numpy(dtype=float)).all() and (neighbors<=degree[query]).all(),
          'Bad features')
    return table, dict(stream=stream,n_fit=len(fit),n_query=len(ids),steps=steps,delta=err)


def channels(frame):
    """用正态分位变换保留极端排名的差异。网络缺失时用中性值，孤点另拟合截距。"""
    deg = frame.degree.to_numpy()
    scale = np.sqrt(np.maximum(deg,1))
    raw = frame.raw.to_numpy()
    ranked = np.column_stack([
        percentile(frame.bag),
        np.where(raw>0,percentile(raw/scale),.5),
        np.where(frame.usable,percentile(frame['corr']),.5),
        np.where(deg>0,percentile(frame.neighbors.to_numpy()/scale),.5)])
    return ndtri(ranked), np.digitize(deg,[1,16])


def learn(z, band, y, groups, shrink=10):
    """分组逻辑融合。限制各分量系数非负，向全组平均系数收缩以稳定小样本组。"""
    z, y = np.asarray(z), np.asarray(y)
    b = np.asarray(band) if groups>1 else np.zeros(len(y),dtype=int)
    design = np.column_stack([np.ones(len(y)),z])
    width = design.shape[1]
    def objective(flat):
        w = flat.reshape(groups,width)
        logits = (design*w[b]).sum(axis=1)
        error = expit(logits)-y
        avg_diff = w-w.mean(axis=0)
        loss = (np.logaddexp(0,logits)-y*logits).sum()
        loss += .5*(w**2).sum()+(.5*shrink)*(avg_diff**2).sum()
        grad = w+shrink*avg_diff
        np.add.at(grad,b,error[:,None]*design)
        return loss,grad.ravel()
    bounds = ([(None,None)]+[(0,None)]*(width-1))*groups
    result = minimize(objective,np.zeros(groups*width),jac=True,method='L-BFGS-B',bounds=bounds)
    check(result.success and np.isfinite(result.x).all(),str(result.message))
    return result.x.reshape(groups,width)


def apply_weights(z, band, weights):
    b = band if len(weights)>1 else np.zeros(len(z),dtype=int)
    return weights[b,0]+(z[:,:weights.shape[1]-1]*weights[b,1:]).sum(axis=1)


def inner_splits(fit, seed, k):
    """外折训练样本再次分层划分，学习权重时每个样本只使用自己的折外分数。"""
    folds = StratifiedKFold(INNER,shuffle=True,random_state=seed*100+k)
    return folds.split(fit,fit.label)


def fit_weights(data, graph, fit, seed, k, audits):
    z = np.full((len(fit),4),np.nan)
    band = np.full(len(fit),-1)
    for j,(a,b) in enumerate(inner_splits(fit,seed,k)):
        check(np.isnan(z[b]).all(), 'Repeated inner predictions')
        frame,info = components(data,graph,fit.iloc[a],fit.index[b],seed,10+INNER*k+j)
        z[b],band[b] = channels(frame)
        audits.append(dict(seed=seed,fold=k,**info))
        logging.info('seed %d fold %d inner %d complete',seed,k,j)
    check(np.isfinite(z).all() and (band>=0).all(),'Missing inner predictions')
    y = fit.label.to_numpy()
    return {'global':learn(z[:,:3],band,y,1), 'adaptive':learn(z[:,:3],band,y,3),
            'adaptive_local':learn(z,band,y,3)}


def predict(table, weights):
    z,band = channels(table)
    results = {'seven':table.single.values,'seven_bag':table.bag.values}
    for key,ml in [('weighted',table.single.values),('bag_fixed',table.bag.values)]:
        joint = np.where(table.usable,percentile(table['corr']),percentile(ml))
        results[key] = fusion(ml,table.raw.values,table.degree.values,joint,NEW)
    for key,w in weights.items():
        results[key] = apply_weights(z,band,w)
    return results


def summarize(df):
    idx = ['scope','seed','fold','method']
    check(not df.duplicated(idx).any() and set(df.method)==set(METHODS)
          and np.isfinite(df[FIELDS]).all().all(),'Bad metrics')
    df.groupby(['scope','seed','method'])[FIELDS].mean().to_csv(OUT/'by_seed.csv')
    summary = df.groupby(['scope','method'])[FIELDS].mean()
    summary.to_csv(OUT/'summary.csv')
    paired = []
    for scope,group in df.groupby('scope'):
        ref = group[group.method=='weighted'].set_index(['seed','fold'])[FIELDS]
        for name,part in group.groupby('method'):
            diff = part.set_index(['seed','fold'])[FIELDS]-ref
            for metric in FIELDS:
                d = diff[metric]
                paired.append(dict(scope=scope,method=name,metric=metric,delta=d.mean(),
                                   wins=(d>0).sum(),ties=(d==0).sum(),losses=(d<0).sum(),
                                   min=d.min(),max=d.max()))
    pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)


def run():
    start = perf_counter()
    prior_file = PRIOR/'fold_metrics.csv'
    prior = pd.read_csv(prior_file).query("method=='p1_r0.5'").set_index(['scope','seed','fold'])
    check(len(prior)==30 and prior.index.is_unique,'Missing previous folds')
    data = prepare()
    _,_,_,cv,_,base,_,test,bg,_,_ = data
    edges = pd.read_csv(DATA/'ppi_edges.csv',dtype={'a':str,'b':str})
    graph = weighted_transition(len(base),base.index.get_indexer(edges.a),
                                base.index.get_indexer(edges.b),edges.score,1)
    write_json(OUT/'design.json',dict(seeds=SEEDS,outer=5,inner=INNER,bags=BAGS,
               power=1,restart=.5,permutations=200,methods=METHODS,primary='balanced AUROC',
               secondary=['balanced AUPRC','balanced AP','expanded AP','expanded Hits@20'],
               prior_sha256=digest(prior_file)))
    rows, audits, coefficients = [],[],[]
    for seed in SEEDS:
        folds = StratifiedKFold(5,shuffle=True,random_state=seed)
        for k,(i,j) in enumerate(folds.split(cv,cv.label)):
            logging.info('seed %d fold %d starting',seed,k)
            fit,val = cv.iloc[i],cv.iloc[j]
            ids = candidate_set(base.index,fit.index,val.index,test,bg)
            table,info = components(data,graph,fit,ids,seed,k)
            audits.append(dict(seed=seed,fold=k,**info))
            logging.info('seed %d fold %d predictors complete',seed,k)
            weights = fit_weights(data,graph,fit,seed,k,audits)
            for name,w in weights.items():
                for g,vec in enumerate(w):
                    coefficients.append(dict(seed=seed,fold=k,method=name,
                        group=GROUPS[g] if len(w)>1 else 'all',intercept=vec[0],
                        **dict(zip(CHANNELS,vec[1:]))))
            for scope,n in [('balanced',len(val)),('expanded',len(ids))]:
                y = np.r_[val.label.values,np.zeros(n-len(val),dtype=int)]
                scores = predict(table.iloc[:n],weights)
                for method,s in scores.items():
                    stats = recovery(y,s)
                    if method=='weighted':
                        ref = prior.loc[(scope,seed,k),FIELDS]
                        np.testing.assert_allclose([stats[f] for f in FIELDS],ref.values,
                                                   rtol=0,atol=1e-11)
                    rows.append(dict(seed=seed,fold=k,scope=scope,method=method,**stats))
                pd.DataFrame(scores,index=ids[:n]).to_csv(OUT/f'{scope}_{seed}_{k}.csv',index_label='entrez')
            df = pd.DataFrame(rows)
            df.to_csv(OUT/'fold_metrics.csv',index=False)
            pd.DataFrame(audits).to_csv(OUT/'diagnostics.csv',index=False)
            pd.DataFrame(coefficients).to_csv(OUT/'coefficients.csv',index=False)
            write_status(OUT,'running',completed=len(audits)//(INNER+1),total=15,seconds=perf_counter()-start)
    check(len(df)==15*2*len(METHODS) and len(audits)==75,'Incomplete run')
    summarize(df)
    write_status(OUT,'completed',completed=15,total=15,seconds=perf_counter()-start)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=OUT/'run.log',level=logging.INFO,format='%(asctime)s %(message)s')
    write_status(OUT,'running',completed=0,total=15)
    try:
        run()
    except Exception as exc:
        logging.exception('Adaptive fusion failed')
        write_status(OUT,'failed',error=str(exc))
        raise
