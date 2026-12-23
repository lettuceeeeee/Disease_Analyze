"""仅用已有训练折的留出评分进行稳定性、部分校正与配对比较。"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .features.fusion import read, check, aligned
from .features.network import digest
from .propagation import percentile
from .propagation_cv import RESULTS, FILES, SPLITS, metrics

OUTPUT = RESULTS/'comparison'
LEVELS = [0., .1, .25, .5, .75, 1.]
VARIANTS = ['degree_corrected','joint_corrected']


def load(mode, repeats):
    folder = RESULTS/mode
    status = json.loads((folder/'status.json').read_text())
    check(status['state']=='completed' and status['repeats']==repeats, 'Run incomplete')
    check(all(status['inputs'][f.name]==digest(f) for f in FILES), 'Inputs have changed')
    diag = pd.read_csv(folder/'diagnostics.csv')
    check(len(diag)==25 and diag.max_delta.lt(1e-10).all(), 'Non-converged run')
    cv = read(SPLITS/'cv_go.csv')
    data = aligned(read(folder/'oof.csv'),cv.index)
    pd.testing.assert_frame_equal(data[['valid_fold','label']],cv[['valid_fold','label']])
    return data


def top_weights(values, k=20):
    """边界并列均分剩余席位，防止同分基因按文件顺序入榜。"""
    s = np.asarray(values)
    cut = np.partition(s,-k)[-k]
    return (s>cut).astype(float)+(s==cut)*((k-(s>cut).sum())/(s==cut).sum())


def stability(pilot, full):
    fixed = ['valid_fold','label','degree','RWR','RWR_03','RWR_07','XGB','LR','XGB_RWR','LR_RWR']
    pd.testing.assert_frame_equal(pilot[fixed], full[fixed], check_exact=True)
    rows = []
    for fold,b in full.groupby('valid_fold'):
        a = pilot.loc[b.index]
        methods = [prefix+v for prefix in ('','LR_','XGB_') for v in VARIANTS]
        for method in methods+['partial_degree','partial_joint']:
            x,y = a[method].values,b[method].values
            w1,w2 = top_weights(x),top_weights(y)
            r1,r2 = metrics(b.label,x),metrics(b.label,y)
            rows.append(dict(fold=fold,method=method,spearman=spearmanr(x,y).statistic,
                             overlap20=np.minimum(w1,w2).sum()/20,
                             mae=np.abs(x-y).mean(),auc50=r1['auroc'],auc200=r2['auroc'],
                             delta_auc=r2['auroc']-r1['auroc'],delta_ap=r2['ap']-r1['ap'],
                             delta_hits20=r2['hits20']-r1['hits20']))
    return pd.DataFrame(rows)


def partial(frame):
    """先在折内取中秩百分位，再线性插值；融合模型的分类器权重固定 1/2。"""
    rows = []
    saved = frame[['entrez','valid_fold','label']].copy()
    raw = percentile(frame.RWR)
    for variant in VARIANTS:
        corrected = percentile(frame[variant])
        for carrier in ('RWR','LR','XGB'):
            if carrier=='RWR':
                left,right = raw,corrected
            else:
                # 两端已经执行不可达回退，线性组合时保留各端的回退规则。
                left,right = frame[carrier+'_RWR'].values,frame[carrier+'_'+variant].values
            for weight in LEVELS:
                score = (1-weight)*left+weight*right
                saved[f'{carrier}_{variant}_{weight:g}'] = score
                row = dict(variant=variant,carrier=carrier,weight=weight,
                           **metrics(frame.label,score))
                for key,mask in [('low',frame.degree.between(1,15)),('high',frame.degree.ge(16))]:
                    row[key+'_auroc'] = roc_auc_score(frame.label[mask],score[mask])
                rows.append(row)
    return pd.DataFrame(rows),saved


def counts(rng,y,n):
    """按类别有放回抽取基因。同一重采样的频数向量供所有模型共用。"""
    weights = np.zeros((n,len(y)),dtype=np.int32)
    for label in (0,1):
        mask = y==label
        size = mask.sum()
        weights[:,mask] = rng.multinomial(size,np.full(size,1/size),size=n)
    return weights


def bootstrap_auc(y,score,weights):
    """用加权秩和精确计算每次重采样的 AUROC，相同评分按半分处理。"""
    order = np.argsort(score)
    labels = y[order]
    starts = np.r_[0,1+np.flatnonzero(np.diff(score[order]))]
    w = weights[:,order]
    pos = np.add.reduceat(w*labels,starts,axis=1)
    neg = np.add.reduceat(w*(1-labels),starts,axis=1)
    return (pos*(neg.cumsum(axis=1)-neg*.5)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))


def paired(full, repeats=2000):
    """固定训练所得评分，分折分标签重采样。区间不覆盖模型选择及重新训练的不确定性。"""
    comparisons = [('LR_RWR','LR'),('XGB_RWR','XGB'),('XGB_RWR','RWR'),
                   ('XGB_RWR','RWR_07'),('XGB_joint_corrected','XGB_RWR')]
    # 探索性比较：同一训练集已用于观察权重曲线，不能作独立验证。
    for candidate in ('partial_degree','partial_joint'):
        comparisons.extend((candidate, baseline) for baseline in ('XGB','RWR_07','XGB_RWR'))
    comparisons.append(('partial_joint','partial_degree'))
    names = sorted(set(x for pair in comparisons for x in pair))
    rng = np.random.default_rng(42)
    samples, original = [], []
    for _,df in full.groupby('valid_fold'):
        y = df.label.to_numpy()
        w = counts(rng,y,repeats)
        samples.append({m:bootstrap_auc(y,df[m].to_numpy(),w) for m in names})
        original.append({m:roc_auc_score(y,df[m]) for m in names})
    rows = []
    for a,b in comparisons:
        observed = np.array([v[a]-v[b] for v in original])
        delta = np.mean([v[a]-v[b] for v in samples],axis=0)
        lo,hi = np.quantile(delta,[.025,.975])
        rows.append(dict(model=a,reference=b,repeats=repeats,win_folds=int((observed>0).sum()),
                         delta_auroc=observed.mean(),lower95=lo,upper95=hi))
    return pd.DataFrame(rows)


def main():
    pilot,full = load('pilot',50),load('full',200)
    for frame in (pilot, full):
        for mode in ('degree','joint'):
            frame['partial_'+mode] = .5*(frame.XGB_RWR + frame[f'XGB_{mode}_corrected'])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    changes = stability(pilot,full)
    changes.to_csv(OUTPUT/'stability_folds.csv',index=False)
    comparisons = changes.drop(columns='fold').groupby('method').mean()
    comparisons.to_csv(OUTPUT/'stability.csv')
    print(comparisons.round(5).to_string())
    results, oof = [], []
    for k,df in full.groupby('valid_fold'):
        table,preds = partial(df.reset_index())
        results.append(table.assign(fold=k))
        oof.append(preds)
    scores = pd.concat(results)
    scores.to_csv(OUTPUT/'partial_folds.csv',index=False)
    merged = pd.concat(oof).set_index('entrez')
    merged.to_csv(OUTPUT/'partial_oof.csv')
    for mode in ('degree','joint'):
        np.testing.assert_allclose(full['partial_'+mode],merged.loc[full.index,f'XGB_{mode}_corrected_0.5'])
    summary = scores.drop(columns='fold').groupby(['carrier','variant','weight']).mean()
    summary['auroc_sd'] = scores.groupby(['carrier','variant','weight']).auroc.std()
    summary.to_csv(OUTPUT/'partial.csv')
    print(summary[['auroc','ap','low_auroc','high_auroc']].round(5).to_string())
    differences = paired(full)
    differences.to_csv(OUTPUT/'paired_auc.csv',index=False)
    print(differences.round(5).to_string(index=False))


if __name__=='__main__':
    main()
