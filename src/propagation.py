"""无权无向网的重启随机游走，以及训练折内的条件置换参照。"""
import numpy as np
from scipy import sparse
from scipy.stats import rankdata


def transition(n, a, b):
    """返回列随机转移矩阵。孤点自环只用于传播，不改变拓扑特征。"""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if np.any(a == b) or a.shape != b.shape:
        raise ValueError("Loops or mismatched endpoints")
    mat = sparse.csr_matrix((np.ones(2 * len(a)), (np.r_[a,b], np.r_[b,a])), shape=(n,n))
    if mat.nnz != 2 * len(a):
        raise ValueError("Duplicate edge")
    degree = mat.indptr[1:] - mat.indptr[:-1]
    mat = mat + sparse.diags((degree == 0).astype(float), format='csr')
    mat.data /= np.maximum(1, degree[mat.indices])
    np.testing.assert_allclose(np.asarray(mat.sum(axis=0)), 1., atol=1e-12, rtol=0)
    return mat, degree


def walk(mat, seeds, restart=.5, tol=1e-10, max_iter=500):
    """各列独立传播，所有列的相邻迭代 L1 变化均低于 tol 时才返回。"""
    if not 0 < restart <= 1:
        raise ValueError("Bad restart rate")
    start = np.asarray(seeds, dtype=float)
    if start.ndim != 2 or np.any(start < 0) or not (start.sum(axis=0)>0).all():
        raise ValueError("Expected nonempty seed columns")
    start = start / start.sum(axis=0)
    p = start
    for step in range(1, max_iter+1):
        nxt = (1-restart)*(mat @ p) + restart*start
        delta = np.abs(nxt-p).sum(axis=0).max()
        if delta < tol:
            np.testing.assert_allclose(nxt.sum(axis=0), 1., atol=1e-10, rtol=0)
            if not np.isfinite(nxt).all() or nxt.min() < 0:
                raise ArithmeticError("Invalid probability mass")
            return nxt, step, float(delta)
        p = nxt
    raise RuntimeError("RWR did not converge")


def strata(degree, terms=None):
    """0、1–4、5–15、16–63、64 以上。分箱边界不依赖验证样本。"""
    cuts = [1,5,16,64]
    bins = np.digitize(degree, cuts)
    return bins if terms is None else 5*bins + np.digitize(terms, cuts)


def seed_batches(n, train, labels, groups, rng, repeats, batch=32):
    """在每个训练层内洗牌，精确保留该层正例数。不接受验证标签。"""
    if len(np.unique(train)) != len(train) or not np.isin(labels,[0,1]).all():
        raise ValueError("Invalid fit rows")
    for offset in range(0,repeats,batch):
        width = min(batch,repeats-offset)
        seeds = np.zeros((n,width))
        for group in np.unique(groups):
            mask = groups == group
            copies = np.repeat(labels[mask,None],width,axis=1)
            seeds[train[mask]] = rng.permuted(copies,axis=0)
        yield seeds


def calibrated(mat, train, labels, query, groups, actual, rng, repeats):
    """只在留出基因处累计参照分布的中秩百分位，不存储全量传播矩阵。"""
    if repeats<1 or np.intersect1d(train,query).size:
        raise ValueError("Invalid held-out fold")
    fixed = 0
    frozen = 0
    for group in np.unique(groups):
        y = labels[groups==group]
        if y.min()==y.max():
            frozen += 1
            fixed += int(y.sum())
    wins = np.zeros(len(query))
    reached = actual > 0
    steps, errors = [], []
    for seeds in seed_batches(mat.shape[0],train,labels,groups,rng,repeats):
        scores, it, delta = walk(mat,seeds)
        ref = scores[query]
        reached |= (ref > 0).any(axis=1)
        # 忽略浮点迭代造成的微小差异；不可达零分与非零分仍区分。
        tie = np.isclose(ref,actual[:,None],rtol=1e-8,atol=0.)
        wins += ((ref < actual[:,None]) & ~tie).sum(axis=1) + .5*tie.sum(axis=1)
        steps.append(it)
        errors.append(delta)
    info = dict(layers=len(np.unique(groups)), frozen_layers=frozen,
                fixed_seeds=fixed, fixed_fraction=float(fixed/labels.sum()),
                max_steps=max(steps), max_delta=max(errors))
    return wins/repeats, reached, info


def percentile(scores):
    return (rankdata(scores, method='average')-.5)/len(scores)


def fuse(model, network, usable):
    """同一候选集合的中秩百分位等权融合，无传播信息时回退。"""
    ml = percentile(model)
    return np.where(usable, .5*(ml+percentile(network)), ml)
