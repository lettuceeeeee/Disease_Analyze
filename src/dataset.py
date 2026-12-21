"""构建固定抽样、独立测试集与交叉验证专用 GO 特征。"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold, train_test_split
import yaml
from .features.go_similarity import incidence, fold_scores

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
FEATURES = ROOT / 'data/features'
SPLITS = ROOT / 'data/splits'


def split(u, seed, fraction, folds):
    pos = u.index[u.positive].to_numpy()
    pool = u.index[u.negative_pool].to_numpy()
    if not u.entrez.is_unique or np.intersect1d(pos,pool).size:
        raise ValueError('Ambiguous gene labels')
    neg = np.random.default_rng(seed).choice(pool, len(pos), replace=False)
    labels = u.positive.loc[np.r_[pos, neg]].astype(int).rename('label')
    train, test = train_test_split(labels.index.to_numpy(), test_size=fraction,
                                   stratify=labels, random_state=seed)
    fit = labels.loc[train]
    valid_fold = pd.Series(-1, index=train, name='valid_fold')
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (_, valid) in enumerate(cv.split(train,fit)):
        valid_fold.loc[train[valid]] = k
    assert valid_fold.ge(0).all() and not np.intersect1d(train,test).size
    return fit, labels.loc[test], valid_fold


def main():
    cfg = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))
    u = pd.read_csv(DATA/'gene_universe.csv', dtype={'entrez':str})
    ids = pd.Index(u.entrez)
    pairs = pd.read_csv(DATA/'gene_go_bp.csv', dtype=str)
    matrix, terms = incidence(ids, pairs)
    counts = np.diff(matrix.indptr)
    assert np.array_equal(counts > 0, u.has_go)
    train, test, fold = split(u,cfg['seed'],cfg['test_fraction'],cfg['folds'])
    cv = pd.concat([u.loc[train.index,['entrez']],train,fold],axis=1)
    # 每列仅适用于对应验证折，切勿把多列同时送入分类器。
    for k in range(cfg['folds']):
        fit = train[fold != k]
        cv[f'go_fold_{k}'] = fold_scores(matrix,fit,train.index)
        print('fold', k, 'references', fit.sum(), 'validation', (fold==k).sum())
    labels = pd.concat([train,test])
    outer = pd.DataFrame({'entrez':ids[labels.index], 'label':labels.values,
                          'split':np.where(labels.index.isin(train.index),'train','test'),
                          'go_similarity':fold_scores(matrix,train,labels.index)})
    for values in [cv.filter(like='go_fold_').values,outer.go_similarity.values]:
        assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    FEATURES.mkdir(exist_ok=True,parents=True)
    SPLITS.mkdir(exist_ok=True,parents=True)
    sparse.save_npz(FEATURES/'go_incidence.npz',matrix)
    pd.DataFrame({'entrez':ids,'term_count':counts}).to_csv(
        FEATURES/'go_gene_index.csv',index=False)
    terms.to_frame(index=False).to_csv(FEATURES/'go_term_index.csv',index=False)
    cv.to_csv(SPLITS/'cv_go.csv',index=False)
    outer.to_csv(SPLITS/'outer_go.csv',index=False)
    print(matrix.shape, matrix.nnz)
    print(pd.crosstab(outer.split,outer.label))
    print(pd.crosstab(cv.valid_fold,cv.label))


if __name__ == '__main__':
    main()
