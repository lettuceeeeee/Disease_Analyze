"""按 Entrez ID 合并特征。只用训练集生成探索性统计。"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from .network import COLUMNS, DATA, OUT, ROOT, digest

SPLITS = ROOT / 'data/splits'
TABLES = ROOT / 'results/tables'
EXPR = ['log2FC', 'neg_log10_p']
BASE = COLUMNS + EXPR
MODEL = BASE + ['go_similarity']


def read(path):
    df = pd.read_csv(path, dtype={'entrez': str}).set_index('entrez')
    if not df.index.is_unique or df.index.hasnans or not df.index.str.fullmatch('[1-9][0-9]*').all():
        raise ValueError(f'Invalid gene ID in {path}')
    return df


def aligned(df, ids):
    if not df.index.is_unique or not ids.is_unique or set(df.index) != set(ids):
        raise ValueError('Gene sets disagree')
    return df.loc[ids]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fuse(u, net, exp, outer, cv):
    ids = u.index
    expected = u[EXPR].where(u.significant, 0., axis=0)
    exp = aligned(exp, ids)[EXPR]
    np.testing.assert_allclose(exp, expected, atol=1e-12, rtol=1e-12)
    base = aligned(net, ids)[COLUMNS].join(exp, validate='one_to_one')
    check(np.isfinite(base.values).all(), 'Nonfinite base feature')
    check(base[COLUMNS].ge(0).all().all() and base[COLUMNS].le(1).all().all()
          and base.neg_log10_p.ge(0).all(), 'Invalid feature range')
    check(base.degree_centrality.gt(0).equals(u.active), 'Inactive nodes disagree')
    check(outer.index.is_unique and outer.index.isin(ids).all(), 'Unknown or duplicate sample')
    check(set(outer.split) == {'train','test'} and set(outer.label) == {0,1}, 'Bad split')
    check(set(outer.index[outer.label.eq(1)]) == set(ids[u.positive]), 'Positive mismatch')
    check(u.loc[outer.index[outer.label.eq(0)],'negative_pool'].all(), 'Negative mismatch')
    train = outer.index[outer.split.eq('train')]
    cv = aligned(cv, train)
    check(cv.label.equals(outer.loc[train,'label']), 'CV label mismatch')
    check(set(cv.valid_fold)==set(range(5)), 'Invalid folds')
    for x in (outer[['go_similarity']], cv[[f'go_fold_{k}' for k in range(5)]]):
        check(np.isfinite(x.values).all() and x.ge(0).all().all() and x.le(1).all().all(),
              'Invalid GO similarity')
        check(x.loc[~u.loc[x.index,'has_go']].eq(0).all().all(), 'Unannotated GO score')
    features = base.loc[outer.index].join(outer[['go_similarity','label']], validate='one_to_one')
    return base, features, train


def cv_fold(base, cv, k):
    """每折返回 X_train, y_train, X_valid, y_valid，禁止使用外层 GO 列。"""
    x = base.loc[cv.index,BASE].copy()
    x['go_similarity'] = cv[f'go_fold_{k}']
    val = cv.valid_fold.eq(k)
    check(val.any() and (~val).any(), 'Empty fold')
    return x.loc[~val], cv.label.loc[~val], x.loc[val], cv.label.loc[val]


def compare(frame, labels):
    """正例相对负例的 Cliff's delta，平局计零。BH 在本表内校正。"""
    labels = labels.loc[frame.index]
    rows = []
    for name, col in frame.astype(float).items():
        pos, neg = col[labels.eq(1)], col[labels.eq(0)]
        u, p = stats.mannwhitneyu(pos, neg, alternative='two-sided', method='asymptotic')
        rows.append(dict(feature=name, positive_mean=pos.mean(), negative_mean=neg.mean(),
                         positive_median=pos.median(), negative_median=neg.median(),
                         U=u, cliffs_delta=2*u/(len(pos)*len(neg))-1, p_value=p))
    table = pd.DataFrame(rows).set_index('feature')
    table['q_bh'] = stats.false_discovery_control(table.p_value.to_numpy())
    return table


def diagnostics(x, labels, aux):
    """仅传入训练行。将注释缺失、阈值置零和实际零值分开记录。"""
    summary = x.describe().T
    summary['skew'] = x.skew()
    summary['excess_kurtosis'] = x.kurt()
    summary['zero_rate'] = x.eq(0).mean()
    missing = pd.DataFrame({'missing':x.isna().sum(), 'zeros':x.eq(0).sum(),
                            'zero_rate':summary.zero_rate})
    missing['source_absent'] = 0
    missing.loc[EXPR,'source_absent'] = (~aux.has_expression).sum()
    missing.loc['go_similarity','source_absent'] = (~aux.has_go).sum()
    missing['filtered_out'] = 0
    missing.loc[EXPR,'filtered_out'] = (aux.has_expression & ~aux.significant).sum()
    missing['isolates'] = 0
    missing.loc[COLUMNS,'isolates'] = (~aux.active).sum()
    missing['other_zeros'] = missing.zeros - missing[['source_absent','filtered_out','isolates']].sum(axis=1)
    check(missing.other_zeros.ge(0).all(), 'Inconsistent zero counts')
    return {'feature_statistics':summary, 'feature_missingness':missing,
            'feature_group_comparison':compare(x,labels),
            'feature_correlation':x.corr(method='spearman'),
            'annotation_bias':compare(aux,labels)}


def main():
    check(json.loads((OUT/'network_status.json').read_text())['state']=='completed','Network incomplete')
    for filename, expected in json.loads((OUT/'network_summary.json').read_text())['outputs'].items():
        check(digest(OUT/filename)==expected, 'Network output changed')
    u = read(DATA/'gene_inputs.csv')
    outer, cv = read(SPLITS/'outer_go.csv'), read(SPLITS/'cv_go.csv')
    base, features, train = fuse(u, read(OUT/'network_features.csv'),
                                 read(DATA/'expression_features.csv'), outer, cv)
    aux = u[['active','has_go','has_expression','significant']].copy()
    aux['degree'] = aligned(read(OUT/'network_nodes.csv'),u.index).degree
    aux['term_count'] = aligned(read(OUT/'go_gene_index.csv'),u.index).term_count
    check(aux.term_count.gt(0).equals(aux.has_go), 'GO counts disagree')
    rows = {}
    def record(name,y):
        rows[name] = dict(total=len(y), positive=int(y.sum()), negative=int(len(y)-y.sum()))
    for name, group in outer.groupby('split'):
        record(name,group.label)
    for k in range(5):
        fit,y,val,v = cv_fold(base,cv,k)
        check(fit.index.intersection(val.index).empty and len(y)+len(v)==len(train),'Fold overlap')
        record(f'fold_{k}_train',y)
        record(f'fold_{k}_valid',v)
    reports = diagnostics(features.loc[train,MODEL],features.loc[train,'label'],aux.loc[train])
    reports['dataset_summary'] = pd.DataFrame.from_dict(rows, orient='index')
    TABLES.mkdir(parents=True,exist_ok=True)
    for name, table in reports.items():
        check(np.isfinite(table.values).all(), f'Nonfinite statistic in {name}')
        table.to_csv(TABLES/f'{name}.csv',index_label='split' if name=='dataset_summary' else 'feature')
    for name,table in [('base_features',base),('features',features)]:
        path = OUT/f'{name}.csv'
        tmp = path.with_suffix('.tmp')
        table.to_csv(tmp)
        pd.testing.assert_frame_equal(read(tmp), table, atol=1e-12, rtol=1e-12)
        tmp.replace(path)
    print(base.shape,features.shape)
    print(reports['feature_group_comparison'][['cliffs_delta','q_bh']])
    print(reports['annotation_bias'][['positive_mean','negative_mean']])
    print(reports['feature_correlation'].where(np.triu(np.ones((7,7)),1).astype(bool))
          .stack().abs().nlargest(3))


if __name__ == '__main__':
    main()
