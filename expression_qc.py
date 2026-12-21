"""由已映射的基因表达值产生质控、差异检验及供后续模型使用的输入。"""
import numpy as np
import pandas as pd
from scipy import stats
from prepare import OUT, save

AD = "Alzheimer's disease"


def adjusted(y, design):
    """按基因缺失模式批量拟合 OLS，第二列为 AD 指示变量。"""
    effects = np.empty(len(y))
    p = np.empty(len(y))
    masks, inv = np.unique(np.isfinite(y), axis=0, return_inverse=True)
    for i, mask in enumerate(masks):
        idx = np.flatnonzero(inv.ravel() == i)
        a = design[mask]
        b = y[idx][:, mask].T
        df = len(a) - a.shape[1]
        assert df > 0 and np.linalg.matrix_rank(a) == a.shape[1]
        beta = np.linalg.pinv(a) @ b
        var = np.sum((b - a @ beta)**2, axis=0) / df
        se = np.sqrt(var * np.linalg.inv(a.T @ a)[1,1])
        effects[idx] = beta[1]
        p[idx] = 2 * stats.t.sf(np.abs(beta[1] / se), df)
    return effects, p


def differential(matrix, samples):
    assert matrix.columns.equals(samples.index)
    ad = samples['disease status'].eq(AD).to_numpy(dtype=bool)
    # GEO VALUE 是 log10(test/reference)，先线性换底再计算组间差。
    y = matrix.to_numpy(dtype=float) * np.log2(10)
    a, b = y[:,ad], y[:,~ad]
    out = pd.DataFrame(index=matrix.index)
    for label, group in [('AD',a), ('Control',b)]:
        out[label+'_n'] = np.isfinite(group).sum(axis=1)
        out[label+'_mean_expr'] = np.nanmean(group,axis=1)
    out['log2FC'] = out.AD_mean_expr - out.Control_mean_expr
    out['p_value'] = stats.ttest_ind(a,b,axis=1,equal_var=False,nan_policy='omit').pvalue
    design = np.column_stack([np.ones(len(ad)),ad,samples.age_years-70,
                              samples.gender.eq('female')]).astype(float)
    out['adjusted_log2FC'],out['adjusted_p'] = adjusted(y,design)
    assert np.isfinite(out.values).all()
    for col,name in [('p_value','fdr'),('adjusted_p','adjusted_fdr')]:
        out[name] = stats.false_discovery_control(out[col].values,method='bh')
    out['neg_log10_p'] = -np.log10(out.p_value.clip(lower=np.finfo(float).tiny))
    out['significant'] = out.p_value < .05
    return out


def main():
    samples = pd.read_csv(OUT/'samples.csv',index_col='sample')
    s = samples.loc[samples.included].copy()
    assert s['disease status'].value_counts().to_dict() == {AD:310,'non-demented':157}
    assert set(s.gender) == {'male','female'}
    s['age_years'] = s.age.str.extract(r'^(\d+) yrs$').astype(int)
    matrix = pd.read_pickle(OUT/'expression.pkl')
    assert matrix.columns.equals(s.index) and matrix.index.is_unique
    assert not matrix.T.duplicated().any()
    s['missing_genes'] = matrix.isna().sum()
    s['median_log10'] = matrix.median()
    s['iqr_log10'] = matrix.quantile(.75) - matrix.quantile(.25)
    s['sd_log10'] = matrix.std()
    assert s.sd_log10.gt(0).all()
    save(s.reset_index(),'sample_qc')
    save(s.groupby(['disease status','gender']).age_years.agg(
        ['count','mean','std','min','max']).reset_index(),'cohort')
    de = differential(matrix,s)
    de['probe_count'] = pd.read_csv(OUT/'probe_mapping.csv',dtype={'entrez':str}).entrez.value_counts()
    assert de.probe_count.ge(1).all()
    save(de.reset_index(),'differential_expression')
    save(de[de.significant].reset_index(),'significant_genes')
    # 不生成依赖正例集的 GO 相似度，避免后续评估泄漏。
    u = pd.read_csv(OUT/'gene_universe.csv',dtype={'entrez':str}).set_index('entrez')
    names = pd.read_csv(OUT/'entrez_reference.csv',dtype=str,keep_default_na=False).set_index('GeneID')
    base = u.join(names.Symbol).join(de[['log2FC','neg_log10_p','significant']])
    assert base.has_expression.equals(base.log2FC.notna()) and base.Symbol.notna().all()
    base['significant'] = base.significant.eq(True)
    base[['log2FC','neg_log10_p']] = base[['log2FC','neg_log10_p']].fillna(0)
    save(base.reset_index(),'gene_inputs')
    # 任务书的差异背景只保留原始 p<0.05。全量值另存供敏感性分析。
    features = base[['log2FC','neg_log10_p']].copy()
    features.loc[~base.significant] = 0.0
    assert np.isfinite(features.values).all()
    save(features.reset_index(),'expression_features')
    edges = pd.read_csv(OUT/'ppi_edges.csv',dtype={'a':str,'b':str})
    assert (edges.a < edges.b).all() and not edges.duplicated(['a','b']).any()
    assert edges.score.between(700,1000).all()
    assert set(edges.a)|set(edges.b) == set(u[u.active].index)
    go = pd.read_csv(OUT/'gene_go_bp.csv',dtype=str)
    assert not go.duplicated().any() and go.go_id.str.fullmatch(r'GO:\d{7}').all()
    assert set(go.entrez)&set(u.index) == set(u[u.has_go].index)
    assert u.index.is_unique and not (u.positive & u.negative_pool).any()
    summary = dict(genes=len(de),raw=int(de.significant.sum()),fdr=int((de.fdr<.05).sum()),
                   adjusted_fdr=int((de.adjusted_fdr<.05).sum()),
                   missing=int(matrix.isna().sum().sum()),network_significant=int(base.significant.sum()))
    save(pd.DataFrame([summary]),'expression_summary')
    print(summary)


if __name__ == '__main__':
    main()

