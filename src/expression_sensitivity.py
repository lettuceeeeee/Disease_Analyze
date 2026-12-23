"""只替换表达特征，固定原网格选出的超参数和样本折次。"""
import json
import numpy as np
import pandas as pd

from .baselines import inputs, evaluate, METRICS, INPUTS
from .features.fusion import ROOT, DATA, EXPR, read, check
from .features.network import digest
from .propagation_cv import TUNED

OUTPUT = ROOT/'results/expression_sensitivity'
VERSIONS = {
    'raw':('log2FC','p_value','p_value'),
    'absolute':('log2FC','p_value','p_value'),
    'fdr_mask':('log2FC','p_value','fdr'),
    'age_sex':('adjusted_log2FC','adjusted_p','adjusted_p'),
    'age_sex_fdr':('adjusted_log2FC','adjusted_p','adjusted_fdr')
}


def expression(de, mode):
    effect, p, mask = VERSIONS[mode]
    check(de[p].between(0,1).all() and de[mask].between(0,1).all(), 'Invalid p')
    out = pd.DataFrame({'log2FC':de[effect], 'neg_log10_p':-np.log10(
        de[p].clip(lower=np.finfo(float).tiny))})
    if mode=='absolute':
        out['log2FC'] = out.log2FC.abs()
    return out.where(de[mask]<.05,0.,axis=0)


def main():
    status = json.loads((TUNED/'status.json').read_text())
    check(status['state']=='completed' and all(status['inputs'][p.name]==digest(p)
          for p in INPUTS),'Stale baseline')
    best = pd.read_csv(TUNED/'summary.csv').set_index('model')
    data = inputs()
    de = read(DATA/'differential_expression.csv')
    tables, oof = [], []
    for mode in VERSIONS:
        expr = expression(de,mode)
        def replace(frame):
            values = expr.reindex(frame.index,fill_value=0.)
            if mode=='raw':
                np.testing.assert_allclose(frame[EXPR],values,atol=1e-10)
            return frame.assign(**{col:values[col] for col in EXPR})
        folds = [(replace(x),y,replace(v),w) for x,y,v,w in data[0]]
        for name in ['LR','XGB']:
            params = json.loads(best.loc[name,'params'])
            table,pred = evaluate(name,params,(folds,*data[1:]),status['seed'])
            if mode=='raw':
                np.testing.assert_allclose(table[METRICS].mean().values,
                    best.loc[name,METRICS].to_numpy(float),atol=1e-9)
            tables.append(table.assign(model=name,version=mode))
            oof.append(pred.assign(model=name,version=mode))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    result = pd.concat(tables)
    result.to_csv(OUTPUT/'fold_metrics.csv',index=False)
    pd.concat(oof).to_csv(OUTPUT/'oof.csv',index=False)
    summary = result.groupby(['model','version'])[METRICS].mean()
    summary.to_csv(OUTPUT/'summary.csv')
    print(summary[['auroc','ap']].round(5))


if __name__=='__main__':
    main()
