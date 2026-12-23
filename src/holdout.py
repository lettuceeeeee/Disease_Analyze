"""先冻结方案，再保存无标签预测，最后一次性评价既定外层测试集。"""
import argparse
import json
import logging
import os
import pickle
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from .baselines import estimator, metrics, write_status
from .correction_analysis import bootstrap_auc, counts
from .features.fusion import MODEL, ROOT, SPLITS, check, read
from .features.network import digest, write_json
from .propagation import percentile
from .propagation_cv import run_fold
from .recovery import OUTPUT as RECOVERY, SOURCES, combine, features, prepare

OUT = ROOT / 'results/holdout'
PLAN = OUT / 'protocol.json'
OUTER = SPLITS / 'outer_go.csv'
COURSE = ['LR', 'RF', 'SVM', 'XGB']
MAIN = 'XGB_partial_joint'
REFERENCES = ['XGB_RWR', 'XGB', 'RF', 'SVM', 'LR', 'RWR', 'RWR_07',
              'XGB_partial_degree', 'XGB_joint_corrected', 'LR_partial_joint']
SEED, REPEATS, BOOT = 42, 200, 5000
PARAMS = {
    'LR': dict(C=100),
    'RF': dict(n_estimators=500, max_features='sqrt', min_samples_leaf=15, max_depth=None),
    'SVM': dict(C=100, gamma=.01),
    'XGB': dict(learning_rate=.1, max_depth=2, min_child_weight=5, n_estimators=300),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def protocol():
    # 哈希按原始字节计算，预测前不解析外层标签。
    status = json.loads((RECOVERY / 'status.json').read_text())
    check(status['state'] == 'completed' and all(
        digest(p) == status['inputs'][str(p.relative_to(ROOT))] for p in SOURCES),
        'Development inputs changed')
    code = [ROOT/'src'/f'{m}.py' for m in (
        'holdout', 'baselines', 'propagation', 'propagation_cv', 'recovery',
        'correction_analysis', 'features/fusion', 'features/network', 'features/go_similarity')]
    return dict(
        inputs=hashes(SOURCES), code=hashes(code), python=platform.python_version(),
        versions={m: version(m) for m in ['numpy','pandas','scipy','scikit-learn','xgboost']},
        train=4624, test=1982, positive_seeds=2312, seed=SEED, features=MODEL,
        params=PARAMS, course=COURSE, selection='max test AUROC, then AP, then course order',
        propagation=dict(restart=.5, sensitivity=[.3,.7], permutations=REPEATS,
                         rng=[SEED,5,'0 degree / 1 joint'], cuts=[1,5,16,64],
                         reference='fit rows only, degree and GO BP count strata'),
        fusion='0.5 raw fusion + 0.5 corrected fusion; each averages midrank percentiles '
               'and falls back to classifier percentile if unavailable',
        primary=dict(model=MAIN, reference=REFERENCES[0], metric='AUROC difference'),
        secondary=REFERENCES[1:], bootstrap=dict(n=BOOT, seed=SEED, quantiles=[.025,.975],
            method='paired, stratified by class, fixed scores; secondary intervals descriptive'),
        metrics=['auroc','ap','trapezoidal auprc','hits20','precision20','recall20',
                 'precision','recall','f1','confusion matrix'],
        decisions='all scores: midrank percentile >= 0.5, ties kept together; '
                  'also report course classifiers at probability >= 0.5 or SVM margin >= 0',
        strata=['degree 0','degree 1-15','degree >=16'], diagnostics=['degree','go_count'],
        note='Fixed transductive graph. No threshold search or refitting after evaluation.')


def freeze():
    spec = protocol()
    OUT.mkdir(parents=True, exist_ok=True)
    check(not any(OUT.iterdir()), 'Refusing to overwrite an existing experiment')
    with PLAN.open('x', encoding='utf8') as f:
        json.dump(dict(frozen_utc=now(), **spec), f, indent=2)
    (OUT/'protocol.sha256').write_text(digest(PLAN), encoding='ascii')
    print('Frozen', digest(PLAN))


def verify():
    key = (OUT/'protocol.sha256').read_text(encoding='ascii')
    check(digest(PLAN) == key, 'Plan checksum changed')
    spec = json.loads(PLAN.read_text())
    spec.pop('frozen_utc')
    check(spec == protocol(), 'Plan, data, code or runtime changed')
    return key


def score(model, name, x):
    if name == 'SVM':
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def predict():
    mat, deg, terms, cv, seed, base, matrix, test, _, _, params = prepare()
    fit = cv[['node','label']]
    check(seed == SEED and params.to_dict() == PARAMS, 'Training settings changed')
    check(len(fit) == 4624 and fit.label.sum() == 2312 and set(fit.label)=={0,1}
          and test.is_unique and len(test)==1982 and test.intersection(fit.index).empty,
          'Split mismatch')
    query = base.index.get_indexer(test)
    check(query.min() >= 0, 'Unknown test ID')
    x, v = features(base, matrix, fit, test)
    outer = pd.read_csv(OUTER, usecols=['entrez','go_similarity'],
                        dtype={'entrez':str}).set_index('entrez')
    for part in (x,v):
        check(list(part) == MODEL and np.isfinite(part.values).all(), 'Invalid features')
        np.testing.assert_allclose(part.go_similarity, outer.loc[part.index,'go_similarity'],
                                   rtol=0, atol=1e-12)
    folder = OUT/'models'
    folder.mkdir()
    ml = {}
    for name in COURSE:
        clf = estimator(name, PARAMS[name], SEED).fit(x, fit.label)
        if name == 'RF':
            # 固定树概率累加顺序，避免多线程归约引入浮点尾差。
            clf.set_params(n_jobs=1)
        ml[name] = score(clf, name, v)
        path = folder/f'{name}.pkl'
        with path.open('xb') as f:
            pickle.dump(clf, f, protocol=5)
        with path.open('rb') as f:
            restored = pickle.load(f)
        np.testing.assert_allclose(score(restored, name, v), ml[name], atol=1e-12, rtol=0)
        logging.info('Fitted and reloaded %s', name)
    # 索引 5 单独用于外层置换，和五个开发折的随机流分开。
    scores, masks, audit = run_fold(mat, deg, terms, fit, query, 5, SEED, REPEATS)
    for row in audit:
        row.update(fallback_rate=row['fallback']/len(test))
    pd.DataFrame(audit).to_csv(OUT/'diagnostics.csv', index=False)
    all_scores = combine(scores, masks, ml)
    all_scores.update(degree=deg[query], go_count=terms[query])
    # 先精确提升 float32 再写 CSV，防止按双精度解析时出现尾数差异。
    table = pd.DataFrame(all_scores, index=test).astype('float64')
    check(np.isfinite(table.values).all() and 'label' not in table, 'Bad score table')
    path = OUT/'predictions.csv'
    table.to_csv(path, index_label='entrez')
    saved = pd.read_csv(path, dtype={'entrez':str}).set_index('entrez')
    check(saved.index.equals(test) and list(saved)==list(table), 'Bad ID order')
    np.testing.assert_array_equal(saved.values, table.values)
    previous = OUT.parent/'holdout_precheck'/'predictions.csv'
    if previous.exists():
        original = pd.read_csv(previous, dtype={'entrez':str}).set_index('entrez')
        original['XGB'] = original.XGB.astype('float32')
        pd.testing.assert_frame_equal(original.drop(columns='RF'), saved.drop(columns='RF'),
                                      check_dtype=False, check_exact=True)
        np.testing.assert_allclose(original.RF, saved.RF, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(original.RF >= .5, saved.RF >= .5)
        np.testing.assert_array_equal(original.rank().values, saved.rank().values)
        logging.info('All ranks match. Max RF roundoff %.3g', abs(original.RF-saved.RF).max())
    return saved


def classification(y, positive):
    tn, fp, fn, tp = confusion_matrix(y, positive, labels=[0,1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, positive, average='binary', zero_division=0)
    return dict(precision=p, recall=r, f1=f, tn=tn, fp=fp, fn=fn, tp=tp)


def summarize(y, scores):
    rows, native, groups = [], [], []
    d = scores.degree.to_numpy()
    for name, series in scores.items():
        s = series.to_numpy()
        rows.append(dict(method=name, **metrics(y,s),
                         **classification(y, percentile(s) >= .5)))
        if name in COURSE:
            t = 0. if name=='SVM' else .5
            native.append(dict(method=name, threshold=t, **classification(y, s>=t)))
        for band, mask in [('isolated', d==0), ('low', (d>=1)&(d<=15)), ('high', d>=16)]:
            target = y[mask]
            value = roc_auc_score(target,s[mask]) if len(np.unique(target))==2 else np.nan
            groups.append(dict(method=name, group=band, n=len(target),
                               positives=target.sum(), auroc=value))
    return (pd.DataFrame(rows).set_index('method'), pd.DataFrame(native), pd.DataFrame(groups))


def paired(y, scores, repeats=BOOT, references=REFERENCES):
    """所有方法使用同一批基因抽样权重。分批计算限制内存。"""
    rng = np.random.default_rng(SEED)
    names = [MAIN, *references]
    point = {n: roc_auc_score(y, scores[n]) for n in names}
    samples = {n: [] for n in names}
    for start in range(0, repeats, 200):
        w = counts(rng, y, min(200, repeats-start))
        for n in names:
            samples[n].append(bootstrap_auc(y, scores[n].to_numpy(), w))
    arrays = {n:np.concatenate(values) for n,values in samples.items()}
    rows = []
    for i, ref in enumerate(references):
        delta = arrays[MAIN] - arrays[ref]
        lo, hi = np.quantile(delta,[.025,.975])
        rows.append(dict(model=MAIN, reference=ref, primary=i==0, repeats=repeats,
                         delta_auroc=point[MAIN]-point[ref], lower95=lo, upper95=hi))
    return pd.DataFrame(rows)


def evaluate(scores):
    # 此处才解析测试标签，预测和模型已经保存并登记校验值。
    outer = read(OUTER)
    target = outer.loc[outer.split=='test','label']
    check(target.index.equals(scores.index) and set(target)=={0,1} and target.sum()==991,
          'Unexpected test labels or order')
    y = target.to_numpy()
    summary, native, groups = summarize(y, scores)
    diffs = paired(y, scores)
    winner = max(COURSE, key=lambda m: (summary.loc[m,'auroc'], summary.loc[m,'ap']))
    summary.sort_values('auroc',ascending=False).to_csv(OUT/'summary.csv')
    native.to_csv(OUT/'native_thresholds.csv', index=False)
    groups.to_csv(OUT/'subgroups.csv', index=False)
    diffs.to_csv(OUT/'paired_auc.csv', index=False)
    shutil.copyfile(OUT/'models'/f'{winner}.pkl', OUT/'trained_model.pkl')
    return winner


def run():
    key = verify()
    # 独占创建，避免并发启动、二次评价及覆盖已有预测。
    with (OUT/'started.json').open('x',encoding='utf8') as f:
        json.dump(dict(started_utc=now(), pid=os.getpid(), protocol_sha256=key), f)
    logging.basicConfig(filename=OUT/'run.log', level=logging.INFO,
                        format='%(asctime)s %(message)s')
    start = perf_counter()
    try:
        logging.info('Protocol verified %s', key)
        write_status(OUT,'running',stage='predict')
        scores = predict()
        files = [OUT/'predictions.csv', OUT/'diagnostics.csv', *(OUT/'models').glob('*.pkl')]
        sealed = hashes(files)
        check(key == verify(), 'Input changes during training')
        write_json(OUT/'sealed.json',dict(saved_utc=now(),protocol_sha256=key, files=sealed))
        logging.info('Predictions saved. Evaluating fixed scores.')
        write_status(OUT,'running',stage='evaluate')
        winner = evaluate(scores)
        check(hashes(files) == sealed and verify()==key, 'Changed during evaluation')
        outputs = hashes([*OUT.glob('*.csv'), OUT/'trained_model.pkl',OUT/'sealed.json'])
        logging.info('Complete. Course model %s', winner)
        write_status(OUT,'completed',course_winner=winner, seconds=perf_counter()-start,
                     completed_utc=now(), protocol_sha256=key, outputs=outputs)
    except Exception as exc:
        logging.exception('Independent evaluation failed')
        write_status(OUT,'failed',error=str(exc))
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    if parser.parse_args().freeze:
        freeze()
    else:
        run()
