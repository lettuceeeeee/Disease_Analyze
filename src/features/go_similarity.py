"""按 Entrez ID 对齐 GO BP 注释，计算只依赖训练正例的平均 Jaccard。"""
import numpy as np
import pandas as pd
from scipy import sparse


def incidence(ids, pairs):
    pairs = pairs[pairs.entrez.isin(ids)].drop_duplicates()
    terms = pd.Index(sorted(pairs.go_id.unique()), name="go_id")
    rows = ids.get_indexer(pairs.entrez)
    cols = terms.get_indexer(pairs.go_id)
    # int32 防止交集计数超过 127 时溢出。
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                               shape=(len(ids), len(terms)))
    return matrix, terms


def similarity(matrix, query, reference, batch=512):
    """参数为行索引。无注释时贡献为零。自身从分子和分母同时排除。"""
    query = np.asarray(query, dtype=int)
    ref = np.asarray(reference, dtype=int)
    if len(ref) < 2 or len(np.unique(ref)) != len(ref):
        raise ValueError("Need at least two distinct positive references")
    if any(((a < 0) | (a >= matrix.shape[0])).any() for a in (query, ref)):
        raise ValueError("Unmapped index")
    counts = np.diff(matrix.indptr)
    right = matrix[ref].T.tocsr()
    out = np.zeros(len(query))
    for start in range(0, len(query), batch):
        q = query[start:start+batch]
        overlap = (matrix[q] @ right).tocoo()
        r, c = overlap.row, overlap.col
        union = counts[q[r]] + counts[ref[c]] - overlap.data
        weights = np.where(q[r] == ref[c], 0., overlap.data / union)
        sums = np.bincount(r, weights=weights, minlength=len(q))
        out[start:start+len(q)] = sums / (len(ref) - np.isin(q, ref))
    return out


def fold_scores(matrix, training, query):
    """只接收训练集标签，query 仅为行索引。"""
    ref = training.index[training.eq(1)].to_numpy()
    return similarity(matrix, query, ref)
