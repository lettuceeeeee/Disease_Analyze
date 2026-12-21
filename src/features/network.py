"""无向 STRING 网络的四项精确拓扑特征。运行 python -m src.features.network。"""
import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "data" / "features"
LOG = ROOT / "logs" / "network.log"
COLUMNS = ["degree_centrality", "betweenness_centrality",
           "closeness_centrality", "clustering_coefficient"]


def build_graph(nodes, edges, threshold):
    """按 gene_universe 的顺序分配索引，孤点也有索引。置信分仅用于筛边。"""
    ids = pd.Index(nodes["entrez"])
    if not ids.is_unique or ids.hasnans or not ids.str.fullmatch(r"[1-9]\d*").all():
        raise ValueError("Entrez IDs must be unique positive integers")
    if not edges.score.between(threshold, 1000).all():
        raise ValueError("Invalid STRING score or threshold mismatch")
    pairs = np.column_stack([ids.get_indexer(edges[c]) for c in ("a", "b")])
    if (pairs < 0).any():
        raise ValueError("Unknown edge endpoint")
    g = ig.Graph(n=len(ids), edges=pairs.tolist(), directed=False)
    g.vs["name"] = ids.tolist()
    if not g.is_simple():
        raise ValueError("Self-loop or duplicate edge")
    if not np.array_equal(np.array(g.degree()) > 0, nodes.active):
        raise ValueError("Active flags disagree with edges")
    return g


def load_graph():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
    nodes = pd.read_csv(DATA / "gene_universe.csv", dtype={"entrez": str},
                        usecols=["entrez", "active"])
    edges = pd.read_csv(DATA / "ppi_edges.csv", dtype={"a": str, "b": str})
    g = build_graph(nodes, edges, cfg["ppi_min_score"])
    previous = json.loads((DATA / "summary.json").read_text(encoding="utf8"))["network"]
    if (g.vcount(), g.ecount(), g.degree().count(0)) != (
            previous["genes"], previous["edges"], previous["isolates"]):
        raise ValueError("Graph disagrees with preprocessing summary")
    return g


def component_sizes(g):
    components = g.connected_components()
    sizes = np.asarray(components.sizes())
    return sizes[components.membership], sizes


def benchmark(g, seed, count=192):
    """只用抽样起点测时，估算按完整节点数外推，不写入特征缓存。"""
    indices = np.random.default_rng(seed).choice(
        g.vcount(), min(count, g.vcount()), replace=False).tolist()
    start = time.perf_counter()
    g.closeness(vertices=indices, normalized=False)
    mid = time.perf_counter()
    g.betweenness(directed=False, sources=indices)
    end = time.perf_counter()
    return dict(sources=len(indices), closeness_s=mid-start, betweenness_s=end-mid,
                projected_s=(end-start)*g.vcount()/len(indices))


def exact_features(g, cached=None):
    """缓存仅用于耗时的精确最短路指标，绝不使用抽样结果。"""
    def compute(name, func):
        if cached is None:
            return np.asarray(func(), dtype=float)
        return cached(name, func)

    n = g.vcount()
    degree = np.array(g.degree())
    sizes, components = component_sizes(g)
    reachable = sizes - 1
    cluster = np.asarray(g.transitivity_local_undirected(mode="zero"))
    # normalized=False 返回可达节点距离和的倒数，孤点返回 NaN。
    inv_dist = compute("inverse_distance_sum", lambda: g.closeness(normalized=False))
    inv_dist = np.where(reachable > 0, inv_dist, 0.)
    if not np.all(inv_dist[reachable > 0] > 0):
        raise ValueError("Invalid reachable distances")
    # Wasserman-Faust 修正：先用分量内可达数归一化，再乘可达比例。
    closeness = inv_dist * reachable * reachable / max(1, n - 1)
    raw_bc = compute("betweenness", lambda: g.betweenness(directed=False))
    bc = raw_bc * 2 / ((n-1)*(n-2)) if n > 2 else np.zeros(n)
    features = pd.DataFrame(dict(zip(COLUMNS, [
        degree / max(1, n-1), bc, closeness, cluster
    ])))
    # 所有无序可达点对的最短路内部节点数应等于未归一化介数之和。
    distances = np.divide(1., inv_dist, out=np.zeros(n), where=reachable > 0)
    expected_bc = (distances - reachable).sum() / 2
    np.testing.assert_allclose(raw_bc.sum(), expected_bc, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(distances, np.rint(distances), rtol=0, atol=1e-6)
    if degree.sum() != 2*g.ecount() or (features[degree == 0] != 0).any().any():
        raise ValueError("Degree or isolate check failed")
    x = features.to_numpy()
    if not np.isfinite(x).all() or x.min() < -1e-12 or x.max() > 1+1e-12:
        raise ValueError("Invalid centrality values")
    features.insert(0, "entrez", g.vs["name"])
    aux = pd.DataFrame({"entrez": g.vs["name"], "degree": degree,
                        "component_size": sizes, "distance_sum": np.rint(distances).astype(int)})
    summary = dict(nodes=n, edges=g.ecount(), isolates=int((degree == 0).sum()),
                   components=len(components), largest_component=int(components.max()),
                   max_degree=int(degree.max()), degree_sum=int(degree.sum()),
                   mean_degree=float(degree.mean()), density=g.density() if n>1 else 0.,
                   raw_betweenness_sum=float(raw_bc.sum()), expected_sum=float(expected_bc))
    return features, aux, summary


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def run():
    start = time.perf_counter()
    inputs = [DATA / "ppi_edges.csv", DATA / "gene_universe.csv",
              ROOT / "config.yaml", Path(__file__)]
    hashes = {p.name: digest(p) for p in inputs}
    key = hashlib.sha256((json.dumps(hashes, sort_keys=True)+ig.__version__).encode()).hexdigest()
    cache = ROOT / "data" / "cache" / "network" / key
    cache.mkdir(parents=True, exist_ok=True)
    timings = {}
    g = load_graph()
    logging.info("Graph validated: %d nodes, %d edges", g.vcount(), g.ecount())

    def cached(name, func):
        path = cache / (name+".npy")
        t = time.perf_counter()
        if path.exists():
            values = np.load(path, allow_pickle=False)
            logging.info("Reusing %s", name)
        else:
            logging.info("Computing exact %s", name)
            values = np.asarray(func(), dtype=float)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
        timings[name] = time.perf_counter()-t
        logging.info("%s finished in %.2f s", name, timings[name])
        return values

    features, aux, summary = exact_features(g, cached)
    if any(digest(p) != hashes[p.name] for p in inputs):
        raise RuntimeError("Inputs changed during computation")
    outputs = {}
    for name, table in [("network_features", features), ("network_nodes", aux)]:
        csv = OUT / (name+".csv")
        tmp = csv.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        check = pd.read_csv(tmp, dtype={"entrez": str})
        pd.testing.assert_frame_equal(check, table, atol=1e-12, rtol=1e-12)
        tmp.replace(csv)
        outputs[csv.name] = digest(csv)
    summary.update(inputs=hashes, outputs=outputs, igraph=ig.__version__,
                   timings_s=timings, total_s=time.perf_counter()-start)
    write_json(OUT / "network_summary.json", summary)
    logging.info("All checks passed; elapsed %.2f s", summary["total_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
        print(json.dumps(benchmark(load_graph(), cfg["seed"]), indent=2))
        return
    LOG.parent.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG, level=logging.INFO, encoding="utf8",
                        format="%(asctime)s %(levelname)s %(message)s")
    status = OUT / "network_status.json"
    info = dict(pid=os.getpid(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    logging.info("Starting network features, PID %d", os.getpid())
    write_json(status, dict(info, state="running"))
    try:
        run()
    except Exception as exc:
        logging.exception("Network computation failed")
        write_json(status, dict(info, state="failed", error=str(exc)))
        raise
    write_json(status, dict(info, state="completed", finished=time.strftime("%Y-%m-%d %H:%M:%S")))


if __name__ == "__main__":
    main()
