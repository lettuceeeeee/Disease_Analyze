"""独立对照 NetworkX；无需下载数据即可运行人工图测试。"""
import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.features.network import DATA, COLUMNS, build_graph, exact_features, load_graph


def compare(g):
    reference = nx.Graph()
    reference.add_nodes_from(range(g.vcount()))
    reference.add_edges_from(g.get_edgelist())
    expected = [
        nx.degree_centrality(reference),
        nx.betweenness_centrality(reference, normalized=True),
        nx.closeness_centrality(reference, wf_improved=True),
        nx.clustering(reference),
    ]
    result, aux, summary = exact_features(g)
    assert result.entrez.tolist() == g.vs["name"] == aux.entrez.tolist()
    for col, values in zip(COLUMNS, expected):
        np.testing.assert_allclose(result[col], [values[i] for i in range(g.vcount())],
                                   atol=1e-10, rtol=1e-10)
    assert summary["degree_sum"] == 2 * g.ecount()


@pytest.mark.parametrize("graph", [
    nx.cycle_graph(3), nx.star_graph(7), nx.path_graph(9), nx.complete_graph(8),
    nx.disjoint_union_all([nx.path_graph(4), nx.complete_graph(3), nx.empty_graph(2)]),
    nx.empty_graph(5), nx.path_graph(2), nx.gnp_random_graph(90, .12, seed=42)
])
def test_networkx_comparison(graph):
    g = ig.Graph(n=len(graph), edges=list(graph.edges))
    g.vs["name"] = [str(i+1) for i in range(len(graph))]
    compare(g)


@pytest.mark.parametrize("rows", [
    [('2','2',900)], [('1','2',800), ('2','1',900)],
    [('2','3',999)], [('1','2',699)]
])
def test_bad_network(rows):
    nodes = pd.DataFrame({'entrez':['1','2'], 'active':[True,True]})
    with pytest.raises(ValueError):
        build_graph(nodes, pd.DataFrame(rows,columns=['a','b','score']), 700)


@pytest.mark.skipif(not (DATA/'ppi_edges.csv').exists(), reason="local data unavailable")
def test_real_network():
    g = load_graph()
    sizes = g.connected_components().sizes()
    assert (g.vcount(), g.ecount(), max(g.degree())) == (18999, 248395, 737)
    assert (len(sizes), max(sizes), sizes.count(1)) == (2519, 16346, 2423)
    # 高度节点邻域含多条等长路径，再混入孤点，检查非连通修正。
    hub = int(np.argmax(g.degree()))
    nodes = [hub] + g.neighbors(hub)[:150] + [g.degree().index(0)]
    compare(g.induced_subgraph(nodes))
