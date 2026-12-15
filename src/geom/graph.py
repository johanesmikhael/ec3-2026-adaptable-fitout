import networkx as nx
import numpy as np

import shapely as sh
from shapely import STRtree
from shapely.geometry import  Point, LineString



from itertools import combinations

from sklearn.cluster import SpectralClustering
from sklearn import set_config
# Turn off all hyper‐parameter validation:
set_config(skip_parameter_validation=True)

np.seterrcall(None)           # no write−method required
np.seterr(all='ignore')       # never trigger the callback

np.set_printoptions(formatter={'float': '{:.5f}'.format})


def remove_random_nonbridges(G, k, seed=None):
    """
    Remove up to k edges at random from G,
    never deleting a bridge so that G stays connected.
    
    Parameters
    ----------
    G : networkx.Graph
        The input graph.
    k : int
        Maximum number of edges to remove.
    seed : int or None
        Seed for the numpy random number generator.

    Returns
    -------
    H : networkx.Graph
        A copy of G with up to k edges removed, but still connected.
    """
    rng = np.random.default_rng(seed)
    H = G.copy()
    removed = 0

    removed_edges = []
    
    while removed < k:
        # recompute current bridges
        bridges = set(nx.bridges(H))
        # all edges safe to remove
        candidates = [e for e in H.edges() if e not in bridges]
        if not candidates:
            break
        # pick one at random via numpy
        idx = rng.integers(len(candidates))
        edge_to_remove = candidates[idx]
        removed_edges.append(edge_to_remove)
        H.remove_edge(*edge_to_remove)
        removed += 1

    return H, removed_edges


def get_visgraph_from_nodes(G, boundary_geoms, vis_dist=10.0, precision=None):
    boundary_tree = STRtree(boundary_geoms)
    nodes = list(G.nodes())
    node_pos = nx.get_node_attributes(G, 'pos')
    H = G.copy()
    H.clear_edges()
    for u, v in combinations(nodes, 2):
        u_pos = node_pos[u]
        v_pos = node_pos[v]
        u_pt, v_pt = Point(u_pos), Point(v_pos)
        if precision:
            u_pt = sh.set_precision(u_pt, precision)
            v_pt = sh.set_precision(v_pt, precision)
        uv_dist = u_pt.distance(v_pt)
        if uv_dist <= vis_dist:
            l = LineString([u_pt, v_pt])
            ixs = boundary_tree.query(l, predicate='intersects')
            if len(ixs) == 0:
                weight = 1.0-(uv_dist / vis_dist)**2
                H.add_edge(u, v, distance=uv_dist, weight=weight)
    return H


def is_complete(G):
    """
    Checking whether a graph is complete or not
    """
    # multigraph cannot be accessed with this method
    n = G.order()
    if n == 1:
        return True
    else:
        return n*(n-1)//2 == G.size()


def cluster_graph_louvain(G, seed=None):
    num_nodes = len(G)
    partitions = nx.community.louvain_communities(G, seed=seed)
    node_cluster_labels = np.empty(num_nodes, dtype=int)

    return partitions


def cluster_graph_spectral(G, cluster_num, seed=None):
    """
    Spectral clusterin on graph
    """
    nodes = list(G.nodes())
    sc = SpectralClustering(n_clusters=cluster_num,
                        affinity="precomputed",
                        random_state=seed,
                        assign_labels="cluster_qr",
                        n_jobs=-1)
    adj_mat = nx.to_numpy_array(G)
    clusters = sc.fit(adj_mat)
    node_cluster_labels = clusters.labels_
    partitions = [[] for i in range(cluster_num)]
    for i, cluster in enumerate(node_cluster_labels):
        partitions[cluster].append(nodes[i])
    return partitions




def get_convex_subgraphs(G, subgraph_list=None, method='spectral', fallback=None, seed=None, depth=0):
    """
    Hierarchically divides graph into subsets of complete graph using spectral clustering
    """
    depth +=1
    if subgraph_list is None:
        subgraph_list = []
    if method =='spectral':
        partitions = cluster_graph_spectral(G, 2, seed=seed)
    elif method == 'louvain':
        partitions = cluster_graph_louvain(G, seed=seed)
    else:
        raise NotImplementedError
    subgraphs = [nx.subgraph(G, partition) for partition in partitions]

    if len(subgraphs) > 1: # 
        for i, subgraph in enumerate(subgraphs):
            if is_complete(subgraph):
                subgraph_list.append(partitions[i])
            else:
                get_convex_subgraphs(subgraph, subgraph_list, method=method, fallback=fallback, seed=seed, depth=depth) # recursion
    else:
        if fallback is None:
            subgraph_list.extend(subgraphs)
        else:
            # print(f'fallback to {fallback} method')
            get_convex_subgraphs(subgraphs[0], subgraph_list, method=fallback, seed=seed, depth=depth)
    return subgraph_list
            

def merge_node_attributes(G, nodelist):
    """
    Merge node attributes
    """
    attr = {}

   
    for n in nodelist:
        for k, v in G.nodes[n].items():
            vals = attr.get(k, [])
            vals.append(v)
            attr[k] = vals
    attr['nodes'] = nodelist
    return attr
    

def get_coarsened_graph(G, subgraphs, threshold=0.01):
    H = nx.Graph()
    H.graph = G.graph.copy()
    # print("inspecting coarsening")
    # print(H)

    nodes = {}
    for i in range(len(subgraphs)):
        nodes[i] = merge_node_attributes(G, subgraphs[i])


    edges = []
    c = 0
    for (i1, g1), (i2, g2) in combinations(enumerate(subgraphs), 2):
        connection = 0
        edge_counter = 0
        # print(i1, i2)
        # print(g1)
        # print(g2)
        for n1 in g1:
            for n2 in g2:
                edge_data =  G.get_edge_data(n1, n2)
                if not edge_data is None:
                    connection += edge_data['weight']
                    edge_counter +=1
                    c += 1
        # print(f'edge count: {edge_counter}')
        if edge_counter > 0:
            connectivity = connection/edge_counter
            if connectivity > threshold:
                edges.append([i1, i2, {'weight' : connectivity}])
    

    H.add_nodes_from([(u, v) for u, v in nodes.items()])
    H.add_edges_from(edges)
    return H
        

