import networkx as nx


def cyclomatic_complexity(G: nx.Graph) -> int:
    """Cyclomatic complexity (cyclomatic number) for an undirected graph."""
    if G.number_of_nodes() == 0:
        return 0
    return G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
