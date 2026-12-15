# predicates.py
import networkx as nx
from itertools import combinations
from typology.constant import ZoneType


# ============================================================
#  REGISTRY
# ============================================================

PREDICATES = {}

def register_predicate(name):
    """Decorator: register a predicate function."""
    def decorator(fn):
        PREDICATES[name] = fn
        return fn
    return decorator


# ============================================================
#  HELPERS (ZONE + NODES + HOPS)
# ============================================================

def _zone_name(val):
    """Return canonical zone NAME string ('WORK', 'MEETING', …)."""
    if isinstance(val, ZoneType):
        return val.name
    if isinstance(val, int):
        return ZoneType(val).name
    if isinstance(val, str):
        return val
    return "UNDEFINED"


def _nodes_by_zone(G, zone, zone_attr="cell_type"):
    """Return a list of nodes whose zone matches `zone`."""
    zname = _zone_name(zone)
    return [n for n, d in G.nodes(data=True) if _zone_name(d.get(zone_attr)) == zname]


def _min_hops_from_to(G, from_nodes, to_nodes):
    """
    Return dict: from-node -> shortest hops to ANY to-node.
    Missing path = +inf.
    """
    if not from_nodes:
        return {}
    if not to_nodes:
        return {u: float("inf") for u in from_nodes}

    dist = nx.multi_source_dijkstra_path_length(G, sources=list(to_nodes))
    return {u: dist.get(u, float("inf")) for u in from_nodes}


# ============================================================
#  GENERAL GRAPH-BASED STRUCTURAL PREDICATES
# ============================================================

@register_predicate("zone_connected")
def pred_zone_connected(G, *, zone, zone_attr="cell_type"):
    """
    Returns True if all nodes of `zone` lie in a single connected component.
    """
    Z = _nodes_by_zone(G, zone, zone_attr)
    if len(Z) <= 1:
        return True
    return nx.is_connected(G.subgraph(Z))


@register_predicate("no_separator")
def pred_no_separator(G, *, separator_zone, terminal_zone, zone_attr="cell_type"):
    """
    Removing any node in separator_zone must NOT break connectivity
    among terminal_zone nodes.
    """
    terms = _nodes_by_zone(G, terminal_zone, zone_attr)
    seps  = _nodes_by_zone(G, separator_zone, zone_attr)

    if len(terms) <= 1 or not seps:
        return True

    # Precompute connected terminal pairs in original G
    connected_pairs = [
        (u, v) for u, v in combinations(terms, 2)
        if nx.has_path(G, u, v)
    ]

    for s in seps:
        G2 = G.copy()
        G2.remove_node(s)
        for u, v in connected_pairs:
            if not nx.has_path(G2, u, v):
                return False

    return True


@register_predicate("path_stays_in_zone")
def pred_path_stays_in_zone(G, *, zone, zone_attr="zone", treat_no_path_as=None):
    """
    Fraction of all paths between nodes in `zone` that remain fully inside the zone.
    Returns a float in [0, 1].
    """
    nodes = _nodes_by_zone(G, zone, zone_attr)
    if len(nodes) <= 1:
        return 1.0

    total = 0
    pure = 0

    for u, v in combinations(nodes, 2):
        try:
            p = nx.shortest_path(G, u, v)
            total += 1
            if all(_zone_name(G.nodes[x].get(zone_attr)) == zone for x in p):
                pure += 1

        except nx.NetworkXNoPath:
            if treat_no_path_as is None:
                continue
            total += 1
            pure += int(bool(treat_no_path_as))

    return pure / total if total else 1.0


@register_predicate("path_avoids_zone")
def pred_path_avoids_zone(G, *, from_zone, to_zone, forbidden_zone, zone_attr="zone"):
    """
    Fraction of shortest paths between from_zone and to_zone nodes
    that avoid forbidden_zone entirely.
    """
    A = _nodes_by_zone(G, from_zone, zone_attr)
    B = _nodes_by_zone(G, to_zone, zone_attr)
    F = set(_nodes_by_zone(G, forbidden_zone, zone_attr))

    total = 0
    ok = 0

    for u in A:
        for v in B:
            try:
                p = nx.shortest_path(G, u, v)
                total += 1
                if not any(x in F for x in p):
                    ok += 1
            except nx.NetworkXNoPath:
                continue

    return ok / total if total else 1.0


@register_predicate("avg_hops_between")
def pred_avg_hops_between(G, *, zone_a, zone_b, zone_attr="zone"):
    """
    Average hop-distance between all pairs from zone_a → zone_b.
    Returns +inf if there are no paths.
    """
    A = _nodes_by_zone(G, zone_a, zone_attr)
    B = _nodes_by_zone(G, zone_b, zone_attr)

    dists = []
    for u in A:
        for v in B:
            try:
                dists.append(nx.shortest_path_length(G, u, v))
            except nx.NetworkXNoPath:
                continue

    if not dists:
        return float("inf")
    return sum(dists) / len(dists)


@register_predicate("max_hops_between")
def pred_max_hops_between(G, *, zone_a, zone_b, zone_attr="zone"):
    """
    Maximum hop distance among all zone_a → zone_b node pairs.
    Returns +inf if there are no valid paths.
    """
    A = _nodes_by_zone(G, zone_a, zone_attr)
    B = _nodes_by_zone(G, zone_b, zone_attr)

    max_d = 0
    found = False

    for u in A:
        for v in B:
            try:
                d = nx.shortest_path_length(G, u, v)
                max_d = max(max_d, d)
                found = True
            except nx.NetworkXNoPath:
                continue

    return max_d if found else float("inf")


# ============================================================
#  GENERAL PREDICATES FOR REQUIRED / FORBIDDEN / PREFERRED
# ============================================================

@register_predicate("hops_within")
def pred_hops_within(G, *, from_zone, to_zone, max_hops, zone_attr="zone"):
    """Fraction of from_zone nodes within ≤ max_hops to any to_zone node."""
    from_nodes = _nodes_by_zone(G, from_zone, zone_attr)
    to_nodes   = _nodes_by_zone(G, to_zone,   zone_attr)
    d = _min_hops_from_to(G, from_nodes, to_nodes)
    if not from_nodes:
        return 1.0
    good = sum(d[u] <= max_hops for u in from_nodes)
    return good / len(from_nodes)


@register_predicate("hops_exceed")
def pred_hops_exceed(G, *, from_zone, to_zone, max_hops, zone_attr="zone"):
    """Fraction of from_zone nodes whose hops > max_hops."""
    from_nodes = _nodes_by_zone(G, from_zone, zone_attr)
    to_nodes   = _nodes_by_zone(G, to_zone,   zone_attr)
    d = _min_hops_from_to(G, from_nodes, to_nodes)
    if not from_nodes:
        return 1.0
    good = sum(d[u] > max_hops for u in from_nodes)
    return good / len(from_nodes)


@register_predicate("hops_near")
def pred_hops_near(G, *, from_zone, to_zone, max_hops, zone_attr="zone"):
    """Soft score: fraction of nodes that are ≤ max_hops away."""
    from_nodes = _nodes_by_zone(G, from_zone, zone_attr)
    to_nodes   = _nodes_by_zone(G, to_zone,   zone_attr)
    d = _min_hops_from_to(G, from_nodes, to_nodes)
    if not from_nodes:
        return 1.0
    score = sum(float(d[u] <= max_hops) for u in from_nodes) / len(from_nodes)
    return score