"""Constraint programming solver for room-type assignment (node labeling).

This module translates the existing rule set (see `pymoo_conf/config_vllm_dev.yaml`)
into a CP-SAT model that assigns a zone label to every UNDEFINED node while keeping
topology fixed. Edge access types are intentionally ignored.

Key ideas
---------
- One-hot binary variables x[i][z] per node/zone (respect existing labels).
- Area targeting via deviation variables (soft objective term).
- Hard rules mapped to constraints (adjacency hops, connectivity, forbidden adjacencies).
- Soft rules mapped to penalty variables added to the objective.
- Circulation connectivity enforced with a spanning-tree style predecessor model.

Usage
-----
from infer.cp_solver import solve_zones_cp
fp_graph_out = solve_zones_cp(G_fp, rules_yaml_path, area_ratio_id="base")

This returns a FloorplanGraphBase with updated node zones; edges are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
from ortools.sat.python import cp_model

from typology.constant import AccessType, ZoneType
from typology.data_structure import AccessNode, FloorNode, FloorplanGraphBase, FloorplanGraphBaseDefined, NodeBase


# ---------------------------------------------------------------------------
# Helper data structures
# ---------------------------------------------------------------------------


@dataclass
class AreaTarget:
    ratios: Dict[str, float]
    description: str = ""


def _zone_name(val) -> str:
    if isinstance(val, ZoneType):
        return val.name
    if isinstance(val, int):
        return ZoneType(val).name
    if isinstance(val, str):
        return val
    return "UNDEFINED"


def _build_adj(G: nx.Graph) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Return adjacency and 2-hop adjacency lists for every node."""
    adj1: Dict[int, List[int]] = {u: list(G.neighbors(u)) for u in G.nodes}
    adj2: Dict[int, List[int]] = {}
    for u in G.nodes:
        two = set(adj1[u])
        for v in adj1[u]:
            two.update(adj1[v])
        two.discard(u)
        adj2[u] = sorted(two)
    return adj1, adj2


def _area_targets(total_area: float, ratios: Dict[str, float]) -> Dict[str, float]:
    return {z: float(r) * float(total_area) for z, r in ratios.items()}


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------


def solve_zones_cp(
    G_fp: nx.Graph,
    rules: List[dict],
    area_ratio: Dict[str, float],
    circ_root: Optional[int] = None,
    area_weight: float = 1.0,
    purity_weight: float = 1.0,
    adjacency_mode: str = "hard",
    adjacency_weight: float = 1.0,
) -> Optional[FloorplanGraphBaseDefined]:
    """Solve room-type assignment as CP-SAT.

    Args:
        G_fp: networkx graph with node attrs: cell_type (ZoneType or name), area (float).
        rules: list of rule dicts (same shape as config_vllm_dev.yaml).
        area_ratio: map ZoneName->ratio (must sum ~1). UNDEFINED entries allowed (will be ignored).
        circ_root: optional node id to anchor circulation connectivity; if None, use first circ/entrance else min id.
        area_weight: weight for area deviation in objective.
        purity_weight: weight for circulation purity penalty.
        adjacency_mode: how to handle adjacency-style rules that are marked `hard` in YAML.
            - "hard": keep them as true hard constraints (current behavior).
            - "soft": convert them to per-violation penalties (lets solver break them if needed).
            - "fitness": convert them to 0/1 rule-satisfaction penalties (closer to NSGA2-style scoring).
        adjacency_weight: weight applied to adjacency penalties when `adjacency_mode` != "hard".

    Returns:
        FloorplanGraphBaseDefined with zones filled, or None if infeasible.
    """

    model = cp_model.CpModel()

    nodes = list(G_fp.nodes())
    zones = [z.name for z in ZoneType if z.name != "UNDEFINED"]
    adj1, adj2 = _build_adj(G_fp)

    if adjacency_mode not in {"hard", "soft", "fitness"}:
        raise ValueError(f"adjacency_mode must be one of hard/soft/fitness, got {adjacency_mode!r}")

    def _and_var(a: cp_model.IntVar, b: cp_model.IntVar, name: str) -> cp_model.IntVar:
        v = model.NewBoolVar(name)
        model.Add(v <= a)
        model.Add(v <= b)
        model.Add(v >= a + b - 1)
        return v

    def _or_var(a: cp_model.IntVar, b: cp_model.IntVar, name: str) -> cp_model.IntVar:
        v = model.NewBoolVar(name)
        model.Add(v >= a)
        model.Add(v >= b)
        model.Add(v <= a + b)
        return v

    def _is_zero(expr: cp_model.LinearExpr, ub: int, name: str) -> cp_model.IntVar:
        count = model.NewIntVar(0, ub, f"{name}_count")
        model.Add(count == expr)
        zero = model.NewBoolVar(f"{name}_is_zero")
        model.Add(count == 0).OnlyEnforceIf(zero)
        model.Add(count >= 1).OnlyEnforceIf(zero.Not())
        return zero

    # Decision vars x[i][z]
    x: Dict[Tuple[int, str], cp_model.IntVar] = {}
    for i in nodes:
        label = _zone_name(G_fp.nodes[i].get("cell_type", "UNDEFINED"))
        for z in zones:
            if label != "UNDEFINED" and label != z:
                continue  # skip non-matching fixed labels
            x[(i, z)] = model.NewBoolVar(f"x_{i}_{z}")

    # Per-node exclusivity
    for i in nodes:
        label = _zone_name(G_fp.nodes[i].get("cell_type", "UNDEFINED"))
        if label != "UNDEFINED":
            model.Add(x[(i, label)] == 1)
        else:
            model.Add(sum(x[(i, z)] for z in zones) == 1)

    # Area targets (soft)
    total_area = sum(float(G_fp.nodes[i].get("area", 0.0)) for i in nodes)
    targets = _area_targets(total_area, area_ratio)

    over: Dict[str, cp_model.IntVar] = {}
    under: Dict[str, cp_model.IntVar] = {}
    for z in zones:
        over[z] = model.NewIntVar(0, int(1e9), f"over_{z}")
        under[z] = model.NewIntVar(0, int(1e9), f"under_{z}")
        z_area_terms = []
        for i in nodes:
            if (i, z) in x:
                area_int = int(round(10 * float(G_fp.nodes[i].get("area", 0.0))))  # decimeter precision
                z_area_terms.append((area_int, x[(i, z)]))
        z_area_expr = sum(c * var for c, var in z_area_terms)
        target_int = int(round(10 * targets.get(z, 0.0)))
        # z_area_expr - target = over - under
        aux = model.NewIntVar(-int(1e12), int(1e12), f"aux_area_{z}")
        model.Add(aux == z_area_expr - target_int)
        model.Add(aux == over[z] - under[z])

    # Hard rule helpers
    def _sum_neighbors(i, zone, hop=1):
        nbrs = adj1[i] if hop == 1 else adj2[i]
        return sum(x[(j, zone)] for j in nbrs if (j, zone) in x)

    # Connectivity for CIRCULATION via predecessor model
    circ_nodes = [i for i in nodes if (i, "CIRCULATION") in x]
    if circ_nodes:
        root = circ_root
        if root is None:
            # prefer an existing entrance or smallest id
            entrances = G_fp.graph.get("entrances", [])
            valid = [e for e in entrances if (e, "CIRCULATION") in x]
            root = valid[0] if valid else min(circ_nodes)

        pred_candidates: Dict[int, List[int]] = {}
        order: Dict[int, cp_model.IntVar] = {}

        for i in circ_nodes:
            lb = 0 if i == root else 0
            ub = len(circ_nodes)
            order[i] = model.NewIntVar(lb, ub, f"ord_{i}")

        for i in circ_nodes:
            if i == root:
                continue
            candidates = [p for p in adj1[i] if (p, "CIRCULATION") in x]
            pred_candidates[i] = candidates
            if not candidates:
                # no circ neighbor option -> force non-circ
                model.Add(x[(i, "CIRCULATION")] == 0)
                continue

        for i in circ_nodes:
            if i == root:
                model.Add(x[(i, "CIRCULATION")] == 1)
                model.Add(order[i] == 0)
                continue
            candidates = pred_candidates.get(i, [])
            if not candidates:
                continue
            # arc[i,p] == 1 if i is circ and chooses p as predecessor
            arcs: Dict[int, cp_model.IntVar] = {}
            for p in candidates:
                arc = model.NewBoolVar(f"arc_{i}_{p}")
                arcs[p] = arc
                model.Add(arc <= x[(i, "CIRCULATION")])
                model.Add(arc <= x[(p, "CIRCULATION")])
                model.Add(arc <= 1)
            # Exactly one predecessor if i is circ; none otherwise
            model.Add(sum(arcs.values()) == x[(i, "CIRCULATION")])
            # Order constraints with big-M
            M = len(circ_nodes) + 1
            for p, arc in arcs.items():
                model.Add(order[i] >= order[p] + 1 - M * (1 - arc))
            # Bounds on order for circ vs non-circ
            model.Add(order[i] >= 1).OnlyEnforceIf(x[(i, "CIRCULATION")])
            model.Add(order[i] <= len(circ_nodes)).OnlyEnforceIf(x[(i, "CIRCULATION")])
            model.Add(order[i] == 0).OnlyEnforceIf(x[(i, "CIRCULATION")].Not())

    # Rule translation
    soft_penalties: List[Tuple[float, cp_model.IntVar]] = []
    adjacency_penalties: List[Tuple[float, cp_model.IntVar]] = []

    for r in rules:
        rid = r["id"]
        pred = r["predicate"]
        args = r.get("args", {})
        rtype = r["type"]

        if pred == "hops_within" and rtype == "hard":
            from_z = args["from_zone"]
            to_z = args["to_zone"]
            max_h = int(args.get("max_hops", 1))
            if adjacency_mode == "hard":
                for i in nodes:
                    if (i, from_z) not in x:
                        continue
                    nbr_sum = _sum_neighbors(i, to_z, hop=max_h)
                    model.Add(x[(i, from_z)] <= nbr_sum)
            else:
                rule_violations: List[cp_model.IntVar] = []
                for i in nodes:
                    if (i, from_z) not in x:
                        continue
                    nbrs = adj1[i] if max_h == 1 else adj2[i]
                    nbr_sum = _sum_neighbors(i, to_z, hop=max_h)
                    no_target = _is_zero(nbr_sum, ub=len(nbrs), name=f"{rid}_{i}")
                    viol = _and_var(x[(i, from_z)], no_target, name=f"viol_{rid}_{i}")
                    rule_violations.append(viol)

                if adjacency_mode == "fitness":
                    sum_viol = model.NewIntVar(0, len(rule_violations), f"sum_viol_{rid}")
                    model.Add(sum_viol == sum(rule_violations))
                    rule_ok = model.NewBoolVar(f"rule_ok_{rid}")
                    model.Add(sum_viol == 0).OnlyEnforceIf(rule_ok)
                    model.Add(sum_viol >= 1).OnlyEnforceIf(rule_ok.Not())
                    rule_bad = model.NewBoolVar(f"rule_bad_{rid}")
                    model.Add(rule_ok + rule_bad == 1)
                    adjacency_penalties.append((adjacency_weight, rule_bad))
                else:
                    for viol in rule_violations:
                        adjacency_penalties.append((adjacency_weight, viol))

        elif pred == "hops_exceed" and rtype == "hard":
            from_z = args["from_zone"]
            to_z = args["to_zone"]
            max_h = int(args.get("max_hops", 1))
            if max_h != 1:
                continue  # only 1-hop forbidden handled
            if adjacency_mode == "hard":
                for i in nodes:
                    for j in adj1[i]:
                        if (i, from_z) in x and (j, to_z) in x:
                            model.Add(x[(i, from_z)] + x[(j, to_z)] <= 1)
                        if (i, to_z) in x and (j, from_z) in x:
                            model.Add(x[(i, to_z)] + x[(j, from_z)] <= 1)
            else:
                rule_violations = []
                for i in nodes:
                    for j in adj1[i]:
                        if i >= j:
                            continue
                        d1 = None
                        if (i, from_z) in x and (j, to_z) in x:
                            d1 = _and_var(x[(i, from_z)], x[(j, to_z)], name=f"d_{rid}_{i}_{j}_a")
                        d2 = None
                        if (i, to_z) in x and (j, from_z) in x:
                            d2 = _and_var(x[(i, to_z)], x[(j, from_z)], name=f"d_{rid}_{i}_{j}_b")

                        if d1 is None and d2 is None:
                            continue
                        if d1 is None:
                            viol = d2
                        elif d2 is None:
                            viol = d1
                        else:
                            viol = _or_var(d1, d2, name=f"viol_{rid}_{i}_{j}")
                        rule_violations.append(viol)

                if adjacency_mode == "fitness":
                    sum_viol = model.NewIntVar(0, len(rule_violations), f"sum_viol_{rid}")
                    model.Add(sum_viol == sum(rule_violations))
                    rule_ok = model.NewBoolVar(f"rule_ok_{rid}")
                    model.Add(sum_viol == 0).OnlyEnforceIf(rule_ok)
                    model.Add(sum_viol >= 1).OnlyEnforceIf(rule_ok.Not())
                    rule_bad = model.NewBoolVar(f"rule_bad_{rid}")
                    model.Add(rule_ok + rule_bad == 1)
                    adjacency_penalties.append((adjacency_weight, rule_bad))
                else:
                    for viol in rule_violations:
                        adjacency_penalties.append((adjacency_weight, viol))

        elif pred == "zone_connected" and rtype == "hard":
            # handled via circulation tree above when zone == CIRCULATION
            continue

        elif pred == "no_separator" and rtype == "hard":
            # Approximated by requiring circ-only connectivity already enforced.
            continue

        elif pred == "hops_near" and rtype == "soft":
            from_z = args["from_zone"]
            to_z = args["to_zone"]
            max_h = int(args.get("max_hops", 2))
            weight = float(r.get("weight", 1.0))
            for i in nodes:
                if (i, from_z) not in x:
                    continue
                nbrs = adj1[i] if max_h == 1 else adj2[i] # this will not work if maxhop > 2
                nbr_sum = _sum_neighbors(i, to_z, hop=max_h)
                no_target = _is_zero(nbr_sum, ub=len(nbrs), name=f"{rid}_{i}")
                viol = _and_var(x[(i, from_z)], no_target, name=f"viol_{rid}_{i}")
                soft_penalties.append((weight, viol))

        elif pred == "path_stays_in_zone" and rtype == "soft":
            # proxy: penalize circ nodes that touch non-circ neighbors
            zone = args["zone"]
            weight = float(r.get("weight", purity_weight))
            for i in nodes:
                if (i, zone) not in x:
                    continue
                mix = model.NewBoolVar(f"mix_{i}")
                bad_neighbors = [x[(j, z)] for j in adj1[i] for z in zones if z != zone and (j, z) in x]
                if bad_neighbors:
                    model.Add(sum(bad_neighbors) >= 1).OnlyEnforceIf(mix)
                    model.Add(sum(bad_neighbors) == 0).OnlyEnforceIf(mix.Not())
                    viol = _and_var(x[(i, zone)], mix, name=f"viol_mix_{i}_{zone}")
                    soft_penalties.append((weight, viol))

    # Objective: area deviation + soft penalties
    area_term = area_weight * sum(over[z] + under[z] for z in zones)
    soft_term = sum(int(weight * 1000) * var for weight, var in soft_penalties)
    adjacency_term = sum(int(weight * 1000) * var for weight, var in adjacency_penalties)
    model.Minimize(area_term + soft_term + adjacency_term)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    # Build output FloorplanGraphBaseDefined
    out_nodes: List[FloorNode] = []
    for i in nodes:
        chosen = None
        for z in zones:
            var = x.get((i, z))
            if var is not None and solver.Value(var) == 1:
                chosen = z
                break
        if chosen is None:
            chosen = _zone_name(G_fp.nodes[i].get("cell_type", "UNDEFINED"))
        out_nodes.append(FloorNode(id=i, zone=ZoneType[chosen]))

    out_edges: List[AccessNode] = []
    for u, v, d in G_fp.edges(data=True):
        raw = d.get("access", d.get("type", "UNDEFINED"))
        if isinstance(raw, AccessType):
            acc = raw
        else:
            name = str(raw)
            if name.upper() == "UNDEFINED" or name == "0":
                acc = AccessType.OPEN
            else:
                try:
                    acc = AccessType[name.upper()]
                except Exception:
                    acc = AccessType.OPEN
        out_edges.append(AccessNode(u=u, v=v, access=acc))

    return FloorplanGraphBaseDefined(nodes=out_nodes, edges=out_edges)
