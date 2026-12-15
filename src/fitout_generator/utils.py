import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import networkx as nx
import dataclasses
from shapely.geometry.base import BaseGeometry
from shapely import to_wkb, from_wkb
from typing import Any, Optional
from enum import Enum
from geom.utils import Settings
import importlib
import shapely as sh
import re


def export_init_data(fitout_prob, outdir="results/run_1"):
    fitout_gen = fitout_prob.fitout_generator
    G_adj = fitout_gen.G_adj
    seed = fitout_gen.seed
    area_ratios = fitout_prob.area_ratios
    rules = fitout_prob.rules
    llm_model = fitout_prob.llm_model
    
    g_adj_json = graph_to_json_data(G_adj)
    area_ratios =_sanitize(area_ratios)
    rules = _sanitize(rules)

    init_data = {'llm_model': llm_model,
                 'seed': seed,
                 'G_adj': g_adj_json,
                 'area_ratios': area_ratios,
                 'rules':rules}
    
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, 'init_data.json')
    with open(json_path, 'w') as f:
        json.dump(init_data, f)

def export_config(config: dict, outdir: str):
    """
    Persist the configuration dictionary to outdir/config.json.
    """
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "config.json")
    with open(path, "w") as f:
        json.dump(_sanitize(config), f, indent=2)


def export_pymoo_result(res, outdir="results/run_1"):
    os.makedirs(outdir, exist_ok=True)

    def _extract_fps(container):
        """Return a list of floorplan JSONs from pymoo objects (supports legacy/new keys)."""
        if container is None or not hasattr(container, "get"):
            return []
        fps = container.get("G_fps")
        if fps is None:
            fps = container.get("G_fp")  # backward compatibility
        if fps is None:
            return []
        if isinstance(fps, np.ndarray):
            fps = fps.tolist()
        if not isinstance(fps, (list, tuple)):
            fps = [fps]
        return [fp for fp in fps if fp is not None]

    # ---- 1) Save final feasible non-dominated set (Pareto set/front) ----
    X = np.asarray(res.X)   # decisions
    F = np.asarray(res.F)   # objectives
    

    # CSV with both X and F (handy for plotting)
    df_pf = pd.DataFrame(
        np.hstack([F, X]),
        columns=[f"f{i+1}" for i in range(F.shape[1])] + [f"x{j}" for j in range(X.shape[1])]
    )
    df_pf.to_csv(os.path.join(outdir, "pareto_front.csv"), index=False)

    # Also save a compact binary for fast reload
    np.savez(os.path.join(outdir, "pareto_front.npz"), X=X, F=F)

    # ---- 2) Save the full history (all gens) ----
    # Each history item is an Algorithm instance snapshot.
    # The population is in hist.pop. Use .get("<key>") to extract matrices.
    # hist_dir = os.path.join(outdir, "history_by_generation")
    # os.makedirs(hist_dir, exist_ok=True)

    fp_dir = os.path.join(outdir, "pareto_fp")
    os.makedirs(fp_dir, exist_ok=True)

    for i, ind in enumerate(res.opt):
        fps = _extract_fps(ind)
        for j, gf_json in enumerate(fps):
            json_path = os.path.join(fp_dir, f'_{i:02d}_{j}.json')
            with open(json_path, 'w') as f:
                json.dump(gf_json, f)

    all_rows = []  # to assemble one big CSV as well
    for gen_idx, h in enumerate(res.history):
        pop = h.pop
        Xg = pop.get("X")
        Fg = pop.get("F")
        CVg = pop.get("CV")  # total constraint violation
        Gg  = pop.get("G")   # inequality constraints per row (if present)
        Hg  = pop.get("H")   # equality constraints per row (if present)
        Feas = (CVg <= 0.0).astype(int) if CVg is not None else None

        # Per-generation CSV
        colsF = [f"f{i+1}" for i in range(Fg.shape[1])]
        colsX = [f"x{j}" for j in range(Xg.shape[1])]
        df_g = pd.DataFrame(np.hstack([Fg, Xg]), columns=colsF + colsX)

        if CVg is not None:
            df_g["CV"] = CVg
        if Feas is not None:
            df_g["feasible"] = Feas

        # Optionally flatten G/H (can be None or 2D); skip if absent
        if Gg is not None:
            Gg = np.atleast_2d(Gg)
            for k in range(Gg.shape[1]):
                df_g[f"G{k+1}"] = Gg[:, k]
        if Hg is not None:
            Hg = np.atleast_2d(Hg)
            for k in range(Hg.shape[1]):
                df_g[f"H{k+1}"] = Hg[:, k]

        # df_g.to_csv(os.path.join(hist_dir, f"gen_{gen_idx:03d}.csv"), index=False)

        # For the global CSV, add generation index
        df_g.insert(0, "generation", gen_idx)
        all_rows.append(df_g)

        

    if all_rows:
        df_all = pd.concat(all_rows, ignore_index=True)
        df_all.to_csv(os.path.join(outdir, "history_all.csv"), index=False)

    # ---- 3) Save a lightweight metadata file ----
    meta = {
        "timestamp": datetime.now().isoformat(),
        "n_generations": len(res.history),
        "pareto_size": int(X.shape[0]),
        "n_objectives": int(F.shape[1]),
        "n_variables": int(X.shape[1]),
        "termination": getattr(res, "termination", None).__class__.__name__ if getattr(res, "termination", None) else None,
        "exec_time_sec": float(getattr(res, "exec_time", np.nan)),
    }
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Saved results to: {outdir}")

# --- Call at the end of main() after minimize() ---
# export_pymoo_result(res, outdir="results/fitout_nsga2_runA")



# --- Helpers ---------------------------------------------------------------

_WKB_TAG = "__wkb__"  # wrapper key to mark WKB payloads
ENUM_TAG = "__enum__"

def _to_wkb_hex(g: BaseGeometry) -> dict:
    # hex=True -> returns hex-string, which is JSON-friendly
    return {_WKB_TAG: to_wkb(g, hex=True)}

def _from_wkb_hex(obj: dict) -> BaseGeometry:
    return sh.set_precision(from_wkb(obj[_WKB_TAG]), Settings.PRECISION)

def _sanitize(o: Any):

    if isinstance(o, Enum):
        return {
            ENUM_TAG: {
                "type": f"{o.__class__.__module__}.{o.__class__.__qualname__}",
                "name": o.name,   # preferred
                # "value": v.value,  # optional: include if you also want value-based restore
            }
        }
    if isinstance(o, BaseGeometry):
        return _to_wkb_hex(o)
    if dataclasses.is_dataclass(o):
        return _sanitize(dataclasses.asdict(o))
    if np is not None and isinstance(o, np.generic):
        return o.item()

    if isinstance(o, dict):
        return {str(k): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_sanitize(v) for v in o]

    # Fallback: keep if JSON-serializable, else stringify
    try:
        json.dumps(o)
        return o
    except TypeError:
        return str(o)

def _resolve_enum_class(qualname: str) -> Optional[type[Enum]]:
    """
    qualname like 'pkg.module.BoundaryType'. Returns the Enum class or None.
    """
    if not qualname or "." not in qualname:
        return None
    parts = qualname.split(".")
    # Walk from deepest module split outward to find class
    for i in range(len(parts) - 1, 0, -1):
        mod_name = ".".join(parts[:i])
        cls_name = ".".join(parts[i:])
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
        except Exception:
            continue
        if isinstance(cls, type) and issubclass(cls, Enum):
            return cls
    return None

def _rehydrate_enum(payload: dict) -> Optional[Enum]:
    """
    Recognize and reconstruct an Enum from a tagged dict:
    {"__enum__": {"type": "pkg.mod.BoundaryType", "name": "WALL"}}
    or
    {"__enum__": {"type": "pkg.mod.BoundaryType", "value": 1}}
    """
    tag = payload.get(ENUM_TAG)
    if not isinstance(tag, dict):
        return None

    enum_path = tag.get("type") or tag.get("path") or tag.get("qualname")
    if not enum_path:
        return None

    cls = _resolve_enum_class(enum_path)
    if not cls:
        return None

    if "name" in tag:
        try:
            return cls[tag["name"]]
        except Exception:
            return None
    if "value" in tag:
        try:
            # Try value lookup by constructing the enum
            return cls(tag["value"])
        except Exception:
            return None

    return None

def _rehydrate(v: Any):
    # 1) Shapely geometry from WKB tag (you already have these)
    if isinstance(v, dict) and _WKB_TAG in v:
        return _from_wkb_hex(v)

    # 2) Enums
    if isinstance(v, dict) and ENUM_TAG in v:
        maybe = _rehydrate_enum(v)
        if maybe is not None:
            return maybe

    # 3) Recurse
    if isinstance(v, list):
        return [_rehydrate(x) for x in v]
    if isinstance(v, dict):
        return {k: _rehydrate(x) for k, x in v.items()}

    # 4) Primitives unchanged
    return v

# --- Public API ------------------------------------------------------------

def graph_to_json_data(G: nx.Graph) -> dict:
    H = G.__class__()
    H.add_nodes_from((n, _sanitize(d)) for n, d in G.nodes(data=True))
    if G.is_multigraph():
        H.add_edges_from((u, v, k, _sanitize(d)) for u, v, k, d in G.edges(keys=True, data=True))
    else:
        H.add_edges_from((u, v, _sanitize(d)) for u, v, d in G.edges(data=True))
    H.graph.update(_sanitize(G.graph))
    return nx.node_link_data(H)

def graph_to_json_str(G: nx.Graph, *, indent: int = 2) -> str:
    return json.dumps(graph_to_json_data(G), indent=indent, ensure_ascii=False)

def graph_from_json_data(data: dict) -> nx.Graph:
    G = nx.node_link_graph(data)
    # Rehydrate attributes (nodes, edges, graph-level)
    for _, d in G.nodes(data=True):
        for k, v in list(d.items()):
            d[k] = _rehydrate(v)

    if G.is_multigraph():
        edge_iter = G.edges(keys=True, data=True)
    else:
        edge_iter = G.edges(data=True)

    for *edge_ids, d in edge_iter:
        for k, v in list(d.items()):
            d[k] = _rehydrate(v)

    for k, v in list(G.graph.items()):
        G.graph[k] = _rehydrate(v)

    return G


def graph_from_json_str(s: str) -> nx.Graph:
    return graph_from_json_data(json.loads(s))




def sanitize_filename(name):
    name = name.strip()
    name = re.sub(r"[^\w\-_.]", "_", name)  # replace invalid chars
    return name
