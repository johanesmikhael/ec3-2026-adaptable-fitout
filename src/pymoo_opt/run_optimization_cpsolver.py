import argparse
import copy
import random

import numpy as np
import yaml
from numpy.random import default_rng
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultMultiObjectiveTermination

from fitout_generator.algorithm import (
    build_graph,
    create_adjacency_graph,
    enrich_boundary_segment_properties,
    enrich_edge_properties,
    prepare_geometry,
    process_floor_partitioning,
    set_partition,
)
from fitout_generator.evaluation import get_program_fitness_mae, is_connected
from fitout_generator.rules_evaluation import evaluate_zone_rules
from fitout_generator.utils import (
    export_config,
    export_init_data,
    export_pymoo_result,
    graph_to_json_data,
)
from infer.cp_solver import solve_zones_cp
from typology.constant import ZoneType


def _apply_cp_solution_to_graph(G_fp, fp_defined):
    """Mutate a copy of G_fp by applying zones from FloorplanGraphBaseDefined."""
    if fp_defined is None:
        return G_fp
    for node in fp_defined.nodes:
        if node.id in G_fp.nodes:
            G_fp.nodes[node.id]["cell_type"] = node.zone
    return G_fp


class FitoutProblem(ElementwiseProblem):
    def __init__(self, fitout_generator, area_ratios, rules, cp_cfg, seed=None):
        n_var = fitout_generator.n_var
        super().__init__(
            n_var=n_var,
            n_obj=2,
            n_ieq_constr=0,
            n_eq_constr=1,
            xl=0,
            xu=1,
            vtype=bool,
        )
        self.fitout_generator = fitout_generator
        self.seed = seed
        self.area_ratios = area_ratios
        self.rules = rules

        self.cp_adjacency_mode = cp_cfg.get("adjacency_mode", "hard")
        self.cp_adjacency_weight = float(cp_cfg.get("adjacency_weight", 1.0))
        self.cp_area_weight = float(cp_cfg.get("area_weight", 1.0))
        self.cp_purity_weight = float(cp_cfg.get("purity_weight", 1.0))
        self.cp_circ_root = cp_cfg.get("circ_root", None)

        # Keep compatibility with utils/export code which expects an llm_model attribute.
        self.llm_model = f"cpsolver_{self.cp_adjacency_mode}"

    def _evaluate(self, x, out, *args, **kwargs):
        G_fp = self.fitout_generator.get_floorplan(x)
        connected = is_connected(G_fp)

        # Paper runs used circ_root=None. The solver then roots the circulation
        # tree at the lowest node id, which forces that room to be circulation.
        # circ_root="entrance" roots it at the real entrance node instead.
        circ_root = self.cp_circ_root
        if circ_root == "entrance":
            circ_root = None
            G_fp.graph["entrances"] = [
                u for u, zone in G_fp.nodes(data="cell_type") if zone == ZoneType.CIRCULATION
            ]

        G_fps = []
        if connected:
            original_G_fp = copy.deepcopy(G_fp)
            for area_ratio in self.area_ratios:
                fp_defined = solve_zones_cp(
                    copy.deepcopy(original_G_fp),
                    self.rules,
                    area_ratio["ratios"],
                    circ_root=circ_root,
                    area_weight=self.cp_area_weight,
                    purity_weight=self.cp_purity_weight,
                    adjacency_mode=self.cp_adjacency_mode,
                    adjacency_weight=self.cp_adjacency_weight,
                )
                if fp_defined is None:
                    G_fps.append(copy.deepcopy(original_G_fp))
                else:
                    G_labeled = _apply_cp_solution_to_graph(copy.deepcopy(original_G_fp), fp_defined)
                    G_fps.append(G_labeled)
        else:
            G_fps = [copy.deepcopy(G_fp) for _ in self.area_ratios]

        h1 = int(connected) - 1

        rules_scores = []
        program_fits = []
        for G_fp_i, area_ratio in zip(G_fps, self.area_ratios):
            rules_score = evaluate_zone_rules(G_fp_i, self.rules, zone_attr="cell_type")
            rules_scores.append(rules_score["summary"]["overall_score_0_100"])
            program_fit = get_program_fitness_mae(G_fp_i, area_ratio["ratios"])
            program_fits.append(program_fit)

        out["F"] = [-float(np.mean(rules_scores)), float(np.mean(program_fits))]
        out["H"] = [h1]
        out["G_fps"] = [[graph_to_json_data(fp) for fp in G_fps]]


class FitoutGenerator:
    def __init__(self, filepath=None, seed=42):
        self.filepath = filepath
        geom_data, geom_trees, boundary_list = prepare_geometry(filepath)
        self.geom_data = geom_data
        self.geom_trees = geom_trees
        self.boundary_list = boundary_list
        G = build_graph(geom_data=geom_data, geom_trees=geom_trees, boundary_list=boundary_list)
        G_adj, open_edges = create_adjacency_graph(G)
        self.G = G
        self.G_adj = G_adj
        self.open_edges = open_edges
        self.n_var = len(open_edges)
        self.seed = seed

    def get_floorplan(self, x):
        G_adj = set_partition(x, self.G_adj, self.open_edges)
        G_fp = process_floor_partitioning(G_adj, geom_data=self.geom_data, seed=self.seed)
        G_fp = enrich_boundary_segment_properties(G_fp, G_adj)
        G_fp = enrich_edge_properties(G_fp, G_adj)
        return G_fp


def main():
    parser = argparse.ArgumentParser(description="Run pymoo fitout optimization (CP-SAT zoning)")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="configs/cpsat.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--adjacency-mode",
        type=str,
        choices=["hard", "soft", "fitness"],
        default=None,
        help="Override cp_solver.adjacency_mode (hard/soft/fitness)",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    filepath = config["filepath"]
    outdir = config["outdir"]

    seed = config.get("seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    pop_size = int(config["pop_size"])
    area_ratios = config["area_ratios"]
    rules = config["rules"]

    cp_cfg = dict(config.get("cp_solver", {}) or {})
    if args.adjacency_mode is not None:
        cp_cfg["adjacency_mode"] = args.adjacency_mode

    fitout_generator = FitoutGenerator(filepath=filepath, seed=seed)
    fitout_problem = FitoutProblem(fitout_generator, area_ratios, rules, cp_cfg, seed=seed)

    export_init_data(fitout_prob=fitout_problem, outdir=outdir)
    export_config(config, outdir=outdir)

    init_p = float(config.get("init_edge_open_prob", 0.1))
    rng = default_rng(seed)
    X = rng.choice([0, 1], size=(pop_size, fitout_generator.n_var), p=[1 - init_p, init_p]).astype(bool)

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=X,
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True,
    )
    termination = DefaultMultiObjectiveTermination(
        xtol=1e-3,
        ftol=1e-3,
        cvtol=1e-6,
        period=int(config["n_gen"] * 0.2),
        n_max_gen=int(config["n_gen"]),
        n_max_evals=None,
    )

    res = minimize(fitout_problem, algorithm, termination, seed=seed, save_history=True, verbose=True)
    export_pymoo_result(res, outdir=outdir)


if __name__ == "__main__":
    main()
