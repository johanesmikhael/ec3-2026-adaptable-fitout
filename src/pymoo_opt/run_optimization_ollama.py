import asyncio
import copy
import numpy as np
from numpy.random import default_rng
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
# from pymoo.termination import get_termination
from pymoo.termination.default import DefaultMultiObjectiveTermination


from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from fitout_generator.utils import graph_to_json_data, sanitize_filename
import argparse
import yaml
from typology.data_structure import ZoneType

from fitout_generator.algorithm import (
    prepare_geometry,
    build_graph,
    create_adjacency_graph,
    set_partition,
    process_floor_partitioning,
    enrich_boundary_segment_properties,
    enrich_edge_properties
    )


from fitout_generator.evaluation import(
    get_eccentricity,
    get_n_components,
    get_n_terminal_spaces,
    get_n_cycles,
    get_weighted_compactness,
    get_n_spaces,
    get_avg_distance,
    is_connected,
    get_program_fitness_mae,
)

from fitout_generator.rules_evaluation import evaluate_zone_rules


from fitout_generator.llm import(
    get_program_ratio_prompt,
    get_rules_prompt,
    infer_ollama,
    infer_ollama_async
)

import random

from fitout_generator.utils import export_pymoo_result, export_init_data, export_config

from fitout_generator.inputs import zone_rules

class FitoutProblem(ElementwiseProblem):
    def __init__(self, fitout_generator, area_ratios, rules, llm_model, thinking=None, temp=None, seed=None):
        n_var = fitout_generator.n_var
        super().__init__(n_var=n_var,
                         n_obj=2,
                         n_ieq_constr=0,
                         n_eq_constr=1,
                         xl= 0,
                         xu= 1,
                         vtype=bool)
        self.fitout_generator = fitout_generator
        self.seed =seed
        self.area_ratios = area_ratios
        self.rules = rules
        self.llm_model = llm_model
        if thinking is not None:
            self.thinking = thinking
        else:
            self.thinking = False
        if temp is not None:
            self.temp = temp
        else:
            self.temp = 0.0
        # self.llm_prompt_area = get_program_ratio_prompt(G_fp, area_ratio, rules)
        # self.llm_prompt_rules = get_rules_prompt(rules)
        
    def _evaluate(self, x, out, *args, **kwargs):
        # fitout_pymoo_optimization(x)
        G_fp = self.fitout_generator.get_floorplan(x)
        # print(G_fp)
        connected = is_connected(G_fp)

        # llm inference only if all spaces connected 
        G_fps = []
        if connected:
            original_G_fp = copy.deepcopy(G_fp)
            prompts = []
            for area_ratio in self.area_ratios:
                prompt_area = get_program_ratio_prompt(G_fp, area_ratio)
                prompt_rules = get_rules_prompt(self.rules)
                prompts.append("\n".join([prompt_area, prompt_rules]))

            async def _infer_all(prompts_to_run):
                tasks = [
                    infer_ollama_async(
                        copy.deepcopy(G_fp),
                        p,
                        model=self.llm_model,
                        seed=self.seed,
                        thinking=self.thinking,
                        num_gpu=999,
                        temp=self.temp
                    )
                    for p in prompts_to_run
                ]
                return await asyncio.gather(*tasks)

            results = asyncio.run(_infer_all(prompts))

            for res in results:
                if res is not None:
                    G_fps.append(res)
                else:
                    G_fps.append(copy.deepcopy(original_G_fp))

        else:
            # If not connected, keep originals for each area ratio.
            G_fps = [copy.deepcopy(G_fp) for _ in self.area_ratios]

        # print(connected)
        h1 = connected - 1 

        # rules:
        rules_scores = []
        program_fits = []

        for G_fp, area_ratio in zip(G_fps, self.area_ratios):
            rules_score = evaluate_zone_rules(G_fp, self.rules, zone_attr='cell_type')
            rules_scores.append(rules_score['summary']['overall_score_0_100'])
            program_fit = get_program_fitness_mae(G_fp, area_ratio['ratios'])
            program_fits.append(program_fit)
        f1 = -np.mean(rules_scores)
        f2 = np.mean(program_fits)


        # eccentricity = get_eccentricity(G_fp)
        # # g1 =  eccentricity - 3 # max eccentricity = 3
        # terminal_spaces = get_n_terminal_spaces(G_fp)
        # f1 = -terminal_spaces
        # compactness = get_weighted_compactness(G_fp)
        # f2 = -compactness
        # avg_distance = get_avg_distance(G_fp)
        # f3 = avg_distance
        # n_spaces = get_n_spaces(G_fp)
        # f4 = -n_spaces


        fp_jsons = [graph_to_json_data(fp) for fp in G_fps]
        # print([f1, f2, f3, f4, f5])
        # print([g1])
        # print([h1])

        out['F'] = [f1, f2]
        # out['G'] = [g1]
        out['H'] = [h1]
        # out['G_fp'] = [graph_to_json_data(G_fp)]
        out['G_fps'] = [fp_jsons]
        


class FitoutGenerator():
    def __init__(self, filepath=None, seed=42):
        self.filepath = filepath
        geom_data, geom_trees, boundary_list = prepare_geometry(filepath)
        self.geom_data = geom_data
        self.geom_trees = geom_trees
        self.boundary_list = boundary_list
        G = build_graph(geom_data=geom_data,
                    geom_trees=geom_trees,
                    boundary_list=boundary_list)
        G_adj, open_edges = create_adjacency_graph(G)
        self.G = G
        self.G_adj = G_adj
        self.open_edges = open_edges
        self.n_var = len(open_edges)
        self.seed = seed
    
    def get_floorplan(self, x):
        G_adj = set_partition(x, self.G_adj, self.open_edges)
        G_fp = process_floor_partitioning(G_adj,geom_data=self.geom_data, seed=self.seed)
        G_fp = enrich_boundary_segment_properties(G_fp, G_adj)
        G_fp = enrich_edge_properties(G_fp, G_adj)
        return G_fp

        
def main():
    import os
    import argparse

    parser = argparse.ArgumentParser(description="Run pymoo fitout optimization")
    parser.add_argument("-c", "--config", type=str, default="pymoo_conf/config.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()

    config_path = args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    filepath =  config["filepath"]
    
    outdir = f'{config["outdir"]}_{sanitize_filename(config["llm_model"])}'
    seed = config.get("seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    pop_size = config["pop_size"]
    M = 2

    area_ratios = config["area_ratios"]
    rules = config["rules"]
    # work, meeting, support, service, circulation
    llm_model = config["llm_model"]
    thinking = config.get("thinking", None)
    temperature = config.get("temperature", None)

    # create the reference directions to be used for the optimization
    # ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=12)
    # ref_dirs = get_reference_directions("energy", M, pop_size, seed=seed)

    fitout_generator = FitoutGenerator(filepath=filepath, seed=seed)
    fitout_problem = FitoutProblem(fitout_generator, area_ratios, rules, llm_model, thinking, temperature, seed)
    
    # save init data
    export_init_data(fitout_prob=fitout_problem, outdir=outdir)
    export_config(config, outdir=outdir)
    
    p = 0.1  # probability of 1
    rng = default_rng(seed)
    X = rng.choice([0, 1], size=(pop_size, fitout_generator.n_var), p=[1-p, p]).astype(np.bool)

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=X,
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True,
        # ref_dirs=ref_dirs,
    )
    # termination = get_termination("n_gen", config["n_gen"])
    termination = DefaultMultiObjectiveTermination(
        xtol=1e-3,      # change in decision vars
        ftol=1e-3,      # change in objectives
        cvtol=1e-6,     # change in constraint violation
        period=int(config["n_gen"]*0.2),       # look-back window
        n_max_gen=config["n_gen"],   # hard cap
        n_max_evals=None
    )

    res = minimize(fitout_problem,
               algorithm,
               termination,
               seed=seed,
               save_history=True,
               verbose=True)

    export_pymoo_result(res, outdir=outdir)
    
    

if __name__  == '__main__':
    main()
