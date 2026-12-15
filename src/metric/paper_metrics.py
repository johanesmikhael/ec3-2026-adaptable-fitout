"""Metrics reported in the paper."""
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from fitout_generator.evaluation import get_weighted_polygon_complexity
from metric.cyclomatic_complexity import cyclomatic_complexity


def pareto_metrics(runs):
    """Table 3: HV and IGD+ over objectives normalised across all given runs."""
    objectives = ["f1", "f2"]
    population = np.vstack([r.history[objectives].to_numpy() for r in runs])
    ideal, nadir = population.min(axis=0), population.max(axis=0)
    fronts = {r.name: (r.pareto[objectives].to_numpy() - ideal) / (nadir - ideal) for r in runs}

    points = np.unique(np.vstack(list(fronts.values())), axis=0)
    reference = points[NonDominatedSorting().do(points, only_non_dominated_front=True)]
    hv, igd_plus = HV(ref_point=np.array([1.1, 1.1])), IGDPlus(reference)
    return pd.DataFrame(
        {name: {"HV": hv(f), "IGD+": igd_plus(f)} for name, f in fronts.items()}
    ).T


def layout_metrics(name, layouts):
    """Figure 5. Geometry and topology do not depend on the scenario, so use the first."""
    return pd.DataFrame(
        {
            "run": name,
            "layout": i,
            "shape_complexity": get_weighted_polygon_complexity(scenarios[0]),
            "cyclomatic_number": cyclomatic_complexity(scenarios[0]),
        }
        for i, scenarios in enumerate(layouts)
    )
