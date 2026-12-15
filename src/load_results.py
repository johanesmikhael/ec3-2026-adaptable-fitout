"""Read-only access to the published results. Use this for every visualization.

    from load_results import load_run, load_layouts
    run = load_run("cpsat")              # run.pareto, run.history, run.config
    layouts = load_layouts("cpsat")      # layouts[i][s]: Pareto layout i, scenario s

Objectives are minimised: f1 = -(adjacency rule score), f2 = area-ratio MAE.
The paper numbers them the other way round (its f1 is the MAE).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fitout_generator.utils import graph_from_json_data

ROOT = Path(__file__).resolve().parents[1]
PAPER_RESULTS = ROOT / "results" / "paper"
RUNS = ["phi4_14b", "deepseek-r1_32b", "gpt-oss_120b", "cpsat"]
SCENARIOS = ["base", "meeting_heavy", "work_heavy"]


@dataclass
class Run:
    name: str
    pareto: pd.DataFrame
    history: pd.DataFrame
    config: dict
    meta: dict


def load_run(name, root=PAPER_RESULTS):
    path = Path(root) / name
    return Run(
        name=name,
        pareto=pd.read_csv(path / "pareto_front.csv"),
        history=pd.read_csv(path / "history_all.csv"),
        config=json.loads((path / "config.json").read_text()),
        meta=json.loads((path / "meta.json").read_text()),
    )


def load_layouts(name, root=PAPER_RESULTS):
    """Return Pareto layouts as networkx graphs, one per scenario (see SCENARIOS)."""
    files = sorted((Path(root) / name / "pareto_fp").glob("*.json"))
    return [[graph_from_json_data(g) for g in json.loads(f.read_text())] for f in files]
