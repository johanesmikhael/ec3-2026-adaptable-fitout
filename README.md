# Adaptable office fit-out layouts with floor plan graphs and LLMs

Code and original results for *Exploring adaptable office fit-out layouts using configurable floor plan graphs and large language models* (Johanes, Kocour, Tang and De Wolf, EC3 2026, Corfu).

NSGA-II searches partition layouts for one office floor. For every connected layout, an LLM or a CP-SAT solver assigns a zone to each room under three program scenarios. Layouts are scored on area-ratio error and adjacency rules.

## Setup

```bash
conda env create -f environment.yml
conda activate ec3-2026-adaptable-fitout
```

Run all commands from the repository root.

## What you can reproduce

| Level | Command | Needs | Expect |
|---|---|---|---|
| 1. Tables and figures | `python viz/paper/make_all.py` | Laptop, under a minute | The published values |
| 2. CP-SAT baseline | `PYTHONPATH=src python -m pymoo_opt.run_optimization_cpsolver -c configs/cpsat.yaml` | Laptop, about 20 minutes | A similar front, not an identical one |
| 3. LLM runs | `PYTHONPATH=src python -m pymoo_opt.run_optimization_ollama -c configs/phi4_14b.yaml` | [Ollama](https://ollama.com) and GPUs; the originals took 34 to 116 hours | Not re-tested |

Check the installation with `pytest` (level 1) and `configs/smoke.yaml` (level 2, about 20 seconds). New output goes to `outputs/`, which git ignores. Cluster job examples are in `slurm/`; run `mkdir -p logs` before submitting one.

## Where each result comes from

| Paper | Source |
|---|---|
| Tables 1 and 2 (scenarios, rules) | `area_ratios` and `rules` in `configs/*.yaml` |
| Table 3 (HV, IGD+) | `viz/paper/make_all.py` |
| Figure 4 (Pareto fronts) | `viz/paper/make_all.py` |
| Figure 5 (layout complexity) | `viz/paper/make_all.py`; the published figure was restyled by hand |
| Figure 6 (floor plans) | `viz/paper/fitout_viz_compact_ec3.gh`, then edited by hand |
| Figures 1 to 3 | Drawn by hand; not included |

| Setup | Results | Config |
|---|---|---|
| Phi-4 14B | `results/paper/phi4_14b` | `configs/phi4_14b.yaml` |
| DeepSeek-R1 32B | `results/paper/deepseek-r1_32b` | `configs/deepseek-r1_32b.yaml` |
| GPT-OSS 120B | `results/paper/gpt-oss_120b` | `configs/gpt-oss_120b.yaml` |
| CP-SAT | `results/paper/cpsat` | `configs/cpsat.yaml` |

In the code and CSV files, `f1` is the negative rule score and `f2` is the area-ratio error. The paper numbers them the other way round.

## Add a visualization

1. Create `viz/extra/<name>/` with a short README and a preview image.
2. Read the data through `src/load_results.py`:

   ```python
   from load_results import load_run, load_layouts
   layouts = load_layouts("cpsat")  # layouts[i][s]: Pareto layout i, scenario s
   ```

3. Write output to `outputs/`. Do not edit `results/paper/` or `viz/paper/`. The tests verify checksums of the results.

See [rhino/README.md](rhino/README.md) for Rhino and Grasshopper.

## Known limitations

- **The original runs had no random seed.** The paper says the seed was fixed, but the saved configurations contain none. Exact reruns are therefore impossible. Adding `seed: 42` to a config fixes the starting population but does not make a CP-SAT run repeat exactly.
- **The CP-SAT baseline roots circulation at the wrong room.** The solver was never given the entrance, so it forced the lowest-numbered room to be circulation. `configs/cpsat.yaml` keeps this behaviour to match the paper. `configs/cpsat_entrance_root.yaml` corrects it and sets a seed.
- **Only connectivity is a hard constraint in the search.** Rules marked `hard` carry 40% of the rule score, and CP-SAT treats adjacency rules as penalties.
- **`history_all.csv` holds the surviving population of each generation**, not every evaluated layout. Failure rates computed from it may be too low.
- **Package versions may differ from the original runs.** `environment.yml` records the author's environment in December 2026. Ollama and model versions were not recorded.

## License and citation

No license has been chosen yet. See [CITATION.cff](CITATION.cff) for citation details.
