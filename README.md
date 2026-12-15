# Adaptable office fit-out layouts with floor plan graphs and LLMs

[![DOI](https://img.shields.io/badge/DOI-10.35490%2FEC3.2026.237-blue)](https://doi.org/10.35490/EC3.2026.237)

Code and original results for the paper:

> Mikhael Johanes, Simona Kocour, Siyu Tang and Catherine De Wolf (2026). **Exploring Adaptable Office Fit-Out Layouts Using Configurable Floor Plan Graphs and Large Language Models.** *Proceedings of the 2026 European Conference on Computing in Construction*, Corfu, Greece. https://doi.org/10.35490/EC3.2026.237

Conventional office fit-outs are designed for fixed requirements, which limits their long-term adaptability. This repository contains a workflow that combines configurable floor plan graphs with large language models (LLMs) to explore adaptable office layouts.

Interior space is represented as a graph that encodes geometry, adjacency and accessibility, and is parameterised by binary partition decisions. For each candidate configuration, an LLM assigns a program to every space across three use scenarios. A multi-objective optimisation (NSGA-II) then evaluates the layouts on program area ratios and adjacency rules. A constraint solver (CP-SAT) serves as the baseline for the LLM-based assignment.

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
| 2. CP-SAT baseline | `PYTHONPATH=src python -m pymoo_opt.run_optimization_cpsolver -c configs/cpsat.yaml` | Laptop, about 20 minutes | A similar front |
| 3. LLM runs | `PYTHONPATH=src python -m pymoo_opt.run_optimization_ollama -c configs/phi4_14b.yaml` | [Ollama](https://ollama.com) and a GPU; the originals took 34 to 116 hours on 2 to 3 RTX 4090s | Similar trends (full rerun untested) |

Check the installation with `pytest` (level 1) and `configs/smoke.yaml` (level 2, about 20 seconds). New output goes to `outputs/`.

For an LLM run, start Ollama and download the model first. The other models are `deepseek-r1:32b` and `gpt-oss:120b`, each with its own config.

```bash
ollama serve            # skip if Ollama is already running
ollama pull phi4:14b    # in a second terminal
```

## Paper results

| Paper | Source |
|---|---|
| Tables 1 and 2 | `configs/*.yaml` |
| Table 3, Figures 4 and 5 | `viz/paper/make_all.py` |
| Figure 6 | `viz/paper/fitout_viz_compact_ec3.gh` |

Each run in `results/paper/` has a config of the same name in `configs/`. In the code and CSV files, `f1` is the negative rule score and `f2` is the area-ratio error; the paper numbers them in reverse.

## Add a visualization

1. Create `viz/extra/<name>/` with a short README and a preview image.
2. Read the data through `src/load_results.py`:

   ```python
   from load_results import load_run, load_layouts
   layouts = load_layouts("cpsat")  # layouts[i][s]: Pareto layout i, scenario s
   ```

3. Write output to `outputs/`. Keep `results/paper/` and `viz/paper/` unchanged; the tests verify checksums of the results.

See [rhino/README.md](rhino/README.md) for Rhino and Grasshopper.

## Notes on reproducibility

- The published results in `results/paper/` are the reference. The original runs were unseeded, so new runs give similar results with small variations.
- `configs/cpsat.yaml` reproduces the published baseline. `configs/cpsat_entrance_root.yaml` is a variant that grows circulation from the entrance and gives different results.
- `history_all.csv` contains the surviving population of each generation.
- Package versions are pinned in `environment.yml`. For LLM runs, record your Ollama and model versions, as these were left unrecorded in the original runs.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@inproceedings{johanes2026adaptable,
  title     = {Exploring Adaptable Office Fit-Out Layouts Using Configurable Floor Plan Graphs and Large Language Models},
  author    = {Johanes, Mikhael and Kocour, Simona and Tang, Siyu and De Wolf, Catherine},
  booktitle = {Proceedings of the 2026 European Conference on Computing in Construction},
  series    = {EC3 2026},
  volume    = {7},
  year      = {2026},
  month     = jul,
  address   = {Corfu, Greece},
  publisher = {European Council for Computing in Construction},
  issn      = {2684-1150},
  doi       = {10.35490/EC3.2026.237},
  url       = {https://doi.org/10.35490/EC3.2026.237}
}
```

## License

Released under the [MIT License](LICENSE).
