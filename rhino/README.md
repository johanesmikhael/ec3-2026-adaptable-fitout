# Rhino and Grasshopper

Rhino is optional. The optimisation, tables and figures only need `data/geom.json` and `results/`.

> **Status:** the `.gh` files are unmodified originals and still contain the author's local paths. The steps below come from reading the files and have not yet been tested in Rhino.

| File | Purpose |
|---|---|
| `rhino/coreshell_model.3dm` | Floor plan model, last version committed for the paper |
| `rhino/fitout_geom_export.gh` | Exports the Rhino model to JSON geometry |
| `viz/paper/fitout_viz_compact_ec3.gh` | Draws the result layouts |
| `viz/paper/fitout_generator_viz_*.gh` | Draw the steps of the method |

## Requirements

- Rhino 8, which runs the Python 3.9 script components
- The Human plugin for Grasshopper
- The conda environment from `environment.yml`

## Set up once per computer

1. Create the conda environment (see the main [README](../README.md)).
2. Run `ScriptEditor` in Rhino and find the Python 3 search paths in its options.
3. Add these two folders, using full paths:

   ```text
   <this repository>/src
   <conda environment>/lib/python3.9/site-packages
   ```

   On Windows, the second folder is `<conda environment>\Lib\site-packages`. To find the conda environment, activate it and run `python -c "import sys; print(sys.prefix)"`.
4. Restart Rhino.

## Fix once per Grasshopper file

1. In every Python component, delete the lines that start with `# env: /Users/`. They load the author's older code instead of `src/`. Each visualization file has about 15 such components.
2. Point the result path to a run in this repository, for example `<this repository>/results/paper/cpsat/pareto_front.npz`. The other runs are `phi4_14b`, `deepseek-r1_32b` and `gpt-oss_120b`.
3. In `fitout_geom_export.gh`, set the output folder. Do not export over `data/geom.json`, which is the input used for the paper.
4. Compare the drawing with Figure 6 of the paper, then save.

## Known problems

- `fitout_viz_compact_ec3.gh` points to a CP-SAT run from a later project, not to a run from the paper. Always change its result path.
- `fitout_generator_viz_with_infer.gh` also points to the `init_data.json` of an early Gemma 3 run that is not in this repository. Use the `init_data.json` of a run in `results/paper/`.
- Each visualization file has one component that imports `AreaType`, which no longer exists in `typology.constant`. If it fails and nothing uses its output, delete it. Otherwise try `ZoneType`.
