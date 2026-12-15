# Rhino and Grasshopper

Rhino is optional. The optimisation, tables and figures only need `data/geom.json` and `results/`.

| File | Purpose |
|---|---|
| `rhino/coreshell_model.3dm` | Floor plan model |
| `rhino/fitout_geom_export.gh` | Exports the Rhino model to JSON geometry |
| `viz/paper/fitout_viz_compact_ec3.gh` | Draws the result layouts (Figure 6) |
| `viz/paper/fitout_generator_viz_*.gh` | Draw the steps of the method |

## Requirements

- Rhino 8
- The Human plugin for Grasshopper
- The conda environment from `environment.yml` (see the main [README](../README.md))

## Set up once per computer

1. Add these two folders to the Python 3 search paths of Rhino, using full paths:

   ```text
   <this repository>/src
   <conda environment>/lib/python3.9/site-packages
   ```

   Either use the options of Rhino's `ScriptEditor`, or write them, one per line, to the file `.rhinocode/python-3.pth` in your home folder. On Windows, the second folder is `<conda environment>\Lib\site-packages`.

   To find the conda environment, activate it and run `python -c "import sys; print(sys.prefix)"`.
2. Restart Rhino.

## Draw the layouts

1. Open `rhino/coreshell_model.3dm` in Rhino. The Grasshopper files read the building from it.
2. Open `viz/paper/fitout_viz_compact_ec3.gh` in Grasshopper.
3. Set the `File Path` parameter to the `pareto_front.npz` of a run, for example `<this repository>/results/paper/deepseek-r1_32b/pareto_front.npz`.
4. Choose the layout with the slider connected to `n` and `i`, and the scenario (0 to 2) with the slider connected to `j`.

| Run | Layout slider |
|---|---|
| `phi4_14b` | 0 to 9 |
| `deepseek-r1_32b` | 0 to 12 |
| `gpt-oss_120b` | 0 to 10 |
| `cpsat` | 0 to 8 |

A value above the range gives `index ... is out of bounds` and only the building is drawn.

The `fitout_generator_viz_*.gh` files work the same way. Their layout slider is set to 12, which suits `deepseek-r1_32b`.

## Export the geometry

`fitout_geom_export.gh` writes `data/geom.json` inside the folder set in its `File Path` parameter, when its `write` input is true. Choose a folder outside this repository: `data/geom.json` here is the input used for the paper.
