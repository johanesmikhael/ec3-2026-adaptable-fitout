# Rhino and Grasshopper

Rhino is optional. The optimisation, tables and figures only need `data/geom.json` and `results/`.

| File | Purpose |
|---|---|
| `rhino/coreshell_model.3dm` | Floor plan model, last version committed for the paper |
| `rhino/fitout_geom_export.gh` | Exports the Rhino model to JSON geometry |
| `viz/paper/fitout_viz_compact_ec3.gh` | Draws the result layouts |
| `viz/paper/fitout_generator_viz_*.gh` | Draw the steps of the method |

## Set the paths first

The `.gh` files are unmodified originals and still contain the author's absolute paths. Before use, change these in each file's Python components and path panels:

| Replace | With |
|---|---|
| `.../PythonProject/circular_fitout/` | `<this repository>/src/` |
| `.../envs/circular_fitout/lib/python3.9/site-packages` | `site-packages` of your own environment |
| `.../pymoo_results/dev_run_<name>/` | `<this repository>/results/paper/<name>/` |

`src/` keeps the original module names (`geom`, `typology`, `fitout_generator`) so that the component imports can still resolve. The files were made with Rhino 8. They have not yet been tested against this repository.
