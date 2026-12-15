import hashlib

import pytest

from load_results import PAPER_RESULTS, RUNS, load_layouts, load_run
from metric.paper_metrics import layout_metrics, pareto_metrics

# Table 3 as published
TABLE_3 = {
    "phi4_14b": (1.051, 0.079),
    "deepseek-r1_32b": (1.092, 0.060),
    "gpt-oss_120b": (1.086, 0.070),
    "cpsat": (1.153, 0.018),
}
# Number of Pareto layouts shown in Figure 5
PARETO_SIZES = {"phi4_14b": 10, "deepseek-r1_32b": 13, "gpt-oss_120b": 11, "cpsat": 9}
# Minimum and maximum cyclomatic number shown in Figure 5
CYCLOMATIC = {"phi4_14b": (4, 7), "deepseek-r1_32b": (3, 7), "gpt-oss_120b": (6, 9), "cpsat": (5, 9)}


def test_table_3():
    table = pareto_metrics([load_run(name) for name in RUNS])
    for name, (hv, igd_plus) in TABLE_3.items():
        assert table.loc[name, "HV"] == pytest.approx(hv, abs=0.0011)
        assert table.loc[name, "IGD+"] == pytest.approx(igd_plus, abs=0.0011)


@pytest.mark.parametrize("name", RUNS)
def test_figure_5(name):
    df = layout_metrics(name, load_layouts(name))
    assert len(df) == PARETO_SIZES[name]
    assert (df["cyclomatic_number"].min(), df["cyclomatic_number"].max()) == CYCLOMATIC[name]


def test_published_results_are_unchanged():
    for line in (PAPER_RESULTS / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((PAPER_RESULTS / path).read_bytes()).hexdigest() == digest, path
