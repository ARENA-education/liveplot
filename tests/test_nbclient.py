"""A notebook executed headlessly (nbclient, as nbconvert --execute and CI do) saves one PNG per plot and no widget."""

import json
import os

import pytest

pytest.importorskip("anywidget")
nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

CELLS = {
    "finished": "plot = LivePlot(range(40), 'loss')\nfor s in plot:\n    plot.log(loss=1 / (1 + s))\nprint(plot.mode)",
    "raises": "plot = LivePlot(range(40), 'loss')\nfor s in plot:\n    plot.log(loss=1 / (1 + s))\n    if s == 20:\n        raise RuntimeError('boom')",
    "unfinished": "plot = LivePlot('loss | acc')\nfor epoch in range(2):\n    for b in plot(range(20)):\n        plot.log(loss=1 / (1 + plot.n))\n    plot.log(acc=epoch / 2)",
    "update_finish": "plot = LivePlot('loss', total=30)\nfor s in range(30):\n    plot.log(s, loss=s)\n    plot.update()\nplot.finish()",
    "update_unfinished_raises": "plot = LivePlot('loss', total=30)\nfor s in range(30):\n    plot.log(s, loss=s)\n    plot.update()\n    if s == 10:\n        raise ValueError('nan loss')",
}


def test_executed_notebook_keeps_one_png_per_plot(tmp_path, monkeypatch):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup = f"import sys\nsys.path.insert(0, {repo!r})\nfrom liveplot import LivePlot"
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(setup)] + [nbformat.v4.new_code_cell(c) for c in CELLS.values()])
    monkeypatch.delenv("LIVEPLOT_BACKEND", raising=False)  # the kernel inherits this environment
    monkeypatch.setenv("MPLBACKEND", "Agg")
    # "python3" is ipykernel's own kernel spec: the interpreter running the tests
    nbclient.NotebookClient(nb, kernel_name="python3", allow_errors=True, timeout=120,
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    assert "js" in "".join(o.get("text", "") for o in nb.cells[1].outputs), "the JS backend wasn't used"
    for name, cell in zip(CELLS, nb.cells[1:]):
        shown = [o for o in cell.outputs if o["output_type"] in ("display_data", "execute_result")]
        pngs = [o for o in shown if "image/png" in o.get("data", {})]
        ours = [o for o in shown if "LivePlot" in json.dumps(o.get("data", {}).get("text/plain", ""))
                or "text/html" in o.get("data", {})]  # the widget, or the "waiting for the first frame" placeholder
        assert len(pngs) == 1 and not ours, f"{name}: {[sorted(o.get('data', {})) for o in shown]}"
