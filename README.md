# liveplot

<!-- --8<-- [start:intro] -->
Live training curves in Jupyter, Colab and the VS Code / Cursor interactive window, with a tqdm bar underneath, at (almost) no cost to the training loop.

[![docs](https://img.shields.io/badge/docs-arena--education.github.io%2Fliveplot-blue)](https://arena-education.github.io/liveplot/) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ARENA-education/liveplot/blob/demo/examples/demo.ipynb) [![tests](https://github.com/ARENA-education/liveplot/actions/workflows/tests.yml/badge.svg)](https://github.com/ARENA-education/liveplot/actions/workflows/tests.yml)
<!-- --8<-- [end:intro] -->

![training loss every step, eval loss and accuracy every 50 steps, on one panel with two y-axes](docs/demo.gif)

<!-- --8<-- [start:overview] -->
## Install

```
pip install "liveplot[notebook] @ git+https://github.com/ARENA-education/liveplot.git"
```

`matplotlib`, `numpy`, `pillow` and `anywidget` (the live display in notebooks) are the requirements. The `notebook` extra adds `tqdm` for the progress bar. A notebook already has it, so plain `pip install git+https://github.com/ARENA-education/liveplot.git` is enough there.

## Quickstart

```python
from liveplot import LivePlot

plot = LivePlot(loader, "loss | acc", "lr")   # wrap the loop, like tqdm
plot["acc"].set_ylim(0, 1)                    # configure, like matplotlib
for batch in plot:
    loss, acc = train_step(batch)
    plot.log(loss=loss, acc=acc, lr=lr)       # log, like wandb
```

- **Wrap the loop.** `LivePlot(loader)` yields the loader's items. Each item moves the x-axis one step and updates the progress bar. `plot.log` on its own does not move x.
- **Log by name.** `plot.log(loss=loss)` adds a point to the curve `loss` at the current x. A metric exists from the first time you log it.
- **Lay out with strings.** Each string is one panel. Names separated by spaces share a y-axis. Names after `|` go on a right-hand y-axis. Here `loss` and `acc` share a panel with two y-axes, and `lr` has its own panel. With no strings, every metric shares one panel.
- **Configure with matplotlib's names.** `plot["acc"]` is the y-axis that holds `acc`.

For nested epoch and batch loops, create the plot once and wrap the inner loop with `plot(...)`. The x-axis continues across epochs:

```python
plot = LivePlot("loss", "acc")
for epoch in range(epochs):
    for batch in plot(loader, desc=f"epoch {epoch}"):
        plot.log(loss=train_step(batch))      # one point per batch
    plot.log(acc=evaluate())                  # one point per epoch
plot.finish()
```

In a notebook the browser draws the curves (a small widget sent only the new points, ~10 updates a second), and when the loop ends the widget becomes a plain PNG, so a saved notebook shows the plot anywhere. Outside notebooks, or with `backend="png"`, a separate process draws PNG frames. Interrupting a cell is safe. Everything you log is also kept in `plot.data`. See [backends](https://arena-education.github.io/liveplot/guide/backends/).
<!-- --8<-- [end:overview] -->

## Documentation

**<https://arena-education.github.io/liveplot/>**: [common questions](https://arena-education.github.io/liveplot/questions/), a [guide](https://arena-education.github.io/liveplot/guide/) per feature, and the [API reference](https://arena-education.github.io/liveplot/api/). The docs and docstrings were written by Claude (Anthropic's AI model) using Claude Code; please open an issue for anything wrong.

Built from [`docs/`](docs/) and the docstrings in [`liveplot/liveplot.py`](liveplot/liveplot.py). Locally:

```
pip install -e ".[docs]"
mkdocs serve
```

## Examples

- [`examples/demo.py`](https://github.com/ARENA-education/liveplot/blob/main/examples/demo.py): a cell-by-cell tour. Run it in the VS Code / Cursor interactive window or [in Colab](https://colab.research.google.com/github/ARENA-education/liveplot/blob/demo/examples/demo.ipynb) (CI builds the notebook on the `demo` branch). The GIF above is its cell 2, recorded by [`examples/make_gif.py`](https://github.com/ARENA-education/liveplot/blob/main/examples/make_gif.py).
- [`examples/dcgan_synthetic.py`](https://github.com/ARENA-education/liveplot/blob/main/examples/dcgan_synthetic.py): loss curves beside generated images.

## Credits

The per-panel label/limit options and the grid-shape rule are adapted from Tyler Lum's [live_plotter](https://github.com/tylerlum/live_plotter) (MIT); see `THIRD_PARTY_LICENSES.md`.
