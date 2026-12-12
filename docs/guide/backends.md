# Backends: widget or PNG frames

Two ways to draw the live plot. The default, `backend="auto"`, picks one for you.

| | JS backend (`"js"`) | PNG backend (`"png"`) |
|---|---|---|
| Who draws | the browser (uPlot, in a small anywidget) | a render process (matplotlib) |
| What the kernel sends | only new points, ≤ 10 messages/s | a whole PNG per frame, ≤ 1/`refresh_seconds` |
| Updates | ~10/s | ~1/s (default `refresh_seconds=1.0`) |
| Hover | values under the cursor in the panel title | none |
| Image panels (`imshow`) | only in the final PNG | live |
| Left in the cell at the end | a matplotlib PNG of the figure | the last PNG frame |

Measured in JupyterLab (headless Chromium), 2000 steps at ~100 steps/s, two twin-axis panels (one smoothed, one with markers), CPU compared with the same loop with `show=False`:

| | JS | PNG |
|---|---|---|
| bytes sent for the plot | ~377 KB | 1.89 MB |
| updates seen | ~10/s | ~1/s |
| `log()` median | 14 µs | 29 µs |
| extra CPU outside the browser | ~1.2 s (kernel) | ~5.1 s (0.3 s kernel, 4.8 s render process) |
| extra browser CPU | ~3.1 s | ~1.3 s |

## Which one `"auto"` picks

- **JS** in an IPython kernel (Jupyter, JupyterLab, Colab, VS Code / Cursor), unless `record` is set.
- **PNG** in terminal IPython and with `record=...`.
- **PNG with a warning** if the widget fails: anywidget missing or broken, or the frontend's widget channel failing mid-run (the plot carries on from the points so far).
- **Nothing** in a plain script or with `show=False`, as before ([recording](saving.md#recording-a-gif) still renders).

Override it per plot, or for every plot with an environment variable:

```python
plot = LivePlot(loader, "loss", backend="png")   # or "js"
```

`backend="js"` (or `LIVEPLOT_BACKEND=js`) means the widget or an error: it raises `RuntimeError` outside a notebook kernel, when the widget can't be created, and at the next `log` / step if the widget breaks mid-run. Use `"auto"` to fall back to PNG frames instead.

```python
import os
os.environ["LIVEPLOT_BACKEND"] = "png"           # what "auto" means from now on
```

`plot.mode` says what was used: `"js"`, `"process"` (PNG backend), `"thread"` or `"off"`.

If the widget can't be created, or stops working mid-run, liveplot warns and carries on with PNG frames, history included. It never raises in the training loop.

## What a saved notebook shows

A widget needs a live kernel: GitHub, nbviewer, or a reopened notebook can't draw one. So the widget never stays in a finished cell:

- `finish()` (called for you by `for batch in plot` and `with`) replaces it with a matplotlib PNG of the figure, the same as [`plot.figure()`][liveplot.LivePlot.figure].
- A cell that ends with the plot unfinished (an interrupt or an error inside `plot(loader)` loops, or training spread over several cells) also leaves a PNG. The widget comes back with the next point logged.

Both PNGs are in place before the cell ends, so notebooks executed headlessly (nbclient, `jupyter nbconvert --execute`, CI) also save one PNG per plot and no widget.

Saved notebooks then hold a plain PNG, as with the PNG backend.

## Limitations of the JS backend

- **Kernel death mid-cell** (out of memory, a segfault) leaves the widget, which a reopened notebook can't draw. The PNG backend would have left its last frame. For runs likely to crash, use `backend="png"`.
- Image panels are blank (with a note) until the final PNG.
- Markers: `"o" "." "s" "^" "v" "<" ">" "D" "d" "x" "+"`; others are drawn as dots.
- The legend goes in the emptiest corner, roughly as matplotlib's `loc="best"`.
- Reloading the page mid-run loses the points drawn so far (they're in the browser); new points still arrive, and the final PNG has everything.
- Values are sent as float32. `plot.data` and the PNGs keep full precision.
- Tested in JupyterLab 4. VS Code needs its Jupyter extension's widget support; Colab needs its custom widget manager, which liveplot turns on.
