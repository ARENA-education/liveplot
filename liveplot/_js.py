"""
The JavaScript backend: what `LivePlot` uses in a notebook by default (`backend="auto"` / `"js"`).

Instead of a render process that redraws the whole matplotlib figure and sends a PNG, the plot is
an anywidget (`_widget.js`, with uPlot inlined: nothing is fetched at runtime) that keeps the
history in the browser. The kernel sends only the points logged since the last message, at most
every `_SEND_SECONDS`; the browser redraws on the next animation frame.

    training thread:  log() -> append to a list                       (no queue, no pickling)
    sender thread:    every 0.1 s, if anything is pending -> one comm message with the new points
    browser:          append to the model's history, redraw the panels (uPlot, canvas)

A message is {t: "d", names, counts, x} plus buffers: the values of every metric as float32 (they
are only drawn: plot.data and the final PNG keep the float64s), then, only for metrics whose new
xs aren't evenly spaced, those xs as float64. Evenly spaced xs -- every step, every 50 steps --
travel as x[k] = [first, spacing] in the JSON and are rebuilt in the browser with the same float64
arithmetic (first + i * spacing), so they come out identical.

Saved notebooks: a widget shows nothing without a live kernel (GitHub, nbviewer, the ARENA site,
Colab reopening a notebook). So `finish()` renders the final figure once with matplotlib, exactly
as `plot.figure()` does, on a background thread, and replaces the widget in the output cell with
that PNG. What is saved is then the same plain PNG the PNG backend leaves behind. A plot that is
not finished when a cell ends (an interrupt or an exception in a `plot(loader)` loop, or training
spread over several cells) gets the same PNG at the end of that cell (an IPython post_run_cell
hook), and the widget comes back with the next point logged. Only a kernel that dies mid-cell
leaves the widget, which then shows nothing once the notebook is reopened: putting a PNG in the
same output doesn't help (JupyterLab prefers the widget's MIME type even when its model is gone),
and swapping the widget for a PNG during the run would make the plot flicker.

If sending fails mid-run (`failed`), `LivePlot` switches to the PNG backend with a warning under
backend="auto", and raises RuntimeError under an explicit backend="js".

Everything here imports anywidget / traitlets lazily: `import liveplot` stays dependency-free.
"""

from __future__ import annotations

import array
import json
import os
import pathlib
import threading
import time
import uuid
import warnings
import weakref

_HERE = pathlib.Path(__file__).parent
_SEND_SECONDS = float(os.environ.get("LIVEPLOT_JS_SEND_SECONDS", "0.1"))  # <= 10 messages/s by default
_WIDGET_CLASS = None
_LIVE: weakref.WeakSet = weakref.WeakSet()  # backends whose plot isn't finished: a PNG goes in at each cell's end
_FINALS: set = set()  # threads drawing a final PNG: the cell doesn't end before they have shown it
_HOOKED = False

_CSS = """
.lp-root { display: grid; gap: 0; font: 12px sans-serif; color: var(--jp-ui-font-color1, var(--vscode-editor-foreground, #222)); }
.lp-panel { position: relative; }
.lp-title { text-align: center; font-size: 13px; height: 18px; line-height: 18px; }
.lp-title.lp-hover { font-size: 10px; opacity: 0.8; white-space: nowrap; overflow: hidden; }
.lp-note { padding: 40px 10px; text-align: center; opacity: 0.6; }
.lp-legend { position: absolute; pointer-events: none; font-size: 10px; line-height: 14px; padding: 2px 6px;
             background: var(--jp-layout-color0, rgba(255,255,255,0.85)); border: 1px solid rgba(128,128,128,0.35); border-radius: 3px; }
.lp-legend span { display: block; white-space: nowrap; }
.lp-legend i { display: inline-block; width: 16px; margin-right: 5px; vertical-align: middle; border-top: 2px solid; }
.lp-legend i.lp-dash { border-top-style: dashed; border-top-width: 1px; }
.lp-legend i { position: relative; }
.lp-legend i b { position: absolute; left: 50%; top: -8px; transform: translateX(-50%); font-size: 9px; font-weight: normal; line-height: 14px; }
"""


def _widget_class():
    global _WIDGET_CLASS
    if _WIDGET_CLASS is None:
        import anywidget
        import traitlets

        esm = (_HERE / "_vendor" / "uPlot.iife.min.js").read_text() + "\n" + (_HERE / "_widget.js").read_text()
        css = (_HERE / "_vendor" / "uPlot.min.css").read_text() + _CSS

        class LivePlotWidget(anywidget.AnyWidget):
            _esm = esm
            _css = css
            uid = traitlets.Unicode().tag(sync=True)
            spec = traitlets.Dict().tag(sync=True)

        _WIDGET_CLASS = LivePlotWidget
    return _WIDGET_CLASS


def _colab_widgets():
    """Colab renders third-party widgets only after this call (harmless anywhere else)."""
    import sys

    if "google.colab" in sys.modules:
        from google.colab import output  # type: ignore

        output.enable_custom_widget_manager()


def _register_cell_hook():
    """Once per kernel: at the end of every cell, unfinished JS plots leave a PNG in their output."""
    global _HOOKED
    if _HOOKED:
        return
    from IPython import get_ipython

    shell = get_ipython()
    if shell is not None:
        shell.events.register("post_run_cell", _after_cell)
        _HOOKED = True


def _after_cell(*_):
    """
    Runs inside the cell's execution, before the kernel reports it idle, so what it displays is
    recorded as that cell's output by every client. A headless one (nbclient, nbconvert --execute)
    stops listening at idle: a PNG shown later from a thread would never reach the saved notebook.
    """
    for thread in list(_FINALS):  # finish() returned without waiting: the final PNG lands in this cell
        thread.join(timeout=30)
        _FINALS.discard(thread)
    for backend in list(_LIVE):
        try:
            backend.snapshot()
        except Exception:  # noqa: BLE001 - never in the way of the next cell
            pass


def _send_loop(ref, stop):
    """The sender thread. Holds the backend only weakly, so a LivePlot dropped without finish() is freed."""
    while not stop.wait(_SEND_SECONDS):
        backend = ref()
        if backend is None:
            return
        try:
            backend.flush()
        except Exception as e:  # noqa: BLE001 - a dead comm must not take the training loop with it
            backend.failed = f"the JS backend stopped sending ({type(e).__name__}: {e})"
            return
        del backend


def _evenly_spaced(xs: list):
    """[first, spacing] if xs[i] == first + i * spacing for every i (in float64, as JS computes it), else None."""
    first = xs[0]
    step = xs[1] - first if len(xs) > 1 else 0.0
    for i, x in enumerate(xs):
        if first + i * step != x:
            return None
    return [first, step]


class _JSBackend:
    """Owns the widget, the not-yet-sent points and the thread that sends them."""

    def __init__(self, plot):
        _colab_widgets()
        self.plot = plot
        self.widget = _widget_class()(uid=uuid.uuid4().hex, spec=self._spec())
        self._show_widget()  # the widget takes over the output slot LivePlot made
        self._pending: list = []  # (x, {metric: value}) in log order; list.append/swap are atomic under the GIL
        self._stop = threading.Event()
        self._flushing = threading.Lock()  # the sender thread, set_spec/finish (training thread) and snapshots
        self.messages = self.bytes_sent = 0
        self.failed: str | None = None  # set when sending broke: LivePlot then switches to PNG frames
        self._final = None  # the thread drawing the final PNG
        self._version = 0  # bumped by every new point or spec: a cell-end snapshot is drawn only if it changed
        self._snapshot_version = 0
        self._showing_png = False  # a cell-end snapshot is in the output instead of the widget
        self._done = False  # finished, or replaced by PNG frames
        self.timeline: list = []  # (seconds since start, {metric: points so far}) per message, to replay as a GIF
        self._thread = threading.Thread(target=_send_loop, args=(weakref.ref(self), self._stop), name="liveplot-js", daemon=True)
        self._thread.start()
        _LIVE.add(self)
        try:
            _register_cell_hook()
        except Exception:  # noqa: BLE001 - only the cell-end snapshot is lost
            pass

    # -- what the browser needs -----------------------------------------------------

    def _spec(self) -> dict:
        from .liveplot import _grid_shape

        plot = self.plot
        panels = plot._panels_or_placeholder()
        max_cols, rows, cols, cell_size, dpi, xlabel, *_ = plot._layout
        grid = _grid_shape(len(panels), max_cols, rows, cols)
        spec = {
            "panels": panels,
            "grid": grid,
            "cell": [cell_size[0] * 100, cell_size[1] * 100],  # CSS px; the PNG is cell_size * dpi px
            "xlabel": xlabel,
            "xlim": plot.x_range,
            "axvlines": plot.axvlines,
        }
        return json.loads(json.dumps(spec, default=str))  # tuples -> lists, odd matplotlib kwargs -> str

    def set_spec(self):
        """Send the layout. Never raises: a failure sets `failed` (the caller switches to PNG frames)."""
        try:
            self.flush()  # points of metrics on the old layout first, so nothing is drawn twice or lost
            self.widget.spec = self._spec()
            self._version += 1
        except Exception as e:  # noqa: BLE001
            self.failed = f"the JS backend could not update the layout ({type(e).__name__}: {e})"

    def add(self, x, metrics: dict):
        self._pending.append((x, metrics))
        self._version += 1

    # -- sending ------------------------------------------------------------------------

    def flush(self):
        with self._flushing:
            self._flush()

    def _flush(self):
        pending, self._pending = self._pending, []
        if not pending:
            return
        if self._showing_png:  # new points after a cell-end snapshot: the live widget comes back
            self._show_widget()
            self._showing_png = False
        data = self.plot.data
        self.timeline.append((time.monotonic() - self.plot._t0, {k: len(v[0]) for k, v in list(data.items())}))
        per_metric: dict = {}
        for x, metrics in pending:
            for name, value in metrics.items():
                xs, ys = per_metric.setdefault(name, ([], []))
                xs.append(float(x))
                ys.append(value)
        names, counts, implicit = [], [], []
        values, explicit = array.array("f"), array.array("d")
        for name, (xs, ys) in per_metric.items():
            names.append(name)
            counts.append(len(xs))
            values.extend(ys)  # float32: drawn, never computed with (out-of-range values become +-inf)
            spacing = _evenly_spaced(xs)
            implicit.append(spacing)
            if spacing is None:
                explicit.extend(xs)
        buffers = [values.tobytes()] + ([explicit.tobytes()] if explicit else [])
        self.widget.send({"t": "d", "names": names, "counts": counts, "x": implicit}, buffers=buffers)
        self.messages += 1
        self.bytes_sent += sum(len(b) for b in buffers)

    # -- static images ------------------------------------------------------------------

    def _png(self) -> bytes:
        import io

        fig = self.plot.figure()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.plot._layout[4])
        return buf.getvalue()

    def _show_widget(self):
        """
        Put the widget in the output slot. As its MIME bundle, never the widget object: ipywidgets 7
        widgets display themselves through `_ipython_display_`, which ignores `display_id`, so
        `handle.update(widget)` would add a second output instead of replacing this one.
        """
        bundle = {
            "application/vnd.jupyter.widget-view+json": {"version_major": 2, "version_minor": 0, "model_id": self.widget.model_id},
            "text/plain": "LivePlot widget (the live plot; a PNG replaces it at the end)",
        }
        self.plot._handle.update(bundle, raw=True)

    def snapshot(self):
        """At the end of a cell, if the plot changed: draw a PNG now and put it in place of the widget."""
        if self._done or self.failed or self._version == self._snapshot_version or not self.plot.data:
            return
        self._snapshot_version = self._version
        try:
            png = self._png()
        except Exception:  # noqa: BLE001 - the widget simply stays
            return
        with self._flushing:
            try:
                self._flush()  # points still queued would otherwise bring the widget back right after
            except Exception:  # noqa: BLE001 - the PNG has them all anyway
                pass
            if not self._done:
                from IPython.display import Image

                self.plot._handle.update(Image(data=png, format="png"))
                self._showing_png = True

    # -- the end ------------------------------------------------------------------------

    def stop(self):
        self._done = True
        self._stop.set()
        _LIVE.discard(self)

    def finish(self, wait: bool):
        """Send what is left, then swap the widget for a static PNG of the final figure."""
        self.stop()
        self._thread.join(timeout=1.0)
        try:
            self.flush()
        except Exception:  # noqa: BLE001
            pass
        self._final = threading.Thread(target=self._final_png, name="liveplot-js-final", daemon=True)
        _FINALS.add(self._final)
        self._final.start()
        if wait:
            self._final.join()
            _FINALS.discard(self._final)

    def _final_png(self):
        plot = self.plot
        try:
            png = self._png()
            plot.last_png = png
            from IPython.display import Image

            with self._flushing:
                plot._handle.update(Image(data=png, format="png"))  # replaces the widget: a saved notebook keeps this PNG
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"LivePlot: could not draw the final static image ({type(e).__name__}: {e})", stacklevel=1)
        if plot._record_path:
            try:
                plot.save_gif(plot._record_path)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"LivePlot: could not write {plot._record_path} ({type(e).__name__}: {e})", stacklevel=1)

    def replay_frames(self, every: float) -> list:
        """
        The frames the PNG backend would have shown, drawn now with matplotlib from the history:
        one per `every` seconds of the run (and the last), each with the points that had been
        sent by then. Returns [(seconds, png bytes)], the format of `LivePlot.frames`.
        """
        import io

        from .liveplot import _FigureRenderer

        plot = self.plot
        renderer = _FigureRenderer(plot._panels_or_placeholder(), plot.x_range, plot._layout, images=plot._image_state())
        for line in plot.axvlines:
            renderer.add_axvline(line)
        picked, next_t = [], None
        for k, (t, counts) in enumerate(self.timeline):
            if next_t is None or t >= next_t or k == len(self.timeline) - 1:
                picked.append((t, counts))
                next_t = t + every
        frames = []
        for t, counts in picked:
            for name, (xs, ys) in plot.data.items():
                c = counts.get(name, 0)
                renderer.hist[name] = (list(xs[:c]), list(ys[:c]))
            renderer.render()
            buf = io.BytesIO()
            renderer.fig.savefig(buf, format="png", dpi=renderer.dpi)
            frames.append((t, buf.getvalue()))
        return frames

    def join(self, timeout: float = 10.0):
        if self._final is not None:
            self._final.join(timeout)
