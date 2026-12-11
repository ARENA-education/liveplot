"""
The optional JavaScript backend: `LivePlot(..., backend="js")` (prototype).

Instead of a render process that redraws the whole matplotlib figure and sends a PNG, the plot is
an anywidget (`_widget.js`, with uPlot inlined: nothing is fetched at runtime) that keeps the
history in the browser. The kernel sends only the points logged since the last message, at most
every `_SEND_SECONDS`, as one float64 buffer; the browser redraws on the next animation frame.

    training thread:  log() -> append to a list                       (no queue, no pickling)
    sender thread:    every 0.1 s, if anything is pending -> one comm message with the new points
    browser:          append to the model's history, redraw the panels (uPlot, canvas)

Saved notebooks: a widget shows nothing without a live kernel (GitHub, nbviewer, the ARENA site,
Colab reopening a notebook). So `finish()` renders the final figure once with matplotlib, exactly
as `plot.figure()` does, on a background thread, and replaces the widget in the output cell with
that PNG. What is saved is then the same plain PNG the default backend leaves behind.

Everything here imports anywidget / traitlets lazily: `import liveplot` stays dependency-free.
"""

from __future__ import annotations

import array
import json
import pathlib
import threading
import time
import uuid
import warnings

_HERE = pathlib.Path(__file__).parent
_SEND_SECONDS = float(__import__("os").environ.get("LIVEPLOT_JS_SEND_SECONDS", 0.1))  # <= 10 messages/s by default
_WIDGET_CLASS = None
_FINAL = __import__("os").environ.get("LIVEPLOT_JS_FINAL", "replace")  # "replace" (default) or "bundle" (experiment)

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


class _JSBackend:
    """Owns the widget, the not-yet-sent points and the thread that sends them."""

    def __init__(self, plot):
        _colab_widgets()
        self.plot = plot
        self.widget = _widget_class()(uid=uuid.uuid4().hex, spec=self._spec())
        plot._handle.update(self.widget)  # the widget takes over the output slot LivePlot made
        self._pending: list = []  # (x, {metric: value}) in log order; list.append/swap are atomic under the GIL
        self._stop = threading.Event()
        self._flushing = threading.Lock()  # the sender thread and set_spec/finish (training thread) both flush
        self.messages = self.bytes_sent = 0
        self._final = None  # the thread drawing the final PNG
        self.timeline: list = []  # (seconds since start, {metric: points so far}) per message, to replay as a GIF
        self._thread = threading.Thread(target=self._loop, name="liveplot-js", daemon=True)
        self._thread.start()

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
        self.flush()  # points of metrics on the old layout first, so nothing is drawn twice or lost
        self.widget.spec = self._spec()

    def add(self, x, metrics: dict):
        self._pending.append((x, metrics))

    # -- sending ------------------------------------------------------------------------

    def _loop(self):
        while not self._stop.wait(_SEND_SECONDS):
            try:
                self.flush()
            except Exception as e:  # noqa: BLE001 - a dead comm must not take the training loop with it
                warnings.warn(f"LivePlot: the JS backend stopped sending ({type(e).__name__}: {e})", stacklevel=1)
                return

    def flush(self):
        with self._flushing:
            self._flush()

    def _flush(self):
        pending, self._pending = self._pending, []
        if not pending:
            return
        data = self.plot.data
        self.timeline.append((time.monotonic() - self.plot._t0, {k: len(v[0]) for k, v in list(data.items())}))
        per_metric: dict = {}
        for x, metrics in pending:
            for name, value in metrics.items():
                xs, ys = per_metric.setdefault(name, ([], []))
                xs.append(float(x))
                ys.append(value)
        names, counts, buf = [], [], array.array("d")
        for name, (xs, ys) in per_metric.items():
            names.append(name)
            counts.append(len(xs))
            buf.extend(xs)
            buf.extend(ys)
        payload = buf.tobytes()
        self.widget.send({"t": "d", "names": names, "counts": counts}, buffers=[payload])
        self.messages += 1
        self.bytes_sent += len(payload)

    # -- the end ------------------------------------------------------------------------

    def finish(self, wait: bool):
        """Send what is left, then swap the widget for a static PNG of the final figure."""
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.flush()
        except Exception:  # noqa: BLE001
            pass
        self._final = threading.Thread(target=self._final_png, name="liveplot-js-final", daemon=True)
        self._final.start()
        if wait:
            self._final.join()

    def _final_png(self):
        plot = self.plot
        try:
            import io

            fig = plot.figure()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=plot._layout[4])
            png = buf.getvalue()
            plot.last_png = png
            if _FINAL == "bundle":  # experiment: keep the live widget AND attach the PNG to the same output
                import base64

                plot.last_png = png
                bundle = self.widget._repr_mimebundle_()
                bundle = bundle[0] if isinstance(bundle, tuple) else bundle
                bundle = {**bundle, "image/png": base64.b64encode(png).decode()}
                plot._handle.update(bundle, raw=True)
            else:
                from IPython.display import Image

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
