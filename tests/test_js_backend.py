"""The JS backend: the default in a notebook; sends only new points; finish() leaves a PNG; falls back to PNG frames."""

import array
import sys

import pytest

pytest.importorskip("anywidget")

import IPython  # noqa: E402

import liveplot._js as js  # noqa: E402
import liveplot.liveplot as lp  # noqa: E402
from liveplot import LivePlot  # noqa: E402


class _Handle:
    def __init__(self):
        self.shown = []

    def update(self, obj, **kwargs):
        self.shown.append(obj)


class ZMQInteractiveShell:  # what Jupyter, Colab and VS Code run; only the class name is looked at
    class events:
        @staticmethod
        def register(name, fn):
            pass


@pytest.fixture
def handle(monkeypatch):
    h = _Handle()
    monkeypatch.setattr(lp.LivePlot, "_make_display_handle", staticmethod(lambda: h))
    monkeypatch.delenv("LIVEPLOT_BACKEND", raising=False)
    return h


@pytest.fixture
def kernel(handle, monkeypatch):
    """A notebook kernel: an IPython ZMQ shell, with the display handle above."""
    monkeypatch.setattr(IPython, "get_ipython", lambda: ZMQInteractiveShell())
    return handle


def _sent(widget, monkeypatch):
    msgs = []
    monkeypatch.setattr(widget, "send", lambda content, buffers=None: msgs.append((content, buffers)))
    return msgs


# -- which backend -----------------------------------------------------------------------------


def test_auto_in_a_kernel_is_js(kernel):
    plot = LivePlot("loss")
    assert plot.mode == "js"
    plot.finish(wait=True)


def test_auto_in_a_script_is_unchanged(monkeypatch):
    monkeypatch.delenv("LIVEPLOT_BACKEND", raising=False)
    assert LivePlot("loss", progress=False).mode == "off"  # no IPython: nothing drawn, as before
    plot = LivePlot("loss", progress=False, record=True)  # recording in a script: PNG frames, as before
    assert plot.mode == "process"
    plot.finish()


def test_auto_without_a_kernel_is_png(handle):
    plot = LivePlot("loss", progress=False)  # a display, but no ZMQ shell (terminal IPython)
    assert plot.mode == "process"
    plot.finish()


def test_auto_without_anywidget_is_png_with_a_warning(kernel, monkeypatch):
    monkeypatch.setitem(sys.modules, "anywidget", None)  # importlib's spelling of "not installed"
    monkeypatch.setattr(js, "_WIDGET_CLASS", None)  # (the class is cached after the first import)
    with pytest.warns(UserWarning, match="JS backend is unavailable"):
        plot = LivePlot("loss", progress=False)
    assert plot.mode == "process"
    plot.finish()


def test_js_without_anywidget_raises(kernel, monkeypatch):
    monkeypatch.setitem(sys.modules, "anywidget", None)
    monkeypatch.setattr(js, "_WIDGET_CLASS", None)
    with pytest.raises(RuntimeError, match='backend="js"'):
        LivePlot("loss", progress=False, backend="js")


def test_js_outside_a_kernel_raises(handle):
    with pytest.raises(RuntimeError, match="needs a notebook kernel"):  # a display, but no ZMQ shell
        LivePlot("loss", progress=False, backend="js")


def test_auto_with_record_is_png(kernel):
    plot = LivePlot("loss", progress=False, record=True)  # frames recorded live, as before
    assert plot.mode == "process"
    plot.finish()


def test_env_var_and_explicit_backend(kernel, monkeypatch):
    monkeypatch.setenv("LIVEPLOT_BACKEND", "png")
    plot = LivePlot("loss", progress=False)
    assert plot.mode == "process"
    plot.finish()
    explicit = LivePlot("loss", progress=False, backend="js")  # an explicit choice wins over the variable
    assert explicit.mode == "js"
    explicit.finish(wait=True)
    monkeypatch.setenv("LIVEPLOT_BACKEND", "nonsense")
    with pytest.warns(UserWarning, match="ignoring LIVEPLOT_BACKEND"):
        odd = LivePlot("loss", progress=False)
    assert odd.mode == "js"
    odd.finish(wait=True)
    with pytest.raises(AssertionError):
        LivePlot("loss", backend="svg")


def test_widget_failure_auto_warns_js_raises(kernel, monkeypatch):
    monkeypatch.setattr(js, "_widget_class", lambda: (_ for _ in ()).throw(ImportError("no anywidget")))
    with pytest.warns(UserWarning, match="JS backend is unavailable"):
        auto = LivePlot("loss", progress=False)
    assert auto.mode == "process"
    auto.finish()
    with pytest.raises(RuntimeError, match="JS backend is unavailable"):
        LivePlot("loss", backend="js", progress=False)
    monkeypatch.setenv("LIVEPLOT_BACKEND", "js")  # choosing "js" through the variable is explicit too
    with pytest.raises(RuntimeError, match="JS backend is unavailable"):
        LivePlot("loss", progress=False)


def test_send_failure_mid_run_switches_to_png(kernel, monkeypatch):
    plot = LivePlot("loss", progress=False)
    plot._js._stop.set()  # flush by hand, not on the timer
    for step in range(5):
        plot.log(step, loss=float(step))

    def broken(*args, **kwargs):
        raise RuntimeError("comm closed")

    monkeypatch.setattr(plot._js.widget, "send", broken)
    with pytest.raises(RuntimeError):
        plot._js.flush()
    plot._js.failed = "the JS backend stopped sending (RuntimeError: comm closed)"  # what the sender thread sets
    with pytest.warns(UserWarning, match="drawing PNG frames from now on"):
        plot.log(5, loss=5.0)
    assert plot.mode == "process"
    plot.log(6, loss=6.0)
    plot.finish(wait=True)
    assert plot.last_png.startswith(b"\x89PNG")
    assert plot.data["loss"][0] == list(range(7))


def test_send_failure_mid_run_with_js_raises(kernel, monkeypatch):
    plot = LivePlot("loss", progress=False, backend="js")
    plot._js._stop.set()
    plot.log(0, loss=0.0)
    plot._js.failed = "the JS backend stopped sending (RuntimeError: comm closed)"  # what the sender thread sets
    with pytest.raises(RuntimeError, match="stopped sending"):
        plot.log(1, loss=1.0)
    assert plot.mode == "off"
    plot.log(2, loss=2.0)  # if the caller carries on, metrics are still collected
    assert plot.data["loss"][0] == [0, 1, 2]
    plot.finish()


# -- what is sent ------------------------------------------------------------------------------


def test_sends_only_new_points(kernel, monkeypatch):
    plot = LivePlot("loss | acc", progress=False)
    msgs = _sent(plot._js.widget, monkeypatch)
    plot._js._stop.set()
    for step in range(5):
        plot.log(step, loss=1.0 / (step + 1), acc=step / 5)
    plot._js.flush()
    plot.log(5, loss=0.1)
    plot._js.flush()
    assert len(msgs) == 2
    (first, buf1), (second, buf2) = msgs
    assert first == {"t": "d", "names": ["loss", "acc"], "counts": [5, 5], "x": [[0.0, 1.0], [0.0, 1.0]]}
    assert len(buf1) == 1  # evenly spaced steps: no x buffer at all
    values = array.array("f", buf1[0])  # float32
    assert len(values) == 10 and values[0] == 1.0 and values[5:] == array.array("f", [0, 0.2, 0.4, 0.6, 0.8])
    assert second == {"t": "d", "names": ["loss"], "counts": [1], "x": [[5.0, 0.0]]}
    assert list(array.array("f", buf2[0])) == [pytest.approx(0.1)]


def test_uneven_x_goes_as_float64(kernel, monkeypatch):
    plot = LivePlot("loss", progress=False)
    msgs = _sent(plot._js.widget, monkeypatch)
    plot._js._stop.set()
    for step in [0, 1, 3, 10_000_000_001]:  # not evenly spaced, and beyond float32's integers
        plot.log(step, loss=step % 7)
    plot.log(0.1, lr=1)
    plot.log(0.2, lr=1)
    plot.log(0.30000000000000004, lr=1)  # 0.1 + 2 * 0.1 in float64: rebuilt exactly as first + i * spacing
    plot._js.flush()
    (loss, loss_bufs), (lr, _) = msgs  # (a new metric sends what was pending before the layout changes)
    assert loss["x"] == [None] and lr["x"] == [[0.1, 0.1]]
    assert list(array.array("d", loss_bufs[1])) == [0, 1, 3, 10_000_000_001]
    assert js._evenly_spaced([0.1, 0.2, 0.3]) is None  # 0.1 + 2 * 0.1 != 0.3: sent as it is
    assert js._evenly_spaced([7.0]) == [7.0, 0.0]


def test_ten_thousand_steps_in_one_message_is_small(kernel, monkeypatch):
    plot = LivePlot("loss | acc", progress=False)
    _sent(plot._js.widget, monkeypatch)
    plot._js._stop.set()
    for step in range(10_000):
        plot.log(step, loss=1.0, acc=0.5)
    plot._js.flush()
    assert plot._js.bytes_sent == 10_000 * 2 * 4  # 80 KB: float32 values, no xs (it was 320 KB of float64)


def test_layout_goes_in_the_spec(kernel):
    plot = LivePlot("loss | acc", progress=False)
    plot["acc"].set_ylim(0, 1)
    plot["acc"].axhline(0.5, "chance")
    plot["loss"].set_marker("s")
    plot.log(0, loss=1, acc=0.5, other=3)  # an unplaced metric: a panel of its own
    spec = plot._js.widget.spec
    assert [p["metrics"] for p in spec["panels"]] == [["loss"], ["other"]]
    assert spec["panels"][0]["ylim2"] == [0, 1]
    assert spec["panels"][0]["marker"] == "s"
    assert spec["panels"][0]["axhlines2"][0]["label"] == "chance"
    plot.finish(wait=True)


# -- what is left in the notebook ----------------------------------------------------------------


def test_finish_leaves_a_png(kernel):
    from IPython.display import Image

    plot = LivePlot(range(20), "loss", progress=False)
    for step in plot:
        plot.log(loss=step)
    assert plot.mode == "js"
    assert plot.last_png.startswith(b"\x89PNG")
    assert isinstance(kernel.shown[-1], Image)  # the widget was replaced by the static image


def test_cell_end_waits_for_the_final_png(kernel):
    from IPython.display import Image

    plot = LivePlot("loss", progress=False)
    plot.log(0, loss=1.0)
    plot.finish()  # returns before the final PNG is drawn ...
    js._after_cell()  # ... which is shown before the cell ends, so headless clients record it
    assert isinstance(kernel.shown[-1], Image) and not js._FINALS


def _is_widget(shown, widget):
    """The widget's own MIME bundle (never the widget object, which ipywidgets 7 displays as a new output)."""
    view = isinstance(shown, dict) and shown.get("application/vnd.jupyter.widget-view+json")
    return bool(view) and view["model_id"] == widget.model_id


def test_cell_end_leaves_a_png_until_the_next_point(kernel):
    from IPython.display import Image

    plot = LivePlot("loss", progress=False)
    plot._js._stop.set()
    js._after_cell()  # nothing logged yet: nothing to draw
    assert len(kernel.shown) == 1 and _is_widget(kernel.shown[0], plot._js.widget)
    plot.log(0, loss=1.0)
    js._after_cell()  # e.g. a KeyboardInterrupt ended the cell before finish(); drawn before the cell ends
    assert isinstance(kernel.shown[-1], Image)
    js._after_cell()  # unchanged since: not drawn again
    plot.log(1, loss=0.5)  # the next cell carries on: the live widget comes back
    plot._js.flush()
    assert _is_widget(kernel.shown[-1], plot._js.widget)
    plot.finish(wait=True)
    assert isinstance(kernel.shown[-1], Image)


def test_gif_from_history(kernel, tmp_path):
    plot = LivePlot(range(30), "loss", backend="js", progress=False, refresh_seconds=0)
    for step in plot:
        plot.log(loss=step)
        plot._js.flush()  # one message per step: a timeline entry per step
    path = plot.save_gif(tmp_path / "run.gif")
    assert len(plot.frames) > 1 and (tmp_path / "run.gif").stat().st_size > 0, path
