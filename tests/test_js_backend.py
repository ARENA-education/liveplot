"""backend="js" (prototype): the widget gets only new points, finish() leaves a PNG, save_gif replays the history."""

import array

import pytest

pytest.importorskip("anywidget")

import liveplot.liveplot as lp  # noqa: E402
from liveplot import LivePlot  # noqa: E402


class _Handle:
    def __init__(self):
        self.shown = []

    def update(self, obj, **kwargs):
        self.shown.append(obj)


@pytest.fixture
def handle(monkeypatch):
    h = _Handle()
    monkeypatch.setattr(lp.LivePlot, "_make_display_handle", staticmethod(lambda: h))
    return h


def _sent(widget, monkeypatch):
    msgs = []
    monkeypatch.setattr(widget, "send", lambda content, buffers=None: msgs.append((content, buffers)))
    return msgs


def test_sends_only_new_points(handle, monkeypatch):
    plot = LivePlot("loss | acc", backend="js", progress=False)
    assert plot.mode == "js"
    msgs = _sent(plot._js.widget, monkeypatch)
    plot._js._stop.set()  # flush by hand, not on the timer
    for step in range(5):
        plot.log(step, loss=1.0 / (step + 1), acc=step / 5)
    plot._js.flush()
    plot.log(5, loss=0.1)
    plot._js.flush()
    assert len(msgs) == 2
    (first, buf1), (second, buf2) = msgs
    assert first["names"] == ["loss", "acc"] and first["counts"] == [5, 5]
    values = array.array("d", buf1[0])
    assert list(values[:5]) == [0, 1, 2, 3, 4] and values[5] == 1.0  # loss: xs then ys
    assert second == {"t": "d", "names": ["loss"], "counts": [1]}
    assert list(array.array("d", buf2[0])) == [5.0, 0.1]


def test_layout_goes_in_the_spec(handle):
    plot = LivePlot("loss | acc", backend="js", progress=False)
    plot["acc"].set_ylim(0, 1)
    plot["acc"].axhline(0.5, "chance")
    plot.log(0, loss=1, acc=0.5, other=3)  # an unplaced metric: a panel of its own
    spec = plot._js.widget.spec
    assert [p["metrics"] for p in spec["panels"]] == [["loss"], ["other"]]
    assert spec["panels"][0]["ylim2"] == [0, 1]
    assert spec["panels"][0]["axhlines2"][0]["label"] == "chance"
    plot.finish(wait=True)


def test_finish_leaves_a_png(handle):
    from IPython.display import Image

    plot = LivePlot(range(20), "loss", backend="js", progress=False)
    for step in plot:
        plot.log(loss=step)
    assert plot.last_png.startswith(b"\x89PNG")
    assert isinstance(handle.shown[-1], Image)  # the widget was replaced by the static image


def test_gif_from_history(handle, tmp_path):
    plot = LivePlot(range(30), "loss", backend="js", progress=False, refresh_seconds=0)
    for step in plot:
        plot.log(loss=step)
        plot._js.flush()  # one message per step: a timeline entry per step
    path = plot.save_gif(tmp_path / "run.gif")
    assert len(plot.frames) > 1 and (tmp_path / "run.gif").stat().st_size > 0, path


def test_no_anywidget_falls_back(handle, monkeypatch):
    import liveplot._js as js

    monkeypatch.setattr(js, "_widget_class", lambda: (_ for _ in ()).throw(ImportError("no anywidget")))
    with pytest.warns(UserWarning, match="backend='js' unavailable"):
        plot = LivePlot("loss", backend="js", progress=False)
    assert plot.mode == "process"
    plot.finish()
    auto = LivePlot("loss", backend="auto", progress=False)  # "auto" falls back quietly
    assert auto.mode == "process"
    auto.finish()
