"""set_errorbar draws vertical bars on one metric's points, sized by another logged metric that is never drawn itself."""

import numpy as np
import pytest
from matplotlib.colors import to_rgb

from liveplot import LivePlot
from liveplot.liveplot import _FigureRenderer


def _curve_axes(fig):
    return [ax for ax in fig.axes if ax.get_visible()]


def _bars(ax):
    """The error-bar segments on an axes, as a list of ((x, y_low), (x, y_high))."""
    out = []
    for coll in ax.collections:
        out.extend([tuple(map(tuple, seg)) for seg in coll.get_segments()])
    return out


def _log_run(p):
    for step in range(10):
        p.log(step, train_loss=1.0 / (step + 1))
        if step % 3 == 0:
            p.log(step, test_acc=0.5 + 0.04 * step, test_acc_err=0.01 * (step + 1))


def test_error_metric_gets_no_panel_line_or_legend_but_is_recorded():
    p = LivePlot("train_loss | train_acc", "test_loss | test_acc", show=False, progress=False)
    p["test_acc"].set_errorbar("test_acc_err")
    _log_run(p)
    assert len(p.panels) == 2
    assert all("test_acc_err" not in panel.metrics for panel in p.panels)
    assert p.data["test_acc_err"] == ([0, 3, 6, 9], [0.01, 0.04, 0.07, 0.1])
    fig = p.figure()
    labels = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    assert "test_acc_err" not in labels and "test_acc" in labels
    assert all(line.get_label() != "test_acc_err" for ax in fig.axes for line in ax.get_lines())


def test_bar_segments_match_logged_values_on_right_axis():
    p = LivePlot("train_loss | test_acc", show=False, progress=False)
    p["test_acc"].set_errorbar("test_acc_err")
    _log_run(p)
    ax, ax2 = _curve_axes(p.figure())
    assert _bars(ax) == []
    want = [((x, y - e), (x, y + e)) for x, y, e in zip(p.data["test_acc"][0], p.data["test_acc"][1], p.data["test_acc_err"][1])]
    np.testing.assert_allclose(_bars(ax2), want)
    (coll,) = ax2.collections
    assert np.allclose(coll.get_colors()[0][:3], to_rgb(ax2.get_lines()[0].get_color()))  # the metric's colour


def test_points_without_an_error_get_no_bar():
    p = LivePlot("acc", show=False, progress=False)
    p["acc"].set_errorbar("acc_err")
    p.log(0, acc=0.5, acc_err=0.1)
    p.log(1, acc=0.6)
    p.log(2, acc=0.7, acc_err=0.05)
    (ax,) = _curve_axes(p.figure())
    np.testing.assert_allclose(_bars(ax), [((0, 0.4), (0, 0.6)), ((2, 0.65), (2, 0.75))])


def test_autoscale_includes_bar_ends_and_ylim_wins():
    p = LivePlot("acc", show=False, progress=False)
    p["acc"].set_errorbar("acc_err")
    p.log(0, acc=0.5, acc_err=0.4)
    p.log(1, acc=0.5, acc_err=0.0)
    (ax,) = _curve_axes(p.figure())
    lo, hi = ax.get_ylim()
    assert lo <= 0.1 and hi >= 0.9
    p["acc"].set_ylim(0.3, 0.7)
    (ax,) = _curve_axes(p.figure())
    assert ax.get_ylim() == (0.3, 0.7)
    assert len(_bars(ax)) == 2


def test_bars_on_raw_points_when_smoothed():
    p = LivePlot("acc", show=False, progress=False, smooth=0.9)
    p["acc"].set_errorbar("acc_err")
    ys = [0.1, 0.9, 0.2, 0.8]
    for x, y in enumerate(ys):
        p.log(x, acc=y, acc_err=0.05)
    (ax,) = _curve_axes(p.figure())
    np.testing.assert_allclose([(lo[1] + hi[1]) / 2 for lo, hi in _bars(ax)], ys)


def test_error_logged_first_moves_off_its_panel():
    p = LivePlot("loss", show=False, progress=False)
    p.log(0, loss=1.0, acc=0.5, acc_err=0.1)  # acc and acc_err get a panel each
    assert len(p.panels) == 3
    p["acc"].set_errorbar("acc_err")
    assert [panel.metrics for panel in p.panels] == [["loss"], ["acc"]]
    (_, ax) = _curve_axes(p.figure())
    np.testing.assert_allclose(_bars(ax), [((0, 0.4), (0, 0.6))])


def test_shared_panel_without_layout():
    p = LivePlot(show=False, progress=False)
    p.log(0, loss=1.0, acc=0.5, acc_err=0.1)
    p["acc"].set_errorbar("acc_err")
    assert p.panels[0].metrics == ["loss", "acc"] and p.panels[0].spec["title"] == "loss / acc"


def test_none_removes_bars_and_draws_the_error_metric():
    p = LivePlot("acc", show=False, progress=False)
    p["acc"].set_errorbar("acc_err")
    p.log(0, acc=0.5, acc_err=0.1)
    p["acc"].set_errorbar(None)
    assert [panel.metrics for panel in p.panels] == [["acc"], ["acc_err"]]
    assert all(_bars(ax) == [] for ax in _curve_axes(p.figure()))


def test_axis_with_several_metrics_needs_metric_argument():
    p = LivePlot("a b", show=False, progress=False)
    with pytest.raises(AssertionError):
        p.panels[0].left.set_errorbar("a_err")
    p.panels[0].left.set_errorbar("b_err", metric="b")
    p["a"].set(errorbar="a_err")
    assert p.panels[0].spec["errorbars"] == {"b": "b_err", "a": "a_err"}
    with pytest.raises(AssertionError):
        p["a"].set_errorbar("a")


def test_dict_layout_form():
    p = LivePlot({"metrics": ["acc"], "errorbars": {"acc": "acc_err"}}, show=False, progress=False)
    p.log(0, acc=0.5, acc_err=0.1)
    assert len(p.panels) == 1
    (ax,) = _curve_axes(p.figure())
    np.testing.assert_allclose(_bars(ax), [((0, 0.4), (0, 0.6))])


def test_renderer_updates_bars_in_place():
    p = LivePlot("acc", show=False, progress=False)
    p["acc"].set_errorbar("acc_err")
    r = _FigureRenderer(p._specs, None, p._layout)
    r.add(0, {"acc": 0.5, "acc_err": 0.1})
    r.render()
    coll = r.errorbars["acc"][1]
    r.add(1, {"acc": 0.6, "acc_err": 0.2})
    r.render()
    assert r.errorbars["acc"][1] is coll and len(coll.get_segments()) == 2


def test_record_and_finish_in_render_process():
    p = LivePlot(range(30), "loss | acc", show=False, progress=False, record=True, refresh_seconds=0)
    p["acc"].set_errorbar("acc_err")
    assert p.mode == "process"
    for step in p:
        p.log(loss=1.0 / (step + 1))
        if step % 10 == 0:
            p.log(acc=0.5, acc_err=0.1)
    assert p.frames and p.last_png.startswith(b"\x89PNG")
    assert len(p.panels) == 1 and "acc_err" in p.data


def test_thread_mode(monkeypatch):
    monkeypatch.setattr(LivePlot, "_start_process", lambda self: (_ for _ in ()).throw(RuntimeError("no processes")))
    with pytest.warns(UserWarning):
        p = LivePlot("loss | acc", show=False, progress=False, record=True, refresh_seconds=0)
    assert p.mode == "thread"
    p["acc"].set_errorbar("acc_err")
    p.log(0, loss=1.0, acc=0.5, acc_err=0.1)
    p.finish()
    assert p.frames
    _, ax2 = _curve_axes(p._renderer.fig)
    np.testing.assert_allclose(_bars(ax2), [((0, 0.4), (0, 0.6))])
