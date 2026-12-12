# %% [markdown]
# # liveplot's JS backend: a notebook to check a frontend with
#
# In a notebook, `LivePlot` uses the JS backend by default. It draws the curves in the browser (an anywidget with uPlot inlined, no CDN). The
# kernel sends only the new points, at most 10 messages a second. At `finish()` the widget is
# replaced by a static PNG of the final figure, so a saved notebook shows the plot everywhere.
#
# Run the cells in order. **What to check** in each frontend:
#
# 1. Cell 3: the plot appears and grows smoothly (several updates a second) while the tqdm bar runs.
#    Hovering a panel shows the values under the cursor in its title line.
# 2. When the loop ends, the plot is swapped for a PNG: it should look nearly the same (matplotlib's
#    fonts). Right-click the plot: it should be an image you can copy/save.
# 3. Save the notebook, close it, shut the kernel down, reopen it: the PNG is still there.
#    (Also: does it show on GitHub / nbviewer if you push it?)
# 4. Cell 5: the GIF is written from the logged history and shown.
# 5. Cell 6: the PNG backend (`backend="png"`), for comparison.
#
# If a frontend can't show the widget you see a text line such as `LivePlotWidget(...)` or an
# error box during the run; the final PNG should still replace it at the end. Students can then
# set `LIVEPLOT_BACKEND=png` (or pass `backend="png"`) to get the PNG frames back.
#
# **VS Code**: needs the Jupyter extension's ipywidgets 8 support (current versions have it); the
# widget's JavaScript loads from the kernel, not a CDN, so it should work offline.
#
# **Colab**: Colab only renders third-party widgets with its custom widget manager. The JS backend
# calls `google.colab.output.enable_custom_widget_manager()` for you when it sees Colab; anywidget
# itself does not need anything else. If nothing shows, run the call below by hand first, and
# report it. Note that Colab may ask "Allow third-party widgets?" once.

# %%
# %pip install -q "liveplot[notebook] @ git+https://github.com/ARENA-education/liveplot.git@js-widget-prototype"
# Colab only, if the widget doesn't show:  from google.colab import output; output.enable_custom_widget_manager()

# %%
import math
import random

from IPython.display import Image, display

from liveplot import LivePlot

# %% [markdown]
# ## A fast 5000-step loop: two panels with twin axes, smoothing, markers, axhline, error bars

# %%
n_steps = 5000
rng = random.Random(0)
plot = LivePlot(range(n_steps), "train_loss | train_acc", "test_loss | test_acc")  # no backend: "auto"
plot.panels[0].set_smooth(0.9)
plot["train_acc"].set_ylim(0, 1)
plot["test_acc"].set_ylim(0, 1)
plot["test_loss"].set_marker("s")
plot["test_acc"].set_marker("^")
plot["test_acc"].axhline(0.5, "chance")
plot["test_acc"].set_errorbar("test_acc_std")  # error bars sized by another logged metric
for step in plot:
    loss = 2.3 * math.exp(-step / 1200) + 0.1 + 0.3 * rng.random()
    acc = 1 - 0.9 * math.exp(-step / 1000) - 0.15 * rng.random()
    plot.log(train_loss=loss, train_acc=acc)
    if step % 250 == 0:
        plot.log(test_loss=loss + 0.1, test_acc=acc - 0.05, test_acc_std=0.08 * math.exp(-step / 3000))
    if step == 2500:
        plot.axvline(label="lr drop")
print("mode:", plot.mode)  # "js" if the widget backend was used, "process" if it fell back to PNG frames

# %% [markdown]
# ## A GIF of the run, drawn afterwards from the history (one frame per second of the run)

# %%
plot.save_gif("js_demo.gif", speedup=2)
display(Image(filename="js_demo.gif"))

# %% [markdown]
# ## The same loop with the PNG backend, for comparison

# %%
plot = LivePlot(range(n_steps), "train_loss | train_acc", "test_loss | test_acc", backend="png")
plot.panels[0].set_smooth(0.9)
plot["train_acc"].set_ylim(0, 1)
plot["test_acc"].set_ylim(0, 1)
plot["test_loss"].set_marker("s")
plot["test_acc"].set_marker("^")
plot["test_acc"].axhline(0.5, "chance")
plot["test_acc"].set_errorbar("test_acc_std")
for step in plot:
    loss = 2.3 * math.exp(-step / 1200) + 0.1 + 0.3 * rng.random()
    acc = 1 - 0.9 * math.exp(-step / 1000) - 0.15 * rng.random()
    plot.log(train_loss=loss, train_acc=acc)
    if step % 250 == 0:
        plot.log(test_loss=loss + 0.1, test_acc=acc - 0.05, test_acc_std=0.08 * math.exp(-step / 3000))
