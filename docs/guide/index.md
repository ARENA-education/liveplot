# Guide

One feature per page. Start with the x-axis.

- [The x-axis and `total`](x-axis.md): what advances x; `total`, `fixed_x`, `initial`, `unit`, `unit_scale`, `si_xticks`.
- [Panels and layout strings](panels.md): one string per panel, `|` for a right-hand axis, the grid.
- [Logging at different rates](logging.md): per-step beside per-epoch metrics; reading values back; `show=False`.
- [Customising axes](axes.md): titles, labels, limits, scales, markers, with matplotlib's names.
- [Reference lines](reference-lines.md): `axhline` and `axvline`.
- [Images with `subplots` and `imshow`](images.md): samples beside the loss curves.
- [Smoothing and log axes](smoothing.md): wandb's EMA, log y-axes.
- [Saving and recording](saving.md): a matplotlib figure, a GIF of the run.
- [Backends: widget or PNG frames](backends.md): what a notebook shows, what gets saved, `backend=`.
- [How it works](how-it-works.md): the render process, the bar, interrupts, scripts.

Every class and method: [API reference](../api.md).
