"""Draw the model results for the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RED, GREY = "#a63a2e", "#b4b0a8"

results, limits, curve = (pd.read_csv(ROOT / "models" / f"{name}.csv") for name in ("results", "limits", "learning_curve"))
fig, (models, sure, sizes) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")

y = np.arange(len(results))
for offset, column, color, label in ((-0.2, "accuracy", RED, "TTC-3600 test"), (0.2, "other_source_accuracy", GREY, "TTC-4900")):
    bars = models.barh(y + offset, 100 * results[column], 0.38, color=color, label=label)
    models.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
models.set_yticks(y, results["model"].str.replace(", ", ",\n"))
models.invert_yaxis()
models.set(title="Accuracy of each model (%)", xlim=(0, 115))

for name, color in (("TTC-3600 test", RED), ("TTC-4900", GREY)):
    part = limits[limits["source"] == name]
    sure.plot(100 * part["share"], 100 * part["accuracy"], marker="o", color=color, label=name)
    chosen = part[part["limit"] == 0.6].iloc[0]
    sure.annotate("60% limit", (100 * chosen["share"], 100 * chosen["accuracy"]), xytext=(8, -14), textcoords="offset points", fontsize=9)
sure.invert_xaxis()
sure.set(title="Fewer answers, fewer mistakes", xlabel="Articles that get a category (%)", ylabel="Accuracy of these articles (%)")

sizes.plot(curve["articles"], 100 * curve["accuracy"], marker="o", color=RED)
sizes.set(title="Accuracy with fewer training articles", xlabel="Labelled articles", ylabel="Accuracy (%)", ylim=(70, 100))
fig.legend(*models.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
for ax in fig.axes:
    ax.spines[["top", "right"]].set_visible(False)
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs" / "results.png", dpi=120)
