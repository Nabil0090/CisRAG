from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cisrag.utils.config import load_all

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def norm(label):
    s = str(label).strip().lower()[:3]
    return {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dua": "dual"}.get(s)


def flag(v):
    if pd.isna(v):
        return None
    return int(str(v).strip().lower() in {"1", "1.0", "true", "yes", "t"})


def per_axis_correct(row):
    pred = {"promoter": (1, 0), "enhancer": (0, 1), "neither": (0, 0), "dual": (1, 1)}.get(norm(row["seqcls_label"]))
    gold = (flag(row["is_promoter"]), flag(row["is_enhancer"]))
    if pred is None or gold == (None, None):
        return None
    return all(g is None or g == p for g, p in zip(gold, pred))


def grade(cls):
    try:
        from baselines.adaptive_knn.benchmark import classification_correct
        rows = cls.assign(classification=cls["seqcls_label"].map(norm))
        return rows.apply(classification_correct, axis=1), "repo grading"
    except Exception:
        return cls.apply(per_axis_correct, axis=1), "per-axis grading"


def calibration_figure(cache, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), constrained_layout=True)

    cls = cache[cache["seqcls_label"].notna() & cache["seqcls_conf"].notna()].copy()
    cls["correct"], how = grade(cls)
    cls = cls[cls["correct"].notna()]
    cls["correct"] = cls["correct"].astype(bool)
    print(f"classifier accuracy on validation: {cls['correct'].mean():.1%} using {how} (should be about 92%)")
    bins = np.linspace(cls["seqcls_conf"].min(), 1.0, 26)
    a.hist(cls.loc[cls["correct"], "seqcls_conf"], bins=bins, color=BLUE, alpha=0.85,
           label=f"Correct (n={cls['correct'].sum()})", edgecolor="white", linewidth=0.5)
    a.hist(cls.loc[~cls["correct"], "seqcls_conf"], bins=bins, color=ORANGE, alpha=0.85,
           label=f"Incorrect (n={(~cls['correct']).sum()})", edgecolor="white", linewidth=0.5)
    a.set_xlabel("Classifier routing confidence $c$")
    a.set_ylabel("Validation items")
    a.set_title("(a) Classifier confidence", loc="left", fontsize=8)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(loc="upper left")

    sim = cache[cache["ann_sim"].notna()].copy()
    in_kb = sim["expected_gene"].notna()
    bins = np.linspace(min(0.5, sim["ann_sim"].min()), 1.0, 26)
    b.hist(sim.loc[in_kb, "ann_sim"].clip(upper=1.0), bins=bins, color=BLUE, alpha=0.85,
           label=f"In KB (n={in_kb.sum()})", edgecolor="white", linewidth=0.5)
    b.hist(sim.loc[~in_kb, "ann_sim"].clip(upper=1.0), bins=bins, color=ORANGE, alpha=0.85,
           label=f"Held out (n={(~in_kb).sum()})", edgecolor="white", linewidth=0.5)
    b.set_xlabel("Top-1 4-mer cosine similarity $s(x)$")
    b.set_ylabel("Validation items")
    b.set_title("(b) Knowledge-base similarity", loc="left", fontsize=8)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(loc="upper left")

    fig.savefig(out)
    print(f"saved {out}")


TYPE_ACC = {
    "Omni-DNA":     {"Classifier only": (92.1, 92.9, 92.6), "+ Qwen2.5": (92.1, 96.8, 96.9), "+ Llama-3.1": (91.8, 93.9, 93.3)},
    "Adaptive kNN": {"Classifier only": (82.2, 75.2, 77.9), "+ Qwen2.5": (83.9, 91.0, 94.5), "+ Llama-3.1": (82.2, 75.8, 80.7)},
}
TYPES = ["Type A", "Type C-1", "Type C-2"]
SERIES = {"Classifier only": MUTED, "+ Qwen2.5": BLUE, "+ Llama-3.1": ORANGE}
MARKERS = {"Classifier only": "o", "+ Qwen2.5": "s", "+ Llama-3.1": "D"}


def type_figure(out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True, sharex=True, layout="constrained")
    ys = np.arange(len(TYPES))[::-1]
    for ax, (clf, rows) in zip(axes, TYPE_ACC.items()):
        for y, i in zip(ys, range(len(TYPES))):
            vals = [rows[k][i] for k in SERIES]
            ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2, zorder=1)
        for name, color in SERIES.items():
            ax.scatter([rows[name][i] for i in range(len(TYPES))], ys, s=34, color=color,
                       marker=MARKERS[name], edgecolor="white", linewidth=1.2, zorder=3, label=name)
        ax.set_title(clf, loc="left", fontsize=8)
        ax.set_yticks(ys, TYPES)
        ax.set_xlim(72, 100)
        ax.set_xlabel("Classification accuracy (%)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.5, len(TYPES) - 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=7, handletextpad=0.3)
    fig.savefig(out)
    print(f"saved {out}")


def main():
    cfg = load_all()
    out_dir = Path("experiments/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = pd.read_csv(Path(cfg["paths"]["results"]) / "calibration_cache.csv")
    calibration_figure(cache, out_dir / "fig_calibration.pdf")
    type_figure(out_dir / "fig_classifier_types.pdf")


if __name__ == "__main__":
    main()