import os
import pandas as pd
import matplotlib.pyplot as plt

from scripts.calibrate_thresholds import precompute, resolve_label, classification_correct
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.config import load_all

plt.rcParams.update({"font.family": "serif", "font.size": 10})

cfg = load_all()
val = pd.read_csv(cfg["paths"]["data_eval"] + "/val.csv")

cache_path = cfg["paths"]["results"] + "/calibration_cache.csv"
if os.path.exists(cache_path):
    cached = pd.read_csv(cache_path)
else:
    omni_dna = OmniDNASource(cfg["model"])
    kb = KnowledgeBaseSource(cfg["retrieval"])
    cached = precompute(val, omni_dna, kb)
    cached.to_csv(cache_path, index=False)

t1_grid = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
seq_rows = cached[cached["seqcls_label"].notna()].copy()

t1_acc, t1_esc = [], []
for t1 in t1_grid:
    resolved = seq_rows.apply(lambda r: resolve_label(r, t1), axis=1)
    correct = [classification_correct(r, res) for (_, r), res in zip(seq_rows.iterrows(), resolved)]
    correct = [c for c in correct if c is not None]
    t1_acc.append(sum(correct) / len(correct) if correct else 0)
    escalate = (seq_rows["seqcls_label"] == "dual") | (seq_rows["seqcls_conf"] < t1)
    t1_esc.append(escalate.mean())

t2_grid = [0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99]
known = cached[cached["expected_gene"].notna() & cached["ann_sim"].notna()]
unseen = cached[cached["expected_gene"].isna() & cached["ann_sim"].notna()]

t2_recall = [(known["ann_sim"] >= t2).mean() for t2 in t2_grid]
t2_abstain = [(unseen["ann_sim"] < t2).mean() for t2 in t2_grid]

pd.DataFrame({"t1": t1_grid, "accuracy": t1_acc, "escalation_rate": t1_esc}).to_csv("t1_sweep.csv", index=False)
pd.DataFrame({"t2": t2_grid, "recall": t2_recall, "abstention": t2_abstain}).to_csv("t2_sweep.csv", index=False)

fig1, ax1 = plt.subplots(figsize=(5, 3.8))
ax1.plot(t1_grid, t1_acc, marker="o", markersize=4, color="#1f77b4")
ax1.axvline(0.92, color="#d62728", linestyle="--", linewidth=1)
ax1.set_xlabel("$T_1$")
ax1.set_ylabel("Classification accuracy")
ax1.set_title("Classifier escalation threshold")
ax1.spines["top"].set_visible(False)
ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

ax1b = ax1.twinx()
ax1b.plot(t1_grid, t1_esc, marker="s", markersize=4, color="#7f7f7f", linestyle=":")
ax1b.set_ylabel("Escalation rate")

fig1.tight_layout()
fig1.savefig("fig_t1_sweep.pdf", bbox_inches="tight")
fig1.savefig("fig_t1_sweep.png", dpi=200, bbox_inches="tight")

fig2, ax2 = plt.subplots(figsize=(5, 3.8))
ax2.plot(t2_grid, t2_recall, marker="o", markersize=4, color="#2ca02c", label="In-KB recall")
ax2.plot(t2_grid, t2_abstain, marker="s", markersize=4, color="#9467bd", label="Held-out abstention")
ax2.axvline(0.95, color="#d62728", linestyle="--", linewidth=1)
ax2.set_xlabel("$T_2$")
ax2.set_ylabel("Fraction of queries")
ax2.set_title("KB similarity threshold")
ax2.legend(fontsize=8)
ax2.spines["top"].set_visible(False)
ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

fig2.tight_layout()
fig2.savefig("fig_t2_sweep.pdf", bbox_inches="tight")
fig2.savefig("fig_t2_sweep.png", dpi=200, bbox_inches="tight")

print("saved")