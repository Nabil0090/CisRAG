# CisRAG

**Confidence-routed agentic retrieval-augmented generation for promoter and enhancer reasoning from raw DNA sequence.**

CisRAG answers natural-language questions about a DNA sequence or a gene, such as *"Is this sequence a promoter, an enhancer, or neither, and which gene does it belong to?"*. Instead of asking a language model to read DNA directly, it coordinates three specialised evidence sources and lets the LLM write the final answer from their outputs.

| Source | What it does | Implementation |
|---|---|---|
| **SeqCls** | Classifies a sequence as promoter / enhancer / neither / dual | Two fine-tuned binary heads on [Omni-DNA-116M](https://huggingface.co/zehui127/Omni-DNA-116M) |
| **AnnLookup** | Retrieves the regulatory annotation (gene, type, function) | Knowledge base of EPDnew promoters + ENCODE SCREEN enhancers, FAISS 4-mer index and exact gene-symbol lookup |
| **MotifScan** | Finds transcription-factor binding motifs | FIMO-style scanning with [memelite](https://github.com/jmschrei/memesuite-lite) over JASPAR 2026 CORE vertebrates (962 matrices), reporting the five best motifs with a site at $p < 10^{-4}$ |

A rule-based router decides which sources a question needs. When the classifier is uncertain (confidence below $T_1 = 0.92$, or both heads fire), it **escalates** to the knowledge base for corroboration. Knowledge-base matches below $T_2 = 0.93$ are reported as an explicit **abstention** rather than a nearest-neighbour guess.

```
question ──► Decompose ──► capability set K
                              │
          ┌───────────────────┼────────────────────┐
          ▼                   ▼                    ▼
   SeqCls (Omni-DNA)   AnnLookup (KB)        MotifScan (JASPAR)
          │  ▲                │                    │
          │  └─ escalate if   │  abstain if        │
          │     dual or c<T1  │  similarity < T2   │
          └───────────────────┴────────────────────┘
                              ▼
                 evidence E ──► LLM (Qwen2.5 / Llama-3.1) ──► answer
```

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Requirements](#2-requirements)
3. [Installation](#3-installation)
4. [Download the raw data](#4-download-the-raw-data)
5. [Build the knowledge base and indexes](#5-build-the-knowledge-base-and-indexes)
6. [Fine-tune the Omni-DNA classifier](#6-fine-tune-the-omni-dna-classifier)
7. [Build the evaluation set](#7-build-the-evaluation-set)
8. [Calibrate the thresholds](#8-calibrate-the-thresholds)
9. [Run the systems](#9-run-the-systems)
10. [Score the results and reproduce the paper](#10-score-the-results-and-reproduce-the-paper)
11. [Quick start: try CisRAG on one question](#11-quick-start-try-cisrag-on-one-question)
12. [Configuration reference](#12-configuration-reference)
13. [Troubleshooting](#13-troubleshooting)
14. [Citation and license](#14-citation-and-license)

---

## 1. Repository layout

```
CisRAG/
├── configs/                    YAML configuration (paths, model, KB, motif scanner, LLM)
├── data/
│   ├── raw/                    downloaded source files (not tracked; see Section 4)
│   ├── processed/              knowledge_base.csv, eval_genes.csv, gene_info.csv, ...
│   ├── vectorstore/            FAISS indexes and kb_metadata.csv
│   └── eval/                   val.csv (420 items) and test.csv (1,680 items)
├── models/omni_dna/            fine-tuned promoter and enhancer heads (created in Section 6)
├── src/cisrag/
│   ├── data/                   build_kb, fetch_gene_info, merge_kb, build_index, build_eval
│   ├── sources/                omni_dna.py, knowledge_base.py, motif_scanner.py
│   ├── routing/                decompose.py (capability rules), router.py (escalation)
│   ├── pipeline/               b1 ... b6 runners, evidence formatting, prompts, Ollama client
│   └── utils/                  config loader, logging, seeding
├── baselines/
│   ├── adaptive_knn/           B7: adaptive-k kNN classifier (Datta et al., 2025)
│   └── generag/                B8: GeneRAG-style semantic gene lookup with MMR
├── scripts/                    training, calibration, scoring, plotting, sanity checks
└── experiments/results/        per-system result CSVs and summary tables
```

The evaluated systems:

| ID | System | Classifier | Knowledge base | Motif | Routing | Escalation |
|---|---|---|---|---|---|---|
| B1 | LLM-Only | – | – | – | – | – |
| B2 | SeqCls-Only | Omni-DNA | – | – | fixed | – |
| B3 | KB-Only | – | exact / 4-mer | – | fixed | – |
| B4 | Retrieve-All | Omni-DNA | exact / 4-mer | ✓ | query everything | – |
| B5 | LLM-Router | Omni-DNA | exact / 4-mer | ✓ | LLM picks sources | – |
| **B6** | **CisRAG** | Omni-DNA | exact / 4-mer | ✓ | rules + confidence | ✓ |
| B7 | AdaKNN-RAG | adaptive kNN | exact / 4-mer | ✓ | rules + confidence | ✓ |
| B8 | GeneRAG-L | Omni-DNA | dense text + MMR | ✓ | rules + confidence | ✓ |

---

## 2. Requirements

| Component | Version / note |
|---|---|
| OS | Tested on Windows 11 (PowerShell). Linux and macOS work with the same commands. |
| Python | 3.10 |
| GPU | NVIDIA GPU recommended for fine-tuning (we used an RTX 4060 laptop GPU, 8 GB). Inference runs on CPU but is slower. |
| [Ollama](https://ollama.com) | Serves the LLMs and the GeneRAG embedding model locally |
| Disk | ~10 GB for data, checkpoints and Ollama models |
| Internet | Needed once, to download datasets, fetch enhancer sequences from the UCSC API and gene summaries from NCBI |

---

## 3. Installation

```bash
git clone https://github.com/Nabil0090/CisRAG.git
cd CisRAG

python -m venv cisrag_env
# Windows:      cisrag_env\Scripts\activate
# Linux/macOS:  source cisrag_env/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
```

Omni-DNA loads with `trust_remote_code=True` and needs the OLMo package. The exact training environment is pinned in `requirements_train.lock`:

```bash
pip install -r requirements_train.lock
```

Install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) if `pip` installed the CPU-only build.

**Ollama models.** Install Ollama, start it, and pull the three models:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
ollama pull nomic-embed-text      # only needed for the GeneRAG-L baseline (B8)
```

Ollama must be running at `http://localhost:11434` whenever you run a system.

**API key.** Copy `.env.example` to `.env` and add your own [NCBI API key](https://www.ncbi.nlm.nih.gov/account/settings/), which is used to fetch gene summaries:

```
NCBI_API_KEY=your_key_here
```

**Check the setup:**

```bash
python scripts/verify_setup.py
```

---

## 4. Download the raw data

Place the following files exactly at these paths:

| File | Source | Path |
|---|---|---|
| Human non-TATA promoter sequences (FASTA) | [EPD / EPDnew](https://epd.expasy.org), *H. sapiens*, non-TATA promoters | `data/raw/epdnew/Hs_EPDnew_nonTATA.fa.txt` |
| Human EPDnew promoter coordinates (BED, hg38) | [EPD / EPDnew](https://epd.expasy.org) | `data/raw/epdnew/human_epdnew_hUmYh.bed` |
| ENCODE candidate enhancer-like elements (GRCh38 cCREs, ELS class) | [ENCODE SCREEN](https://screen.encodeproject.org) downloads | `data/raw/encode/GRCh38-cCREs.ELS.bed` |
| JASPAR CORE vertebrates, non-redundant PFMs (JASPAR format) | [JASPAR](https://jaspar.elixir.no/downloads/) | `data/raw/jaspar/JASPAR2026_CORE_vertebrates_non-redundant_pfms_jaspar.txt` |

The Genomic Benchmarks datasets `human_nontata_promoters` and `human_enhancers_cohn` download automatically through the `genomic-benchmarks` package the first time they are used.

---

## 5. Build the knowledge base and indexes

Run these from the repository root, in order:

```bash
# 5.1 Promoter + enhancer tables, nearest-gene linking (25 kb), gene-level 80/20 split.
#     Enhancer sequences are fetched from the UCSC Genome Browser API (hg38).
python -m cisrag.data.build_kb
#   -> data/processed/knowledge_base.csv   (indexed genes)
#   -> data/processed/eval_genes.csv       (genes reserved for evaluation)

# 5.2 Gene summaries from NCBI Gene (resumable; checkpoints every 500 genes)
python -m cisrag.data.fetch_gene_info
#   -> data/processed/gene_info.csv

# 5.3 Merge summaries into the knowledge base
python -m cisrag.data.merge_kb
#   -> data/processed/knowledge_base_enriched.csv

# 5.4 FAISS indexes over the knowledge base
python -m cisrag.data.build_index
#   -> data/vectorstore/kb_sequence.index   (4-mer composition, cosine)
#   -> data/vectorstore/kb_text.index
#   -> data/vectorstore/kb_metadata.csv     (row order matches the indexes)
```

Expected sizes: 52,876 knowledge-base entries (20,589 promoters, 32,287 enhancers) over 11,837 indexed genes, with 2,960 genes reserved for evaluation.

**Motif scanner.** The motif scanner needs no build step. It loads the JASPAR file, drops matrices with an average information content below 1.0 bit per position (962 of 1,019 remain), and scans each sequence on both strands with `memelite`, a Python implementation of FIMO. For every motif with a site at $p < 10^{-4}$ it keeps the best site, ranks motifs by that $p$-value, and returns the top five.

---

## 6. Fine-tune the Omni-DNA classifier

```bash
python scripts/train_omni_dna.py
```

This trains two independent binary heads on Genomic Benchmarks, each with an 85/15 train/validation split of the official training set, and evaluates them on the official test split:

| Head | Dataset | Output |
|---|---|---|
| Promoter | `human_nontata_promoters` | `models/omni_dna/promoter/` |
| Enhancer | `human_enhancers_cohn` | `models/omni_dna/enhancer/` |

Hyperparameters (`configs/model/omni_dna.yaml`): 4 epochs, batch size 8, learning rate $5\times10^{-6}$, maximum length 512 tokens, seed 42. The best checkpoint is selected by validation MCC.

---

## 7. Build the evaluation set

```bash
python -m cisrag.data.build_eval
#   -> data/eval/val.csv    (420 items, threshold calibration only)
#   -> data/eval/test.csv   (1,680 items, all reported results)
```

| Type | Question | Count (val + test) |
|---|---|---|
| A | Classify a sequence (Genomic Benchmarks test splits) | 600 |
| B | "What is known about the regulatory role of gene X?" (490 indexed, 210 reserved genes) | 700 |
| C-1 | Classify a sequence and name its gene (280 indexed, 120 reserved) | 400 |
| C-2 | Classify a sequence and choose its TF motif from four options | 400 |

The committed `data/eval/val.csv` and `data/eval/test.csv` are the exact files used in the paper. Use them as they are if you only want to reproduce the results.

---

## 8. Calibrate the thresholds

Calibration uses only `val.csv` and only deterministic source outputs, so no LLM is needed.

```bash
python scripts/calibrate_thresholds.py        # prints the T1 and T2 sweeps
python -m scripts.plot_calibration            # writes fig_t1_sweep.pdf/png and fig_t2_sweep.pdf/png
```

The source outputs are cached in `experiments/results/calibration_cache.csv`. Delete that file to recompute them from scratch.

| Threshold | Meaning | Value | Set in |
|---|---|---|---|
| $T_1$ | Escalate when classifier confidence is below this, or the label is *dual* | 0.92 | `configs/model/omni_dna.yaml` → `t1` |
| $T_2$ | Report a knowledge-base sequence match only at or above this cosine similarity | 0.93 | `configs/retrieval/kb.yaml` → `t2_sequence` |

The motif site cutoff ($p < 10^{-4}$, FIMO's default, set in `configs/retrieval_motif/motif.yaml` → `site_threshold`) is fixed, not calibrated.

---

## 9. Run the systems

Make sure Ollama is running, then run each system from the repository root. Every runner reads `data/eval/test.csv`, writes `experiments/results/<system>/<model>_results.csv`, checkpoints every 50 items, and **resumes automatically** if interrupted.

### B1–B6

```bash
# Qwen2.5-7B-Instruct
python -m cisrag.pipeline.b1.qwen      # LLM-Only
python -m cisrag.pipeline.b2.qwen      # SeqCls-Only
python -m cisrag.pipeline.b3.qwen      # KB-Only
python -m cisrag.pipeline.b4.qwen      # Retrieve-All
python -m cisrag.pipeline.b5.qwen      # LLM-Router
python -m cisrag.pipeline.b6.qwen      # CisRAG

# Llama-3.1-8B-Instruct: same modules with .llama
python -m cisrag.pipeline.b6.llama
```

### B7: AdaKNN-RAG (adaptive-k kNN classifier)

```bash
python -m baselines.adaptive_knn.build_index            # kNN indexes on the same 85% training split as Omni-DNA
python -m baselines.adaptive_knn.eval_classifier_only   # classifier accuracy before any LLM
python -m baselines.adaptive_knn.run_qwen
python -m baselines.adaptive_knn.run_llama
```

### B8: GeneRAG-L (dense gene retrieval with MMR)

```bash
python -m baselines.generag.build_index     # embeds the KB with nomic-embed-text via Ollama
python -m baselines.generag.calibrate       # picks the abstention threshold tau on val.csv
python -m baselines.generag.run_qwen
python -m baselines.generag.run_llama
```

### CisRAG without escalation (ablation)

Runs CisRAG on Type A and C-2 with escalation switched off, so the knowledge base is never added after classification:

```bash
python scripts/run_no_escalation.py --model qwen
python scripts/run_no_escalation.py --model llama
#   -> experiments/results/b6_no_escalation/<model>_results.csv
```

### Sanity checks (optional)

Run a few items per question type and print the evidence, raw LLM response and parsed answer:

```bash
python scripts/sanity_check_b6.py
python -m baselines.generag.sanity_check
```

---

## 10. Score the results and reproduce the paper

```bash
python scripts/final_evaluation.py              # B1–B6 x both backbones  -> experiments/results/final_summary.csv
python -m baselines.adaptive_knn.benchmark      # B7 vs B6 (Qwen), per-type accuracy, escalation, faithfulness
python -m baselines.adaptive_knn.llama_benchmark  # B7 vs B6 (Llama)
python -m baselines.generag.benchmark           # B8 vs B6, Type B gene lookup and abstention
python scripts/compare_baselines.py             # B4 vs B6 head-to-head
python scripts/compare_escalation.py            # CisRAG with vs without escalation (per-axis and exact-label accuracy)
python scripts/seen_unseen.py                   # accuracy on sequences with and without a knowledge-base match
python scripts/overlap_check.py                 # overlap between test, calibration and classifier training data
python scripts/time_systems.py --model qwen     # runtime and token cost on 100 test questions
```

`overlap_check.py` reads the Genomic Benchmarks training splits from the local `~/.genomic_benchmarks` cache and only reads files. `time_systems.py` writes a new, timestamped file to `experiments/results/timing/` and never overwrites earlier results.

| Paper result | Script |
|---|---|
| Main results and ablation (accuracy, abstention, motif, calls) | `scripts/final_evaluation.py`, `baselines/*/benchmark.py` |
| Threshold calibration figure | `scripts/calibrate_thresholds.py`, `scripts/plot_calibration.py` |
| Classifier accuracy by question type | `baselines/adaptive_knn/eval_classifier_only.py`, `baselines/adaptive_knn/benchmark.py` |
| Gene lookup: exact vs semantic retrieval | `baselines/generag/calibrate.py`, `baselines/generag/benchmark.py` |
| Routing behaviour and faithfulness | `baselines/adaptive_knn/benchmark.py` (escalation and `faithful_*` rows) |
| Ablation: with vs without escalation | `scripts/run_no_escalation.py`, `scripts/compare_escalation.py` |
| Seen vs unseen sequences | `scripts/seen_unseen.py` |
| Benchmark overlap checks | `scripts/overlap_check.py` |
| Runtime and token cost | `scripts/time_systems.py` |

**Metrics.**
- **Classification:** accuracy on the promoter or enhancer axis that the item is labelled on.
- **Gene:** accuracy on indexed genes.
- **Abstention:** the rate of correctly answering "unknown" for genes not in the knowledge base.
- **Motif:** accuracy over four options.
- **Calls:** the average number of sources queried per question.

Answer fields for sources a system did not query are cleared after parsing; the unedited LLM output is kept in the `raw_response` column.

---

## 11. Quick start: try CisRAG on one question

After Sections 3–6, or with the provided checkpoints placed in `models/omni_dna/`:

```python
from cisrag.utils.config import load_all
from cisrag.pipeline.llm import OllamaLLM
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.pipeline.b6.qwen import run_b6_qwen

cfg = load_all()
llm = OllamaLLM({**cfg["pipeline"], "model": "qwen2.5:7b-instruct"})
omni = OmniDNASource(cfg["model"])
kb = KnowledgeBaseSource(cfg["retrieval"])
motif = MotifScannerSource(cfg["retrieval_motif"])

row = {
    "id": "demo",
    "type": "C-2",
    "sequence": "PASTE_A_DNA_SEQUENCE_HERE",
    "question": "1. Classify this sequence: promoter, enhancer, or neither?\n"
                "2. Which TF binding motif is present? Options: ALX3, RFX4, TCFL5, Lhx1",
}
out = run_b6_qwen(row, llm, omni, kb, motif)
print(out["capabilities_used"], out["escalations_used"])
print(out["raw_response"])
```

The router recognises the question templates used in the benchmark: *"Classify this sequence…"*, *"Which gene does this region belong to?"*, *"What is known about the regulatory role of gene X?"* and *"Which TF binding motif is present?"*.

---

## 12. Configuration reference

| File | Key settings |
|---|---|
| `configs/config.yaml` | Seed (42) and all data, model and result paths, resolved relative to the repository root |
| `configs/model/omni_dna.yaml` | Base model, checkpoint paths, training hyperparameters, `t1` |
| `configs/retrieval/kb.yaml` | `vectorstore_dir`, `top_k`, `t2_sequence` |
| `configs/retrieval_motif/motif.yaml` | JASPAR path, `min_info_content` (1.0 bit/position), `site_threshold` ($10^{-4}$), `max_hits` (5) |
| `configs/pipeline/llm.yaml` | Default Ollama model, `temperature` (0.1), `timeout`. Each runner sets its own model name. |

---

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `cannot reach Ollama at http://localhost:11434` | Start Ollama (`ollama serve`, or open the Ollama app) and check `ollama list` |
| `checkpoints missing: models/omni_dna/...` | Run Section 6, or place the released checkpoints in `models/omni_dna/promoter` and `models/omni_dna/enhancer` |
| `metadata rows != sequence index` | `kb_metadata.csv` and `kb_sequence.index` are out of sync; rerun `python -m cisrag.data.build_index` |
| `NCBI_API_KEY not found in .env` | Create `.env` from `.env.example` (Section 3) |
| UCSC or NCBI requests failing | The scripts retry automatically; `fetch_gene_info` resumes from its last checkpoint, so rerun it |
| CUDA out of memory during training | Lower `batch_size` in `configs/model/omni_dna.yaml` |

---

## 14. Citation and license

If you use CisRAG, please cite:

```bibtex
@article{rafat2026cisrag,
  title  = {CisRAG: A Unified Agentic RAG System for Cis-Regulatory Question Answering},
  author = {Rafat, Nabil Walid and Faysal, Sm Azmain},
  year   = {2026}
}
```

Released under the license in [`LICENSE`](LICENSE). Data sources keep their own terms: EPD/EPDnew, ENCODE SCREEN, JASPAR, NCBI Gene, the UCSC Genome Browser and Genomic Benchmarks.
