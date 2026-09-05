import random

import pandas as pd

from cisrag.sources.knowledge_base import KnowledgeBaseSource, _looks_like_sequence
from cisrag.utils.config import load_all

cfg = load_all()
kb = KnowledgeBaseSource(cfg["retrieval"], cfg["model"])
meta = pd.read_csv(cfg["retrieval"]["vectorstore_dir"] + "/kb_metadata.csv")
meta["summary"] = meta["summary"].fillna("")

eval_genes = pd.read_csv(cfg["paths"]["data_processed"] + "/eval_genes.csv")

random.seed(42)


def show(label, result, expect=""):
    status = "ABSTAIN" if result.content is None else "MATCH"
    gene = result.content["gene"] if result.content else "-"
    typ = result.content["type"] if result.content else "-"
    print(f"{label:<42} {status:<8} {result.score:6.3f}  {gene:<12} {typ:<10} {expect}")


def section(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


section("1. SEQUENCE — sanity")

promoters = meta[meta["type"] == "promoter"]
enhancers = meta[meta["type"] == "enhancer"]

for i in range(3):
    row = promoters.iloc[i]
    show(f"self-match promoter [{row['gene']}]", kb.search(row["sequence"], True), "expect ~1.0")

for i in range(3):
    row = enhancers.iloc[i]
    show(f"self-match enhancer [{row['gene']}]", kb.search(row["sequence"], True), "expect ~1.0")


section("2. SEQUENCE — held-out genes (should NOT be in KB)")

held = eval_genes[eval_genes["gene"].isin(meta["gene"]) == False]
print(f"held-out rows not in KB: {len(held)}\n")

for i in range(min(5, len(held))):
    row = held.iloc[i]
    show(f"held-out [{row['gene']}] {row['type']}", kb.search(row["sequence"], True), "unseen gene")


section("3. SEQUENCE — mutations of a known sequence")

base = promoters.iloc[0]
seq = base["sequence"]
print(f"base: {base['gene']} ({len(seq)}bp)\n")

show("exact", kb.search(seq, True), "expect ~1.0")

for frac in [0.05, 0.10, 0.25, 0.50]:
    chars = list(seq)
    n = int(len(chars) * frac)
    for pos in random.sample(range(len(chars)), n):
        chars[pos] = random.choice("ACGT")
    show(f"mutated {int(frac*100)}%", kb.search("".join(chars), True))

show("truncated to 50%", kb.search(seq[: len(seq) // 2], True))
show("first 50bp only", kb.search(seq[:50], True))
show("reversed", kb.search(seq[::-1], True))
show("all A", kb.search("A" * len(seq), True))
show("random sequence", kb.search("".join(random.choice("ACGT") for _ in range(len(seq))), True))


section("4. TEXT — gene name queries")

for i in range(5):
    row = meta.iloc[random.randrange(len(meta))]
    show(f"'{row['gene']}'", kb.search(row["gene"], False), row["type"])

section("5. TEXT — natural language questions")

g = promoters.iloc[0]["gene"]
questions = [
    f"which tissue is {g} active in",
    f"what does the {g} gene do",
    f"{g} promoter function",
    f"tell me about {g}",
    g,
]
for q in questions:
    show(f"'{q[:38]}'", kb.search(q, False))


section("6. TEXT — nonsense / out of domain")

for q in ["banana bread recipe", "what is the capital of France", "ZZZZZ9999 fake gene", "asdfghjkl"]:
    show(f"'{q}'", kb.search(q, False), "expect ABSTAIN")


section("7. EDGE CASES")

edge = {
    "empty string": "",
    "single char": "A",
    "20 A's": "A" * 20,
    "whitespace only": "   ",
    "lowercase seq": promoters.iloc[0]["sequence"].lower(),
    "seq with newlines": promoters.iloc[0]["sequence"][:100] + "\n" + promoters.iloc[0]["sequence"][100:],
    "seq with N's": promoters.iloc[0]["sequence"][:50] + "N" * 20 + promoters.iloc[0]["sequence"][70:],
    "very long seq": promoters.iloc[0]["sequence"] * 5,
}

for label, val in edge.items():
    detected = _looks_like_sequence(val)
    try:
        r = kb.query(val)
        show(f"{label} (as_seq={detected})", r)
    except Exception as e:
        print(f"{label:<42} ERROR    {type(e).__name__}: {e}")


section("8. SEQUENCE/TEXT DETECTION")

cases = [
    ("ACGTACGTACGTACGTACGTACGT", True),
    ("which tissue is CFTR active in", False),
    ("CFTR", False),
    ("ACGT", False),
    ("ACGTACGTACGTACGTACGTNNNN", True),
    ("the sequence ACGTACGTACGTACGTACGT is here", False),
    (promoters.iloc[0]["sequence"], True),
]
for text, expected in cases:
    got = _looks_like_sequence(text)
    mark = "ok" if got == expected else "MISMATCH"
    print(f"{text[:45]:<48} detected={got!s:<6} expected={expected!s:<6} {mark}")


section("9. SCORE DISTRIBUTION (for T2 calibration)")

n = 200
seq_scores, text_scores = [], []

for _ in range(n):
    row = meta.iloc[random.randrange(len(meta))]
    seq_scores.append(kb.search(row["sequence"], True).score)
    text_scores.append(kb.search(f"which tissue is {row['gene']} active in", False).score)

held_scores = []
for i in range(min(n, len(held))):
    held_scores.append(kb.search(held.iloc[i]["sequence"], True).score)


def stats(name, xs):
    xs = sorted(xs)
    print(
        f"{name:<28} n={len(xs):<5} min={xs[0]:.3f}  p25={xs[len(xs)//4]:.3f}  "
        f"med={xs[len(xs)//2]:.3f}  p75={xs[3*len(xs)//4]:.3f}  max={xs[-1]:.3f}"
    )


stats("in-KB sequence self-match", seq_scores)
stats("held-out sequence", held_scores)
stats("text question (in-KB gene)", text_scores)

print()
print("T2 must separate the in-KB and held-out sequence distributions.")
print("Text scores are on a different scale — likely needs its own threshold.")

section("10. T2 SWEEP")

in_kb = [kb.search(meta.iloc[random.randrange(len(meta))]["sequence"], True).score for _ in range(300)]
out_kb = [kb.search(held.iloc[i]["sequence"], True).score for i in range(min(300, len(held)))]

print(f"{'T2':<8}{'in-KB match %':<16}{'held-out abstain %':<20}")
for t2 in [0.85, 0.90, 0.93, 0.95, 0.97, 0.99]:
    tp = sum(1 for s in in_kb if s >= t2) / len(in_kb)
    tn = sum(1 for s in out_kb if s < t2) / len(out_kb)
    print(f"{t2:<8.2f}{tp:<16.1%}{tn:<20.1%}")



import random

random.seed(7)

FAKE_GENE_PREFIXES = ["ZZ", "XQ", "QRT", "VVX", "KJZ", "WYP", "FQX", "NXZ"]
NONSENSE_SENTENCES = [
    "banana bread recipe with walnuts",
    "what is the capital of France",
    "how to fix a flat tire",
    "best hiking trails in Colorado",
    "asdfghjkl qwertyuiop",
    "the weather today is sunny",
    "how do airplanes fly",
    "recommend a good pizza place",
    "history of the roman empire",
    "how to learn guitar fast",
]


def fake_gene_name():
    prefix = random.choice(FAKE_GENE_PREFIXES)
    number = random.randint(100, 9999)
    return f"{prefix}{number}"


def make_nonsense_queries(n):
    queries = []
    for _ in range(n):
        r = random.random()
        if r < 0.4:
            queries.append(fake_gene_name())
        elif r < 0.7:
            queries.append(f"which tissue is {fake_gene_name()} active in")
        else:
            queries.append(random.choice(NONSENSE_SENTENCES))
    return queries


section("11. TEXT T2 SWEEP")

n = 200
real_genes = [meta.iloc[random.randrange(len(meta))] for _ in range(n)]

real_scores = [
    kb.search(f"which tissue is {row['gene']} active in", False).score for row in real_genes
]
fake_queries = make_nonsense_queries(n)
fake_scores = [kb.search(q, False).score for q in fake_queries]


def stats(name, xs):
    xs = sorted(xs)
    print(
        f"{name:<24} n={len(xs):<5} min={xs[0]:.3f}  p25={xs[len(xs)//4]:.3f}  "
        f"med={xs[len(xs)//2]:.3f}  p75={xs[3*len(xs)//4]:.3f}  max={xs[-1]:.3f}"
    )


stats("real gene queries", real_scores)
stats("nonsense queries", fake_scores)

print()
print(f"{'T2':<8}{'real match %':<16}{'nonsense abstain %':<20}")
for t2 in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
    tp = sum(1 for s in real_scores if s >= t2) / len(real_scores)
    tn = sum(1 for s in fake_scores if s < t2) / len(fake_scores)
    print(f"{t2:<8.2f}{tp:<16.1%}{tn:<20.1%}")

print()
overlap = sum(1 for r in real_scores for f in fake_scores if abs(r - f) < 0.01)
print("If no single T2 gives both columns >90%, the text index cannot")
print("reliably separate real gene queries from nonsense at this stage.")