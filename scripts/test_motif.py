import random

from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all

random.seed(42)

cfg = load_all()
scanner = MotifScannerSource(cfg["retrieval_motif"])
print(f"loaded {len(scanner.motifs)} motifs\n")


def section(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def show(label, result, note=""):
    hits = result.content
    top = f"{hits[0]['tf_name']} (p={hits[0]['p_value']:.2e})" if hits else "no hits"
    print(f"{label:<40} n_hits={len(hits):<4} top={top:<28} {note}")


def mutate(seq, frac):
    chars = list(seq)
    n = int(len(chars) * frac)
    for pos in random.sample(range(len(chars)), n):
        chars[pos] = random.choice("ACGT")
    return "".join(chars)


TATA_SEQ = "GGCTATAAAAGGGCGTCGCCTGCAGGTACCGATCGATCGG"


section("1. KNOWN MOTIF — TATA box")

show("TATA sequence", scanner.scan(TATA_SEQ), "expect TBP top hit")


section("2. NEGATIVE CONTROLS")

show("all A's (40bp)", scanner.scan("A" * 40))
show("all A's (200bp)", scanner.scan("A" * 200))
show("random x5 (avg)", scanner.scan("".join(random.choice("ACGT") for _ in range(200))))

random_hits = []
for _ in range(20):
    seq = "".join(random.choice("ACGT") for _ in range(200))
    r = scanner.scan(seq)
    random_hits.append(len(r.content))
print(f"\nrandom 200bp sequences (n=20): avg hits = {sum(random_hits)/len(random_hits):.1f}, "
      f"min = {min(random_hits)}, max = {max(random_hits)}")


section("3. MUTATION GRADIENT on the TATA hit")

base_result = scanner.scan(TATA_SEQ)
base_top_score = base_result.content[0]["p_value"] if base_result.content else 1.0
base_top_tf = base_result.content[0]["tf_name"] if base_result.content else "-"
print(f"base: {base_top_tf} at {base_top_score:.3f}\n")

for frac in [0.05, 0.10, 0.25, 0.50]:
    mutated = mutate(TATA_SEQ, frac)
    r = scanner.scan(mutated)
    still_tbp = any(h["tf_name"] == "TBP" for h in r.content)
    top = f"{r.content[0]['tf_name']} (p={r.content[0]['p_value']:.2e})" if r.content else "no hits"
    print(f"mutated {int(frac*100):>3}%   n_hits={len(r.content):<4} top={top:<28} TBP still present: {still_tbp}")


section("4. EDGE CASES")

edge = {
    "empty string": "",
    "whitespace only": "   ",
    "single char": "A",
    "shorter than smallest motif": "AC",
    "lowercase TATA seq": TATA_SEQ.lower(),
    "TATA seq with N's": TATA_SEQ[:10] + "N" * 10 + TATA_SEQ[20:],
    "TATA seq with newline": TATA_SEQ[:20] + "\n" + TATA_SEQ[20:],
    "very long (TATA x10)": TATA_SEQ * 10,
}

for label, val in edge.items():
    try:
        r = scanner.scan(val)
        show(label, r)
    except Exception as e:
        print(f"{label:<40} ERROR    {type(e).__name__}: {e}")


section("5. SCORE DISTRIBUTION (for percentile_threshold calibration)")

n = 30
real_top_scores = []
for _ in range(n):
    variant = mutate(TATA_SEQ, random.choice([0.0, 0.05, 0.10]))
    r = scanner.scan(variant)
    if r.content:
        real_top_scores.append(r.content[0]["p_value"])

random_top_scores = []
for _ in range(n):
    seq = "".join(random.choice("ACGT") for _ in range(len(TATA_SEQ)))
    r = scanner.scan(seq)
    if r.content:
        random_top_scores.append(r.content[0]["p_value"])
    else:
        random_top_scores.append(1.0)


def stats(name, xs):
    if not xs:
        print(f"{name:<28} n=0 (no hits at all)")
        return
    xs = sorted(xs)
    print(f"{name:<28} n={len(xs):<4} min={xs[0]:.3f}  med={xs[len(xs)//2]:.3f}  max={xs[-1]:.3f}")


stats("real/near-TATA top score", real_top_scores)
stats("random seq top score", random_top_scores)

print()
print("If random sequences regularly score near 1.0, percentile_threshold=0.85")
print("is too permissive and will report noise as real motif hits.")