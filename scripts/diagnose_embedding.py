import random
from itertools import product

import numpy as np
import pandas as pd
import torch

from cisrag.sources.omni_dna import _BinaryHead
from cisrag.utils.config import load_all

random.seed(42)

cfg = load_all()
meta = pd.read_csv(cfg["retrieval"]["vectorstore_dir"] + "/kb_metadata.csv")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
max_length = cfg["model"]["max_length"]

head = _BinaryHead(cfg["model"]["promoter_checkpoint"], device, max_length)

_KMERS = ["".join(p) for p in product("ACGT", repeat=4)]
_KMER_INDEX = {k: i for i, k in enumerate(_KMERS)}


def embed_unmasked(seq):
    inputs = head.tokenizer(
        seq, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
    ).to(device)
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        out = head.model(**inputs, output_hidden_states=True)
    return out.hidden_states[-1].mean(dim=1).squeeze(0).cpu().numpy()


def embed_masked(seq):
    inputs = head.tokenizer(
        seq, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
    ).to(device)
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        out = head.model(**inputs, output_hidden_states=True)
    hidden = out.hidden_states[-1]
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return pooled.squeeze(0).cpu().numpy()


def embed_kmer(seq, k=4):
    vec = np.zeros(len(_KMERS), dtype="float32")
    s = seq.upper()
    for i in range(len(s) - k + 1):
        idx = _KMER_INDEX.get(s[i : i + k])
        if idx is not None:
            vec[idx] += 1
    total = vec.sum()
    return vec / total if total > 0 else vec


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mutate(seq, frac):
    chars = list(seq)
    n = int(len(chars) * frac)
    for pos in random.sample(range(len(chars)), n):
        chars[pos] = random.choice("ACGT")
    return "".join(chars)


base = meta[meta["type"] == "promoter"].iloc[0]
seq = base["sequence"]
other = meta[meta["type"] == "promoter"].iloc[1]["sequence"]
rand_seq = "".join(random.choice("ACGT") for _ in range(len(seq)))

print(f"base gene: {base['gene']}  length: {len(seq)}bp\n")

variants = [
    ("exact copy", seq),
    ("mutated 1%", mutate(seq, 0.01)),
    ("mutated 5%", mutate(seq, 0.05)),
    ("mutated 10%", mutate(seq, 0.10)),
    ("mutated 25%", mutate(seq, 0.25)),
    ("mutated 50%", mutate(seq, 0.50)),
    ("different real promoter", other),
    ("random sequence", rand_seq),
]

methods = [
    ("unmasked (current)", embed_unmasked),
    ("masked pooling", embed_masked),
    ("4-mer counts", embed_kmer),
]

print(f"{'variant':<26}", end="")
for name, _ in methods:
    print(f"{name:>22}", end="")
print()
print("-" * 92)

base_vecs = {name: fn(seq) for name, fn in methods}

for label, variant in variants:
    print(f"{label:<26}", end="")
    for name, fn in methods:
        score = cosine(base_vecs[name], fn(variant))
        print(f"{score:>22.4f}", end="")
    print()

print()
print("What to look for:")
print("  A working method shows a GRADIENT — high for small mutations, dropping as mutations increase.")
print("  A broken method shows a CLIFF — 1.0 for exact, then flat for everything else.")