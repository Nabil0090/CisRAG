from pathlib import Path

import pandas as pd

from cisrag.utils.config import load_all

N_PER_CASE = 3


def norm(label):
    s = str(label).strip().lower()[:3]
    return {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dua": "dual"}.get(s)


def gold_label(row):
    p, e = row.get("is_promoter"), row.get("is_enhancer")
    if pd.isna(p) and pd.isna(e):
        return None
    p = 0 if pd.isna(p) else int(bool(p))
    e = 0 if pd.isna(e) else int(bool(e))
    return {(1, 0): "promoter", (0, 1): "enhancer", (0, 0): "neither", (1, 1): "dual"}[(p, e)]


def unknown(v):
    return pd.isna(v) or str(v).strip().lower().startswith("unknown")


def load(results, folder, model, test):
    path = results / folder / f"{model}_results.csv"
    if not path.exists():
        print(f"missing {path}")
        return None
    df = pd.read_csv(path)
    keep = [c for c in ["id", "sequence", "is_promoter", "is_enhancer", "expected_gene", "expected_motif"] if c in test]
    return df.drop(columns=[c for c in keep if c != "id" and c in df], errors="ignore").merge(test[keep], on="id")


def show(f, title, rows, others):
    f.write(f"\n{'=' * 100}\n{title}  ({len(rows)} candidates, showing {min(N_PER_CASE, len(rows))})\n{'=' * 100}\n")
    for _, r in rows.head(N_PER_CASE).iterrows():
        f.write(f"\n--- {r['id']}  type={r['type']}  len={len(r['sequence']) if isinstance(r.get('sequence'), str) else 0} bp\n")
        f.write(f"gold: label={gold_label(r)}  gene={r.get('expected_gene')}  motif={r.get('expected_motif')}\n")
        extra = [c for c in r.index if any(k in c for k in ("seqcls_raw", "escal", "capabil", "annlookup_raw", "motifscan_raw"))]
        f.write("routing: " + ", ".join(f"{c}={r[c]}" for c in extra) + "\n")
        f.write(f"QUESTION:\n{r['question']}\n")
        f.write(f"CisRAG RESPONSE:\n{r['raw_response']}\n")
        for name, df in others.items():
            o = df[df["id"] == r["id"]]
            if len(o):
                f.write(f"{name} RESPONSE:\n{o.iloc[0]['raw_response']}\n")


def main():
    cfg = load_all()
    results = Path(cfg["paths"]["results"])
    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    model = "qwen"

    b6 = load(results, "b6", model, test)
    b1 = load(results, "b1", model, test)
    b8 = load(results, "b8_generag", model, test)
    b6["gold"] = b6.apply(gold_label, axis=1)
    b6["pred"] = b6["classification"].map(norm)
    raw_col = next((c for c in b6 if c.startswith("seqcls_raw_label")), None)
    esc_col = next((c for c in b6 if "escal" in c), None)
    print("B6 columns:", list(b6.columns))

    out = Path("experiments/qualitative_candidates.txt")
    with open(out, "w", encoding="utf-8") as f:
        if raw_col:
            raw = b6[raw_col].map(norm)
            case = b6[raw.notna() & (raw != b6["pred"]) & (b6["pred"] == b6["gold"])]
            show(f, "CASE 1 - classifier wrong or dual, corrected after KB corroboration", case, {"LLM-Only": b1})

        if esc_col:
            esc = b6[esc_col].astype(str).str.lower().isin(["true", "1", "1.0", "yes"])
            case = b6[esc & (b6["type"] == "A") & (b6["pred"] == b6["gold"]) & b6["expected_gene"].isna()]
            show(f, "CASE 2 - Type A: classifier unsure, escalated to KB, final answer correct", case, {"LLM-Only": b1})

        held_out = b6[(b6["type"] == "B") & b6["expected_gene"].isna() & b6["gene"].map(unknown)]
        b1_guess = set(b1.loc[~b1["gene"].map(unknown), "id"])
        show(f, "CASE 3 - held-out gene: CisRAG abstains, LLM-Only invents a gene",
             held_out[held_out["id"].isin(b1_guess)], {"LLM-Only": b1})

        c2 = b6[(b6["type"] == "C-2")]
        c2 = c2[c2["motif"].astype(str).str.upper() == c2["expected_motif"].astype(str).str.upper()]
        b1_wrong = set(b1.loc[b1["motif"].astype(str).str.upper()
                              != b1["id"].map(test.set_index("id")["expected_motif"]).astype(str).str.upper(), "id"])
        show(f, "CASE 4 - compositional C-2: classification + motif from memelite; LLM-Only guesses",
             c2[c2["id"].isin(b1_wrong)], {"LLM-Only": b1})

        if b8 is not None:
            known = b6[(b6["type"] == "B") & b6["expected_gene"].notna()]
            ok = known[known["gene"].astype(str).str.upper() == known["expected_gene"].astype(str).str.upper()]
            b8_bad = b8[(b8["type"] == "B") & ~b8["gene"].map(unknown)
                        & (b8["gene"].astype(str).str.upper() != b8["expected_gene"].astype(str).str.upper())]
            show(f, "CASE 5 - gene lookup: exact match correct, GeneRAG-L returns a similar but wrong gene",
                 ok[ok["id"].isin(set(b8_bad["id"]))], {"GeneRAG-L": b8})

        wrong = b6[b6["pred"].notna() & b6["gold"].notna() & (b6["pred"] != b6["gold"])]
        show(f, "CASE 6 - failure: CisRAG classification still wrong", wrong, {})

    print(f"saved {out}")


if __name__ == "__main__":
    main()