import pandas as pd

from baselines.generag.runner import load_sources, run_one
from cisrag.utils.config import load_all

MODEL_NAME = "qwen2.5:7b-instruct "
N_EACH = 4


def main():
    cfg = load_all()
    llm, omni_dna, kb, motif_scanner = load_sources(cfg, MODEL_NAME)

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")
    b = test[test["type"] == "B"]
    sample = pd.concat([
        b[b["expected_gene"].notna()].sample(n=N_EACH, random_state=0),
        b[b["expected_gene"].isna()].sample(n=N_EACH, random_state=0),
        test[test["type"] == "C-1"].sample(n=2, random_state=0),
    ])

    for _, row in sample.iterrows():
        r = run_one(row, MODEL_NAME, llm, omni_dna, kb, motif_scanner)
        print("=" * 90)
        print(f"id={r['id']}  type={r['type']}  expected_gene={row.get('expected_gene')}  caps={r['capabilities_used']}")
        print(f"question: {row['question']}")
        print(f"lookup: abstained={r['annlookup_abstained']}  gene={r['annlookup_raw_gene']}  sim={r['annlookup_raw_similarity']}")
        print(f"mmr hits: {r['annlookup_mmr_hits']}")
        print(f"answer: gene={r['gene']}  function={str(r['function'])[:80]}")


if __name__ == "__main__":
    main()