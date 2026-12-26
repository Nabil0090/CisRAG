from pathlib import Path

import pandas as pd

from cisrag.utils.config import load_all

TYPES = ["A", "C-2"]


def paper_correct(row):
    cls = str(row["classification"]).lower() if pd.notna(row["classification"]) else ""
    if row["is_promoter"] == 1:
        return cls in ("promoter", "dual")
    if row["is_promoter"] == 0:
        return cls not in ("promoter", "dual")
    if row["is_enhancer"] == 1:
        return cls in ("enhancer", "dual")
    if row["is_enhancer"] == 0:
        return cls not in ("enhancer", "dual")
    return None


def strict_correct(row):
    cls = str(row["classification"]).lower() if pd.notna(row["classification"]) else ""
    p, e = row["is_promoter"], row["is_enhancer"]
    if pd.notna(p) and pd.notna(e):
        gold = {(1, 0): "promoter", (0, 1): "enhancer", (0, 0): "neither", (1, 1): "dual"}[(int(p), int(e))]
        return cls == gold
    if pd.notna(p):
        return cls == "promoter" if p == 1 else cls not in ("promoter", "dual")
    if pd.notna(e):
        return cls == "enhancer" if e == 1 else cls not in ("enhancer", "dual")
    return None


def calls(caps):
    return 0 if pd.isna(caps) or not str(caps).strip() else len(str(caps).split(","))


def main():
    cfg = load_all()
    results = Path(cfg["paths"]["results"])
    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    test = test[test["type"].isin(TYPES)][["id", "type", "is_promoter", "is_enhancer"]]

    for model in ["qwen", "llama"]:
        on_path = results / "b6" / f"{model}_results.csv"
        off_path = results / "b6_no_escalation" / f"{model}_results.csv"
        if not off_path.exists():
            print(f"\n{model}: missing {off_path}, run scripts/run_no_escalation.py --model {model} first")
            continue

        on = pd.read_csv(on_path)
        off = pd.read_csv(off_path)
        cols = ["id", "classification", "capabilities_used", "escalations_used"]
        df = test.merge(on[cols], on="id").merge(off[cols], on="id", suffixes=("_on", "_off"))

        rows = []
        for t in TYPES + ["All"]:
            d = df if t == "All" else df[df["type"] == t]
            esc = d["escalations_used_on"] > 0
            r = {"type": t, "n": len(d), "escalated": int(esc.sum())}
            for name, fn in [("paper", paper_correct), ("strict", strict_correct)]:
                ok_on = d.assign(classification=d["classification_on"]).apply(fn, axis=1).astype(bool)
                ok_off = d.assign(classification=d["classification_off"]).apply(fn, axis=1).astype(bool)
                r[f"{name}_with"] = 100 * ok_on.mean()
                r[f"{name}_without"] = 100 * ok_off.mean()
                if name == "strict":
                    r["fixed"] = int((esc & ok_on & ~ok_off).sum())
                    r["broken"] = int((esc & ~ok_on & ok_off).sum())
            r["calls_with"] = d["capabilities_used_on"].map(calls).mean()
            r["calls_without"] = d["capabilities_used_off"].map(calls).mean()
            rows.append(r)

        out = pd.DataFrame(rows)
        print(f"\n=== {model}: CisRAG with vs without escalation (Type A + C-2) ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        out.to_csv(results / "b6_no_escalation" / f"{model}_comparison.csv", index=False)

    print("\npaper  = same grading as the paper tables (a 'dual' answer counts as correct)")
    print("strict = 'dual' counts as wrong unless the gold label is dual")
    print("fixed  = escalated items wrong without escalation, right with it (strict)")
    print("broken = escalated items right without escalation, wrong with it (strict)")


if __name__ == "__main__":
    main()
