import pandas as pd

from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.utils.config import load_all


def main():
    cfg = load_all()

    model = DattaAdaptiveKNNSource({
        "promoter_index": "baselines/adaptive_knn/indices/promoter.index",
        "promoter_labels": "baselines/adaptive_knn/indices/promoter_labels.npy",
        "enhancer_index": "baselines/adaptive_knn/indices/enhancer.index",
        "enhancer_labels": "baselines/adaptive_knn/indices/enhancer_labels.npy",
        "t1": cfg["model"]["t1"],
    })

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")
    type_a = test[test["type"] == "A"]

    promoter_correct, promoter_total = 0, 0
    enhancer_correct, enhancer_total = 0, 0
    escalations = 0

    for i, (_, row) in enumerate(type_a.iterrows(), 1):
        result = model.classify(row["sequence"])
        p_pred = int(result.content in ("pro", "dual"))
        e_pred = int(result.content in ("enh", "dual"))

        if pd.notna(row["is_promoter"]):
            promoter_total += 1
            promoter_correct += int(p_pred == int(row["is_promoter"]))
        elif pd.notna(row["is_enhancer"]):
            enhancer_total += 1
            enhancer_correct += int(e_pred == int(row["is_enhancer"]))

        if result.metadata["escalate"]:
            escalations += 1

        if i % 50 == 0:
            print(f"{i}/{len(type_a)} done")

    total = promoter_total + enhancer_total
    overall_correct = promoter_correct + enhancer_correct

    print()
    print(f"Promoter-task accuracy: {promoter_correct}/{promoter_total} = {promoter_correct/promoter_total:.4f}")
    print(f"Enhancer-task accuracy: {enhancer_correct}/{enhancer_total} = {enhancer_correct/enhancer_total:.4f}")
    print(f"Overall accuracy:       {overall_correct}/{total} = {overall_correct/total:.4f}")
    print(f"Escalation rate:        {escalations}/{total} = {escalations/total:.4f}")


if __name__ == "__main__":
    main()