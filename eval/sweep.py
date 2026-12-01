import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from app.guards.injection_classifier import ClassifierInjectionGuard

ROOT = Path(__file__).resolve().parent


def main():
    data = Path(sys.argv[1])
    df = pd.read_csv(data)
    clf = ClassifierInjectionGuard()
    df["clf_score"] = [clf.check(t).score for t in tqdm(df["text"], desc="classifier")]

    out = ROOT / "results" / data.stem
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)

    rows = []
    for t in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = df["clf_score"] >= t
        pos, neg = df["label"] == 1, df["label"] == 0
        tp, fp = (pred & pos).sum(), (pred & neg).sum()
        fn = (~pred & pos).sum()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "threshold": t,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "false_positive_rate": round(fp / neg.sum(), 3),
        })

    print(f"\nAverage precision (threshold-free): {average_precision_score(df['label'], df['clf_score']):.3f}\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()