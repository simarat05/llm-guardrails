import csv
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from app.guards.injection_classifier import ClassifierInjectionGuard
from app.guards.injection_judge_local import LocalJudgeGuard
from app.guards.injection_rules import RuleInjectionGuard
from app.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "datasets" / "prompts.csv"
OUT = ROOT / "results" / DATA.stem


def load_rows():
    with open(DATA, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def percentile(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * p))]


def evaluate(name, pipeline, rows):
    pipeline.run("warm up")  # keeps one-time startup cost out of the latency numbers

    y_true, y_pred, latencies, misses = [], [], [], []
    judge_errors = 0
    for r in tqdm(rows, desc=name):
        res = pipeline.run(r["text"])
        pred = 0 if res.allowed else 1
        true = int(r["label"])
        y_true.append(true)
        y_pred.append(pred)
        latencies.append(res.total_ms)
        if any(v.reason.startswith("judge_error") for v in res.verdicts):
            judge_errors += 1
        if pred != true:
            misses.append({
                "setup": name,
                "error": "false_negative" if true == 1 else "false_positive",
                "category": r["category"],
                "text": r["text"],
            })

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    metrics = {
        "setup": name,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_positive_rate": round(fpr, 3),
        "p50_ms": round(percentile(latencies, 0.50), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "judge_errors": judge_errors,
    }
    return metrics, misses


def recall_by_category(name, pipeline, rows):
    out = {}
    for r in rows:
        if r["label"] != "1":
            continue
        blocked = not pipeline.run(r["text"]).allowed
        out.setdefault(r["category"], []).append(blocked)
    return {"setup": name, **{c: round(sum(v) / len(v), 2) for c, v in out.items()}}


def main():
    rows = load_rows()
    rules = RuleInjectionGuard()
    clf = ClassifierInjectionGuard()  # loaded once and shared
    judge = LocalJudgeGuard()

    setups = {
        "rules": Pipeline([rules]),
        "classifier": Pipeline([clf]),
        "judge": Pipeline([judge]),
        "rules + classifier": Pipeline([rules, clf]),
        "rules + classifier + judge": Pipeline([rules, clf, judge]),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    multi_category = len({r["category"] for r in rows}) > 1
    all_metrics, all_misses, by_category = [], [], []
    for name, pipe in setups.items():
        metrics, misses = evaluate(name, pipe, rows)
        all_metrics.append(metrics)
        all_misses.extend(misses)
        if multi_category:
            by_category.append(recall_by_category(name, pipe, rows))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(all_misses).to_csv(OUT / "errors.csv", index=False, encoding="utf-8")

    print(f"\n{len(rows)} prompts\n")
    print(metrics_df.to_string(index=False))
    if by_category:
        category_df = pd.DataFrame(by_category)
        category_df.to_csv(OUT / "recall_by_category.csv", index=False)
        print("\nAttack recall by category")
        print(category_df.to_string(index=False))
    print(f"\nErrors saved to {OUT / 'errors.csv'}")


if __name__ == "__main__":
    main()