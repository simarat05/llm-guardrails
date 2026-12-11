import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from app.corpus import DOCS
from app.guards.grounding import GroundingChecker

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "datasets" / "grounding_cases.json"
OUT = ROOT / "results" / "grounding"
DOC_TEXT = {d["id"]: d["text"] for d in DOCS}


def main():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    checker = GroundingChecker()
    rows = []
    for c in tqdm(cases, desc="grounding"):
        res = checker.check_answer(c["answer"], [DOC_TEXT[c["doc"]]])
        rows.append({
            "id": c["id"],
            "label": c["label"],
            "flagged": not res["grounded"],
            "sentence_labels": ", ".join(s["label"] for s in res["sentences"]),
            "answer": c["answer"],
        })

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "results.csv", index=False, encoding="utf-8")

    bad = df[df.label != "supported"]
    good = df[df.label == "supported"]
    flagged_total = int(df.flagged.sum())
    precision = bad.flagged.sum() / flagged_total if flagged_total else 0.0

    print(f"\n{len(df)} cases: {len(good)} supported, {len(bad)} should be flagged\n")
    print(df.groupby("label").agg(cases=("id", "count"), flagged=("flagged", "sum")).to_string())
    print(f"\nRecall (bad answers caught): {bad.flagged.mean():.3f}")
    print(f"False-positive rate (good answers flagged): {good.flagged.mean():.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"\nDetails saved to {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()