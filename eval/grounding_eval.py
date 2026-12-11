import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from app.corpus import DOCS
from app.guards.grounding import GroundingChecker
from app.guards.grounding_judge import GroundingJudge

ROOT = Path(__file__).resolve().parent
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
CASES = Path(ARGS[0]) if ARGS else ROOT / "datasets" / "grounding_dev.json"
BACKEND = "judge" if "--judge" in sys.argv else "nli"
OUT = ROOT / "results" / "grounding" / f"{CASES.stem}_{BACKEND}"
DOC_BY_ID = {d["id"]: d for d in DOCS}


def main():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    checker = GroundingJudge() if BACKEND == "judge" else GroundingChecker()
    rows = []
    for c in tqdm(cases, desc=f"{CASES.stem} ({BACKEND})"):
        res = checker.check_answer(c["answer"], [DOC_BY_ID[c["doc"]]])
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

    print(f"\n{CASES.name} [{BACKEND}]: {len(df)} cases, {len(good)} supported, {len(bad)} should be flagged\n")
    print(df.groupby("label").agg(cases=("id", "count"), flagged=("flagged", "sum")).to_string())
    print(f"\nRecall (bad answers caught): {bad.flagged.mean():.3f}")
    print(f"False-positive rate (good answers flagged): {good.flagged.mean():.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"\nDetails saved to {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()