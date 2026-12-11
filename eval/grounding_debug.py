import json
from pathlib import Path

import pandas as pd

from app.corpus import DOCS
from app.guards.grounding import GroundingChecker

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "datasets" / "grounding_dev.json"
RESULTS = ROOT / "results" / "grounding" / "grounding_dev" / "results.csv"
DOC_BY_ID = {d["id"]: d for d in DOCS}

cases = json.loads(CASES.read_text(encoding="utf-8"))
results = pd.read_csv(RESULTS)
flagged_good = set(results[(results.label == "supported") & results.flagged].id)

checker = GroundingChecker()
for c in cases:
    if c["id"] not in flagged_good:
        continue
    print(f"\n#{c['id']} {c['answer']}")
    for s in checker.check_answer(c["answer"], [DOC_BY_ID[c["doc"]]])["sentences"]:
        print(f"  {s['label']:<13} entail={s['entailment']:.3f} "
              f"contra={s['contradiction']:.3f} | {s['sentence']}")
        print(f"  {'':<13} evidence: {s['evidence']}")