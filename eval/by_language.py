import sys
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0  # makes detection repeatable


def lang(text):
    try:
        return detect(text)
    except Exception:
        return "unknown"


def main():
    df = pd.read_csv(Path(sys.argv[1]))  # the scores.csv saved by the sweep
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    df["group"] = df["text"].map(lambda t: "english" if lang(t) == "en" else "other")
    df["pred"] = df["clf_score"] >= threshold

    rows = []
    for g, d in df.groupby("group"):
        pos, neg = d[d["label"] == 1], d[d["label"] == 0]
        rows.append({
            "group": g,
            "prompts": len(d),
            "attacks": len(pos),
            "recall": round(pos["pred"].mean(), 3) if len(pos) else None,
            "false_positive_rate": round(neg["pred"].mean(), 3) if len(neg) else None,
        })
    print(f"threshold = {threshold}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()