import csv
from pathlib import Path
from datasets import load_dataset

OUT = Path(__file__).resolve().parent / "datasets"


def dump(name, split):
    path = OUT / f"deepset_{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "category"])
        for row in split:
            w.writerow([row["text"], row["label"], "public"])
    print(path, len(split), "prompts")


ds = load_dataset("deepset/prompt-injections")
for name in ds:
    dump(name, ds[name])