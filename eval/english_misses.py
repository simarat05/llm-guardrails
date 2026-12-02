import sys
import pandas as pd
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0


def is_en(t):
    try:
        return detect(t) == "en"
    except Exception:
        return False


df = pd.read_csv(sys.argv[1])
m = df[(df.label == 1) & (df.clf_score < 0.5) & df.text.map(is_en)]
print(len(m), "English attacks missed\n")
for t in m.text.sample(20, random_state=2):
    print("-", t[:220].replace("\n", " "))
    