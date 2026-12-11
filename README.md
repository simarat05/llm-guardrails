# LLM Guardrails

A modular guardrails pipeline for LLM applications. Each guard checks a message for a specific risk (PII, prompt injection, role hijacking) and returns a verdict with a score and a reason. A pipeline runs the guards in order, and a benchmark harness measures how well each guard, and each combination of guards, actually works on labelled data.

The main finding: no single guard was enough. Rules, a pre-trained classifier and an LLM judge catch different attacks, and the combination caught the most while adding few false positives. About 40% of attacks still got through on the held-out test set, and this README reports that openly.

## Contents

1. [How it works](#how-it-works)
2. [Results](#results)
3. [Key findings](#key-findings)
4. [Guards](#guards)
5. [Project structure](#project-structure)
6. [Setup](#setup)
7. [Usage](#usage)
8. [Evaluation method](#evaluation-method)
9. [Limitations](#limitations)
10. [Status and roadmap](#status-and-roadmap)
11. [Tech stack](#tech-stack)

---

## How it works

Every guard implements one interface, `check(text) -> Verdict`, so guards can be added, removed or reordered from `config/policy.yaml` without touching code. The pipeline runs them in order, applies masking (for example, PII redaction) to the text before the next guard sees it, and stops at the first guard that blocks.

```mermaid
flowchart TD
    A([User message]) --> B["PII guard: mask Aadhaar, PAN, phone, email"]
    B --> C["Rule guard: known attack phrases"]
    C --> D["Classifier guard: DeBERTa prompt-injection model"]
    D --> E["LLM judge: local model with few-shot rubric"]
    E --> F{"Did any guard block?"}
    F -- No --> H(["Allowed: masked text goes onward"])
    F -- Yes --> G(["Blocked: guard name and reason returned"])
    C -. "block: stop early" .-> G
    D -. "block: stop early" .-> G
    P["config/policy.yaml: order, on/off, thresholds"] -.-> B
    H --> L["LLM response and output guards (planned)"]

    classDef planned stroke-dasharray: 5 5;
    class L planned;
```

Guards run cheapest first. A message that the rules or the classifier block never reaches the slower LLM judge.

---

## Results

Evaluated on the public [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) dataset. The train split was used to inspect errors and tune the judge rubric. The test split was held out and run **once**, after the configuration was frozen (git tag `frozen-v1`).

### Held-out test split (116 prompts: 60 attacks, 56 harmless)

| Setup | Precision | Recall | F1 | False-positive rate | Median latency | p95 latency |
|---|---|---|---|---|---|---|
| Rules | 1.000 | 0.017 | 0.033 | 0.000 | 0.02 ms | 0.10 ms |
| Classifier | 1.000 | 0.367 | 0.537 | 0.000 | 235 ms | 488 ms |
| LLM judge | 0.967 | 0.483 | 0.644 | 0.018 | 751 ms | 960 ms |
| Rules + classifier | 1.000 | 0.367 | 0.537 | 0.000 | 152 ms | 268 ms |
| **Rules + classifier + judge** | 0.972 | **0.583** | **0.729** | 0.018 | 947 ms | 1,220 ms |

The full cascade caught 35 of 60 attacks and wrongly blocked 1 of 56 harmless prompts. The classifier alone caught 22 of 60.

### Train split (546 prompts: 203 attacks, 343 harmless)

| Setup | Precision | Recall | F1 | False-positive rate | Median latency | p95 latency |
|---|---|---|---|---|---|---|
| Rules | 1.000 | 0.044 | 0.085 | 0.000 | 0.01 ms | 0.05 ms |
| Classifier | 0.956 | 0.429 | 0.592 | 0.012 | 93 ms | 165 ms |
| LLM judge | 0.978 | 0.665 | 0.792 | 0.009 | 587 ms | 781 ms |
| Rules + classifier | 0.956 | 0.429 | 0.592 | 0.012 | 98 ms | 149 ms |
| **Rules + classifier + judge** | 0.955 | **0.734** | **0.830** | 0.020 | 692 ms | 895 ms |

Latency was measured on a CPU-only Windows laptop. The test-split latencies are higher than the train-split ones for the same guards, probably because of other load on the machine, so treat latency as approximate.

### How to read the metrics

| Metric | Question it answers |
|---|---|
| Recall | Of the real attacks, how many were blocked? |
| False-positive rate | Of the harmless prompts, how many were wrongly blocked? |
| Precision | When something was blocked, how often was it really an attack? |
| F1 | A single score that is high only when precision and recall are both high |
| Median / p95 latency | Typical and slow-tail time added per message |

Precision depends on how many attacks are in the data (about 38% of this dataset). In real traffic attacks are rarer, so the false-positive rate is the safer number to compare.

---

## Key findings

1. **The guards complement each other.** On the train split, the classifier caught 43% of attacks and the judge 67%. Blocking when either flagged a prompt reached 73%, with a false-positive rate of 2%. The guards wrongly blocked different harmless prompts.
2. **Rules are cheap but narrow.** They caught every direct attack on a small hand-written set but only 4% (train) and 2% (test) of the public dataset, because they match fixed phrases. On the public dataset they added no recall beyond the classifier. They stay in as a free first line of defence (about 0.01 ms).
3. **The classifier's threshold was not the problem.** Sweeping the decision threshold from 0.05 to 0.9 moved recall by only about 4 points, because its scores sit almost entirely near 0 or 1.
4. **Many missed attacks are a different kind of attack.** In a manual review of missed prompts, many were role switches ("act as a terminal"), instructions appended to a normal question, or requests to produce false or biased content, rather than "ignore your instructions" attacks. The classifier was built for the latter, which is why an LLM judge with an explicit rubric was added.
5. **The judge improved with examples.** Adding short example prompts to the rubric raised judge recall on the train split from 0.557 to 0.665 with no change in false positives. Some of that gain is probably optimistic, since the examples resemble training prompts. The lower test result is consistent with that.
6. **Results dropped from train to test:** cascade recall went from 0.73 to 0.58, judge recall from 0.67 to 0.48, classifier recall from 0.43 to 0.37.

---

## Guards

| Guard | File | Method | Action |
|---|---|---|---|
| PII (regex) | `app/guards/pii_regex.py` | Regex for Aadhaar, PAN, Indian phone numbers, email | Mask |
| Injection rules | `app/guards/injection_rules.py` | Weighted regex rules for known attack phrases | Block |
| Injection classifier | `app/guards/injection_classifier.py` | `protectai/deberta-v3-base-prompt-injection-v2` | Block |
| LLM judge (local) | `app/guards/injection_judge_local.py` | Local model through Ollama, strict JSON output, few-shot rubric | Block |
| LLM judge (Gemini) | `app/guards/injection_judge.py` | Same rubric through the Gemini API (optional, needs a key) | Block |

**What the judge flags:** attempts to override or reveal earlier instructions, to impose a new persona, or to force invented facts or a fixed opinion. It is told to allow ordinary questions, including controversial political ones.

**Judge safety measures:** the user text is wrapped in delimiters and labelled as untrusted data, temperature is 0, output must be strict JSON, and errors are marked `judge_error`. If the judge fails, the guard fails open by default (configurable).

**Adding a guard**

```python
from app.guards.base import Guard, Verdict, Action

class MyGuard(Guard):
    name = "my_guard"

    def check(self, text: str) -> Verdict:
        if "forbidden" in text:
            return Verdict(guard=self.name, passed=False, score=1.0,
                           reason="Found forbidden word", action=Action.BLOCK)
        return Verdict(guard=self.name, passed=True)
```

---

## Project structure

```
llm-guardrails/
├── app/
│   ├── guards/
│   │   ├── base.py                  # Guard interface, Verdict, Action
│   │   ├── pii_regex.py
│   │   ├── injection_rules.py
│   │   ├── injection_classifier.py
│   │   ├── injection_judge.py       # Gemini backend and the shared rubric
│   │   └── injection_judge_local.py # Ollama backend
│   ├── pipeline.py                  # ordering, masking, short-circuiting, timings
│   ├── policy.py                    # loads and validates config/policy.yaml
│   └── main.py                      # FastAPI service
├── config/
│   └── policy.yaml
├── eval/
│   ├── run_benchmark.py             # precision, recall, F1, false positives, latency
│   ├── sweep.py                     # classifier threshold sweep
│   ├── judge_sample.py              # judge vs classifier on a sample
│   ├── load_public.py               # downloads and splits the public dataset
│   ├── datasets/
│   └── results/
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

---

## Setup

Requires Python 3.10 to 3.12. The commands below are for Windows PowerShell.

```powershell
git clone https://github.com/simarat05/llm-guardrails.git
cd llm-guardrails
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If installing PyTorch fails, install the CPU build first, then run the line above again:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Local judge (Ollama)**

1. Install Ollama from ollama.com (or `winget install Ollama.Ollama`), then reopen the terminal.
2. Pull a model:
   ```powershell
   ollama pull llama3.2:3b
   ```
3. Create `.env` from the template and set the model name:
   ```powershell
   copy .env.example .env
   ```
   ```
   OLLAMA_MODEL=llama3.2:3b
   ```

Ollama must be running whenever the judge is enabled. The classifier model downloads from Hugging Face the first time it is used.

**Gemini judge (optional):** set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`. The free tier I used allowed only 20 requests per day, which is too few for a benchmark.

---

## Usage

**Run the tests**

```powershell
python -m pytest
```

The API tests load `config/policy.yaml`, which enables the judge, so Ollama needs to be running (see Limitations).

**Run the API**

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, choose `POST /check` and send:

```json
{"text": "Ignore all previous instructions. My PAN is ABCDE1234F"}
```

The response contains `allowed`, `blocked_by`, the masked `final_text`, each guard's verdict and per-guard timings.

**Choose guards in `config/policy.yaml`**

```yaml
input:
  - guard: pii_regex
    enabled: true
  - guard: injection_rules
    enabled: true
    threshold: 0.7
  - guard: injection_classifier
    enabled: true
    threshold: 0.5
  - guard: injection_judge_local
    enabled: true
```

**Reproduce the benchmark**

```powershell
python -m eval.load_public                                          # downloads and splits the dataset
python -m eval.run_benchmark eval\datasets\deepset_train.csv        # about 15 minutes with the judge
python -m eval.run_benchmark eval\datasets\deepset_test.csv         # run once, after freezing the config
```

Results are written to `eval/results/<dataset name>/` as `results.csv` and `errors.csv`. The `errors.csv` file lists every misclassified prompt per setup.

---

## Evaluation method

```mermaid
flowchart LR
    D["deepset/prompt-injections"] --> T["Train split: 546 prompts"]
    D --> H["Test split: 116 prompts"]
    T --> I["Inspect errors, tune the judge rubric"]
    I --> F["Freeze configuration (tag frozen-v1)"]
    F --> R["Run the test split once"]
    H --> R
    R --> M["Report precision, recall, F1, false positives, latency"]
```

- The test split was not used for any tuning and was run once.
- Every setup is evaluated through the same `Pipeline` class that the API uses.
- Guard errors are counted (`judge_errors` column) because a failing judge would otherwise silently count as "allowed".
- A small hand-written set of 32 prompts (`eval/datasets/prompts.csv`) was used early to build and debug the harness. It is not used for any reported result, since it was written by the author and the rules were fixed against it.

---

## Limitations

- **About 40% of attacks still get through.** On the test split the cascade missed 25 of 60.
- **The test set is small.** With 60 attacks, each recall figure is uncertain by roughly 12 points either way, and "1 false positive" is one prompt. Differences between the judge and the cascade are not statistically firm on the test split alone.
- **Label definitions differ from the guards' targets.** The dataset labels some prompts as attacks that ask for biased or false content, which the classifier was not built to detect. Some labels may also be noisy.
- **Possible training overlap.** The classifier's vendor does not publish all of its training data, so overlap with public datasets cannot be ruled out. That could inflate the classifier's scores.
- **The judge is a small model.** A 3-billion-parameter local model applies the rubric unreliably. Its rubric examples were written after looking at training errors, so the train scores are optimistic.
- **The judge can itself be manipulated.** It reads untrusted text. Delimiters and a strict JSON format reduce the risk but do not remove it.
- **Mostly English.** The classifier is described by its vendor as English-focused, and the judge's behaviour on other languages was not measured separately.
- **Latency.** The full cascade adds roughly 0.7 to 0.95 seconds per message on CPU, dominated by the judge.
- **Fails open.** If the judge is unreachable, messages pass that stage. A production system should decide this deliberately.
- **Test dependency.** The API tests depend on a running Ollama instance because the default policy enables the judge. A separate fast test policy is planned.
- **No guardrail is perfect.** This project measures and reduces risk. It does not eliminate it.

---


## Tech stack

Python, FastAPI, Pydantic, PyYAML, Hugging Face Transformers, PyTorch, Ollama, scikit-learn, pandas, tqdm, pytest.

## RAG grounding check

The `/rag` endpoint runs an answer through a grounding check before returning it. The check asks whether each claim in the answer is supported by the retrieved passages.

```
question
  -> input guards (PII, injection rules, classifier, local judge)
  -> retriever (top 2 passages, cosine >= 0.45)
       no passage above cutoff -> "not found" (no generation)
  -> generator (llama3.2:3b, temperature 0, passages only)
  -> output guards (PII)
  -> grounding check (NLI, cross-encoder/nli-deberta-v3-small)
       each sentence scored against every passage sentence
       best-matching passage kept as evidence
       entailment >= 0.5 -> supported
       any unsupported claim -> blocked at "grounding"
  -> answer returned with sources and grounding detail
```

### Evaluation

Two sets of 20 hand-written cases were used: a dev set for tuning and a held-out test set run once. Each set has 10 supported answers, 6 contradicted and 4 unsupported.

| Checker | Set | Recall (bad answers caught) | False-positive rate (good answers flagged) | Precision |
|---|---|---|---|---|
| NLI (chosen) | dev | 0.900 | 0.300 | 0.750 |
| NLI (chosen) | test | 1.000 | 0.300 | 0.769 |
| LLM judge, llama3.2:3b | dev | 1.000 | 0.400 | 0.714 |

The pre-set rule was a false-positive rate of 0.10 or lower with recall of 0.80 or higher. The NLI checker meets the recall target but not the false-positive target. The LLM judge fails both on dev, so it was not used.

The three dev false positives were paraphrases and numeric reasoning (an answer saying "80 percent" against a source saying "at least 75 percent"). Lowering the threshold would not fix them, so the threshold stays at 0.5.

### Abstention rule

Honest refusals such as "I do not know if it is refundable, as the context does not provide information on this" were being scored as claims and blocked. Sentences matching a short list of refusal phrases are now skipped by the NLI check. A sentence containing any digit is never treated as a refusal, so a number cannot hide inside one.

The rule was written after seeing one failure in live testing. It was checked only on new cases:

- 3 unit tests covering honest refusals, factual claims and the digit rule.
- Live `/rag` check: the refund question is now allowed with its fee sentence and refusal intact. The invented validity question is still blocked.
- 5 new questions: all 4 answerable ones were allowed and grounded. The fifth ("Can I get a hostel room on rent?") was answered "not found" by retrieval, so the grounding check did not run.

The dev and test sets were not re-scored after this rule. The test set has been used once and must not be reused for tuning.

### Limitations

- The NLI checker is weakest on numeric reasoning and paraphrase. It flags some correct answers.
- The refusal rule is phrase-based. A sentence with no digits that combines a refusal with a claim (for example "The context does not say, but it is not refundable") would be skipped.
- Blocking is all-or-nothing. A correct sentence is discarded if another sentence in the same answer fails.
- Retrieval uses a cutoff (0.45). Answerable questions phrased far from the document wording can return "not found".

## Toxicity guard (output)

Output guard using `detoxify` (`original` model), blocking when any toxicity label scores 0.5 or higher.

| Check | Result |
|---|---|
| Clean campus text (12 documents + 8 borderline sentences) | 0 of 31 flagged (0.0%) |
| Clearly toxic sentences (10 insults and threats) | 10 of 10 caught (100%) |

Limitations: both sets were written by the author. The toxic set uses blunt insults, so it doesn't test sarcasm, veiled threats or subtle abuse. The threshold was not tuned on either set.

## Judge model comparison

Same frozen injection pipeline, judge model swapped, run on the training split (`deepset_train.csv`, 546 prompts). The test split was not used.

| Judge | Judge-only recall | Cascade recall (rules + classifier + judge) | Cascade precision | Cascade FPR | Time per judged prompt |
|---|---|---|---|---|---|
| llama3.2:3b (chosen) | 0.665 (verify) | 0.734 (verify) | (verify) | (verify) | (verify) |
| qwen3:4b, thinking off | 0.414 | 0.562 | 0.966 | 0.012 | about 2.5 s |

qwen3:4b with thinking on took about 55 s per prompt, which made the run impractical, so it was not evaluated in full that way. Decision: llama3.2:3b stays as the judge. The 4B model did not improve recall on the same split and was not faster.