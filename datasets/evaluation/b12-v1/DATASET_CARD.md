# B12 answer-quality corpus, version 1

This offline corpus contains **61 original synthetic reference cases across 61 distinct semantic families**, with 122 separately authored response fixtures. It covers the 14 categories in `text-task-v1`. Languages are English (52 cases), Spanish (5), Hindi (2), Roman Hindi (1), and mixed-language (1). The corpus is smaller than the approximate 280–420 target. The authored set prioritizes distinct tasks, traceable references, and explicit counterexamples before increasing volume.

## How references were constructed

The synthetic case author defined tasks, reference answers and machine-checkable rubrics before applying the evaluator. Numeric references use directly checkable arithmetic. Extraction and classification use invented source records or explicit labeling rules. The text cases use accepted whole answers where warranted. Spanish and Hindi translations use short controlled phrases and bounded accepted alternatives. Open-ended examples use specific measurable requests, leaving semantic merit unmeasured. Code rubrics record expected signatures and example outputs as documentation. The evaluator does not execute candidate code.

The source records, labels, and output examples may legitimately appear in a request for extraction, classification, transformation, or format conformance. Reference annotations, accepted alternatives and metric settings are stored separately from the request payload. The validator checks suspicious annotation markers and unacknowledged reference text copied into the prompt.

The response file contains hand-authored positive, negative, partial and challenge outputs. It includes plausible wrong answers, direction and sign reversals, invalid and valid-but-incorrect JSON, duplicate keys, a partial list, filter boundaries, and blocked or truncated responses. These are synthetic fixtures. The references have a single author and no independent human consensus study.

## Intended use and limitations

Use the corpus to verify metric behavior, output shape, coverage accounting, and compatibility with normalized responses. Only 35 cases have exclusively deterministic configured checks. Another 22 support some checks while semantic quality or code behavior remains unmeasured. Four cases have no applicable local correctness reference. These figures apply to the configured rubric and corpus, independent of candidate failures or unsupported response outcomes.

The development, validation, and challenge groups contain 8, 33, and 20 cases. There is one case per semantic family, no training, and no fitted threshold. This first challenge split is a regression suite for subsequent changes. It is not a blinded external test of evaluator quality.

The validator compares normalized exact text and a conservative token-set overlap heuristic against the 16 B07 requests and the 354 B09 classifier examples. These checks catch copied and close textual variants. Similar task forms may remain, and lexical checks cannot establish complete semantic independence.

No production prompts, customer data, model-generated references, live provider outputs, or B09 predictions were used. The corpus does not characterize production traffic or establish semantic equivalence, real answer quality, model ranking, measured savings, or fairness across languages.

## Files and reproduction

- `cases.jsonl` contains the requests, provenance, reference types, rubric IDs and versions, and split assignments.
- `responses.jsonl` contains separate candidate responses and independently specified metric expectations.
- `manifest.json`, `response-manifest.json`, and `split-manifest.json` capture checksums, distributions and coverage.

Run `python -B scripts/validate_evaluation_dataset.py` from the repository root. It validates the two input files, checks prior workload overlap, and reproduces the three manifests. Then run `python -B scripts/evaluate_quality.py --output-dir <new-directory> --repetitions 20` to evaluate and time the fixtures without provider calls.
