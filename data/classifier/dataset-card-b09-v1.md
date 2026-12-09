# B09 synthetic classifier dataset card

`b09-synthetic-v1` contains 354 originally authored requests across 352 scenario groups. There are 330 prompts and 24 structured conversations. Each record has a validated request, author-defined primary category, optional secondary categories and ordinal complexity. The adjoining annotation rubric records how those targets were assigned. Codex supplied the original examples and labels in a single authorship process. No rule predictions, provider calls, historical tiers, private conversations, or external documents were used to create targets.

The corpus supports functional training and evaluation of supplementary request-intelligence signals. It cannot estimate production prevalence, multilingual reliability or actual provider performance. It favors readable directed tasks and contains only 36 high-effort annotations. The 14 classes each contain 25 or 26 examples. English accounts for 251 examples. Hindi in Devanagari, Romanized Hindi, Spanish and mixed language each have 22–29 examples. Their labels have not received independent linguistic review.

Dataset scope was intentionally kept below the 1,400–2,100 target to avoid padding the experiment with lexical substitutions. Two explicitly paired scenarios each have two variations. Group splitting stratifies by primary category and hashes group IDs with seed 20261203. Row counts are 214 train, 70 validation and 70 held-out. This stratifies the primary label, not every rare slice. The held-out partition has no mixed or alternative cases, and its conversation and long-context slices are small. They should not support generalization claims.

The validator rejects normalized duplicates, conflicting annotations, separated numeric-template variants, and cross-family similarities found by a bounded 4-character-shingle audit at Jaccard 0.86. It also checks all sixteen protected B07 requests and their actionable turns. Similarity compares a bounded prefix and cannot detect arbitrary semantic paraphrases. Cleared findings, coverage, source digests and per-split distributions are in the generated manifest.

```powershell
python -B scripts/build_request_dataset.py validate
python -B scripts/build_request_dataset.py build --output <new-directory>
```

The build reads the checked-in authored source and creates a fresh directory. The checked-in B07 workload is read only for overlap auditing. Synthetic source text belongs in the corpus, while labels, split assignments, provenance, and IDs stay outside feature extraction.
