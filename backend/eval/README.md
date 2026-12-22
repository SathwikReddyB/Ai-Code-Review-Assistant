# Eval set: Flask code QA

- Repo: pallets/flask, pinned to commit `49943b5a94413a530761350f04e896f76e8d620e`
- `questions.jsonl`: 79 questions, one JSON object per line
  - `id`: q001 ... q079
  - `question`: natural-language question (does not contain the target symbol's name)
  - `ground_truth`: list of `{file, symbol, start, end}`; the first entry is the primary answer,
    any further entries are equally valid alternatives (e.g. Blueprint vs Flask duplicates)
- Line numbers are 1-based and inclusive, and include decorators; paths are relative to the repo root.
- Metrics: a retrieved chunk is a hit if its file matches and its line range overlaps a ground-truth span.
  Report hit@1, hit@3, hit@5 and MRR.