# Repository Data Assets

This directory ships only the lightweight, hash-verified fixed evaluation inputs required for local verification, decontamination, and Docker code scoring:

- `project2_release_v5_20261108/release/`: Fixed `project2_math_dev.jsonl` (256 math dev items), `project2_code_dev.jsonl` (200 code dev items), and their SHA-256 `manifest.json`.
- `evaluation/reviewed_comparators.json`: Reviewed code comparator registry bound to the SHA-256 digest of `project2_code_dev.jsonl`.
- `math/math500_test.jsonl`: Fixed `MATH-500` benchmark used for training decontamination checks and shared math evaluator verification.

Bundled benchmark fixtures remain subject to their respective upstream dataset licenses. Large training pools (`DAPO-Math-17k`, `OpenCodeReasoning`, `Reasoning Gym`) and official EvalPlus JSONLs are downloaded and verified on demand into `runs/` and `data/code_benchmarks/official/` via `python scripts/quickstart.py --mode prepare`.
