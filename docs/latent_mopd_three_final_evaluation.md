# Dev Evaluation & Nine-Benchmark Final Scoring

Development sets are used solely for checkpoint selection (steps 60, 70, 80 -> selected **Step 70**). Final benchmark test sets are never used for training or model selection.

## 1. Three-Domain Dev Evaluation

```bash
# Generate predictions (omit --checkpoint to evaluate Base R1)
python -m scripts.evaluate_latent_mopd_three_dev \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-dir runs/dev/step62
```

- Math (`math_dev.summary.json`) and Logic (`logic_dev.summary.json`) are scored automatically during the run.
- Code candidates (`code_dev.candidates.jsonl`) **must be scored inside Docker**:

```bash
docker pull python:3.8-slim-bookworm
CODE_IMG=$(docker image inspect --format '{{.Id}}' python:3.8-slim-bookworm)
python -m scripts.score_code_local_v3 runs/dev/step62 \
  --suites code_dev --code-image "$CODE_IMG" --scores-root runs/scores
```

## 2. Official EvalPlus Docker Sandbox (HumanEval+ / MBPP+)

```bash
python -m scripts.restore_official_benchmarks
docker build -f scripts/docker/evalplus-0.3.1.Dockerfile -t evalplus-sandbox:0.3.1 .
EVALPLUS_IMG=$(docker image inspect --format '{{.Id}}' evalplus-sandbox:0.3.1)

python -m scripts.score_code_local_v3 runs/eval/step70 \
  --suites humanevalplus mbppplus \
  --evalplus-image "$EVALPLUS_IMG" \
  --scores-root runs/scores
```

## 3. Nine-Benchmark Protocol Summary

- **Math** (`AIME24` 30×16, `AIME25` 30×16, `Minerva` 272×4; `max_tokens=31744`; `Math-Verify` primary grading).
- **Code** (`MBPP` / `MBPP+` 378×2 in EvalPlus 0.3.1 Docker; `LiveCodeBench-e` 67 date-filtered items × 4; `max_tokens=16384`).
- **Logic** (`BBH` 27×40=1080×1, `MuSR` 3×250=750×1 at `max_tokens=8192`; `Reasoning Gym` 37×25=925×1 local rebuild at `max_tokens=16384`).

See [reports/latent_mopd_three_closeout_20261121/README.md](../reports/latent_mopd_three_closeout_20261121/README.md) and [scores.json](../reports/latent_mopd_three_closeout_20261121/scores.json) for full denominators, original scores, and prompt-adjusted retest records.
