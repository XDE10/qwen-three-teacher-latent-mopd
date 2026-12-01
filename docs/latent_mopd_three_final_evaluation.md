# Dev Evaluation, Docker Candidate Scoring & Historical Nine-Benchmark Records

> **Scope boundary**: This repository includes runnable end-to-end scripts for **three-domain dev evaluation** (`math_dev`, `code_dev`, `logic_dev`) and **Docker-sandboxed code candidate scoring** (`code_dev`, plus external `humanevalplus` / `mbppplus` candidates). The nine-benchmark Step 70 table in the README and closeout report documents **historical closeout records**; this repository does not bundle an external nine-benchmark inference harness.

Development sets are used solely for checkpoint selection (steps 60, 70, 80 -> selected **Step 70**). Final benchmark test sets are never used for training or model selection.

## 1. Three-Domain Dev Evaluation (End-to-End Runnable)

```bash
# Generate predictions (omit --checkpoint to evaluate Base R1)
python -m scripts.evaluate_latent_mopd_three_dev \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-dir runs/dev/step62
```

- **Dev formatting & prompt contract**: `math_dev` and `code_dev` use the pinned v5 dev sets with v3 prompt rendering, while `logic_dev` uses the current release `logic_dev.jsonl` with training `render_prefix()`. All three domains extract only the substring after the first `</think>` tag (outputs without a closing `</think>` tag pass an empty string to the grader), so public dev scores reflect this formatting contract. Each `<suite>.summary.json` records `source_sha256`, `prompt_contract_sha256`, and `rendered_prompts_sha256`.
- Math (`math_dev.summary.json`) and Logic (`logic_dev.summary.json`) are scored automatically during the run.
- Code candidates (`code_dev.candidates.jsonl`) **must be scored inside Docker**:

```bash
docker pull python:3.8-slim-bookworm
CODE_IMG=$(docker image inspect --format '{{.Id}}' python:3.8-slim-bookworm)
python -m scripts.score_code_local_v3 runs/dev/step62 \
  --suites code_dev --code-image "$CODE_IMG" --scores-root runs/scores
```

## 2. Official EvalPlus Docker Sandbox (External Candidate Scoring)

`scripts/score_code_local_v3.py` scores externally generated `<CANDIDATE_DIR>/humanevalplus.candidates.jsonl` or `<CANDIDATE_DIR>/mbppplus.candidates.jsonl` inside a sealed EvalPlus v0.3.1 Docker container (zero network, read-only rootfs, non-root candidate workers):

- **Single-sample (`--samples-per-task 1`, default)**: one JSON object per official `task_id` (`{"task_id": "...", "text": "..."}`).
- **Multi-sample (`--samples-per-task N`, e.g. `2` for MBPP `378x2`)**: full official task set with exactly `N` rows per `task_id` and integer `sample_index` covering `0..N-1` (`{"task_id": "...", "sample_index": 0, "text": "..."}`). Aggregates all candidates (`pass_at_1_base = base_passed / total_candidates`, `pass_at_1_plus = plus_passed / total_candidates`, where Plus requires Base pass).
- **Official benchmark integrity**: Both `scripts/evaluate_evalplus_v2.py` and `scripts/score_code_local_v3.py` verify the local EvalPlus JSONL SHA-256 against pinned `OFFICIAL_CODE` digests before staging or running Docker; tampered benchmark files fail closed with instructions to re-run `python -m scripts.restore_official_benchmarks`.
- **Isolated result channel**: The prepared samples file is mounted read-only, while candidate workers drop irreversibly to UID/GID 65534 and retain only container-scoped bounded scratch; the 128 MiB `/results` tmpfs remains evaluator-parent-only. The parent exports one exact, size-bounded `samples_eval_results.json` frame through a descriptor closed before candidate code runs. Logs, protocol metadata, and published scores stay in a host staging directory that is never mounted into the container. The host then requires a no-follow regular file, validates its schema and task set, and atomically publishes it; wildcard result names are ignored.
- **Per-suite safe reuse**: Each suite binds `candidate_sha256`, `dataset_sha256`, `image_id`, and `scoring_protocol_version` (plus `registry_sha256` and `worker_sha256` for `code_dev`, and `samples_per_task` for EvalPlus), re-verifying staged candidates and subprocess-measured hashes before committing. Adding a new suite scores incrementally without touching previously scored suites; changing candidates, benchmark data, comparator registry, worker script, or protocol without `--force` fails before overwriting any candidate copy.
- Scorers sharing an output directory merge suite entries under a process lock. Reuse checks the stored candidate copy and result file against their hashes. A missing, modified, or older unsealed result is scored again when the input identity matches.

```bash
python -m scripts.restore_official_benchmarks
docker build -f scripts/docker/evalplus-0.3.1.Dockerfile -t evalplus-sandbox:0.3.1 .
EVALPLUS_IMG=$(docker image inspect --format '{{.Id}}' evalplus-sandbox:0.3.1)

# Replace <CANDIDATE_DIR> with a directory containing mbppplus.candidates.jsonl (and/or humanevalplus.candidates.jsonl)
python -m scripts.score_code_local_v3 <CANDIDATE_DIR> \
  --suites mbppplus \
  --samples-per-task 2 \
  --evalplus-image "$EVALPLUS_IMG" \
  --scores-root runs/scores
```

## 3. Historical Nine-Benchmark Step 70 Protocol & Audit Boundary

The historical Step 70 closeout scores in [RESULTS.md](RESULTS.md), [reports/latent_mopd_three_closeout_20261121/README.md](../reports/latent_mopd_three_closeout_20261121/README.md), and [scores.json](../reports/latent_mopd_three_closeout_20261121/scores.json) were collected under the following benchmark specifications:

- **Math**: `AIME24` ($30\times16$, $T=0.7$), `AIME25` ($30\times16$, $T=0.6$), `Minerva` ($272\times4$, $T=0.7$); `max_tokens=31744`; `Math-Verify` primary grading.
- **Code**: `MBPP` / `MBPP+` ($378\times2$, $T=0.7$, `max_tokens=16384`) in EvalPlus 0.3.1 Docker; `LiveCodeBench-e` (165 generated $\times 4 = 660$, 67 date-filtered scored $\times 4 = 268$, $T=0.6$, `max_tokens=16384`).
- **Logic**: `BBH` ($1080\times1$, $T=0.7$, `max_tokens=8192`); `MuSR` ($750\times1$, $T=0.7$, `max_tokens=8192`, diagnostic retest re-ran 250 object-placement items and reused 500 original outputs); `Reasoning Gym` ($925\times1$, $T=0.7$, `max_tokens=16384`, local 925-item rebuild with 621 full-credit items + 3.39 pp partial credit).

**Verification boundary**: `python tools/verify_repository.py` checks schema, hash formats, count bounds, and derivable internal arithmetic of `scores.json`. Original scores, reviewed scores, and prompt-adjusted diagnostic retests are reported separately. Because the archived local Step 70 weight copy does not include its original sealed `checkpoint_manifest.json`, third-party verification of the historical weight-to-score hash chain remains an explicit audit gap.
