# AGENTS.md — AI Agent Operational Guide

This document is designed for **external AI coding agents** (e.g., Codex, Claude Code, Cursor, Antigravity) to autonomously inspect, install, download weights/datasets, verify, train, evaluate, and deploy **Qwen Three-Teacher Latent-MOPD**.

---

## 1. Project Summary

- **Goal**: Single-GPU three-teacher on-policy distillation (`math` + `code` + `logic`) into `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` using Top-16 candidate advantages and last-3 hidden-state alignment (reproducing arXiv:2610.02381 Table 1).
- **Deployment footprint**: Training loads 1 trainable 1.5B student + 3 frozen 1.5B teachers; **deployment / inference loads only the single 1.5B student checkpoint** (`checkpoint-N/student/`).
- **License**: Apache-2.0 (`LICENSE`).
- **Docs**: [README.md](README.md) (English) | [README_ZH.md](README_ZH.md) (Chinese) | [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

---

## 2. Repository Map (Key Entry Points)

| Path | Purpose |
| :--- | :--- |
| `scripts/quickstart.py` | **Primary one-command launcher** (`demo`, `test`, `verify`, `install-cpu`, `install-cuda`, `cuda-check`, `audit`, `prepare`, `smoke`, `train`) |
| `src/training/latent_mopd_three.py` | Core trainer CLI (`audit`, `token`, `latent`) |
| `src/losses/latent_opd.py` | Top-16 candidate scoring, step-std advantage scaling, last-3 L2-normalized MSE, per-teacher crossfade |
| `scripts/prepare_latent_mopd_three.py` | Pinned dataset downloader, deduplication, and release builder (`build`, `approve`, `auto`) |
| `scripts/continue_latent_mopd_three.py` | Derived continuation (`checkpoint-N` -> extended budget) preserving optimizer & RNG |
| `scripts/evaluate_latent_mopd_three_dev.py` | Three-domain dev generator + Math-Verify / Reasoning Gym scoring |
| `scripts/score_code_local_v3.py` | **Docker-sandboxed** scorer for `code_dev`, `humanevalplus`, `mbppplus` |
| `scripts/restore_official_benchmarks.py` | Downloads & verifies EvalPlus official benchmark JSONLs |
| `tools/verify_repository.py` | Verifies required files, fixed data SHA-256 digests, score schema, and **forbids personal hardcoding** |

---

## 3. Environment Prerequisites & Pre-Flight Checks

- **Python**: `3.11` – `3.13` (3.11 and 3.12 verified in CI; `reasoning-gym==0.1.19` requires `>=3.11`).
- **OS**: Linux / WSL2 / macOS / Windows for CPU verification; Linux or WSL2 with NVIDIA CUDA GPU (BF16) for training; Docker required for code scoring.
- **Network**: Required once for `pip` packages, Hugging Face pinned models/datasets, and GitHub benchmark releases.

Run these read-only checks before installing or training:

```bash
python --version
git status -sb
nvidia-smi                 # Only if training/evaluating on GPU
docker info --format '{{.ServerVersion}}'  # Only if scoring generated code
```

---

## 4. One-Command Setup & Verification Runbook

### A. CPU Quickstart (Verify Install + 1 Real Trainer Update)

```bash
python scripts/quickstart.py --mode demo
```

- Automatically creates `.venv` if core dependencies are missing, installs CPU PyTorch `2.8.0` + `requirements/cpu.txt`, runs `tools/verify_repository.py`, and executes `pytest -q tests/test_latent_mopd_three.py -k one_update`.
- If the environment already has PyTorch/Transformers installed, pass `--use-current-python` to skip creating `.venv`.

### B. Full CPU Regression & Integrity Check

```bash
python scripts/quickstart.py --mode test --use-current-python
```

---

## 5. GPU Training, Resume, Evaluation & Deployment Runbook

### Step 1 — Install CUDA Dependencies & Verify BF16 GPU

```bash
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
```

### Step 2 — Download Pinned Tokenizers & Build Approved Data Release

```bash
python scripts/quickstart.py --mode prepare
```

Outputs `runs/latent_mopd_three/release/manifest.json` (5,952 deduplicated prompts per domain for math, code, and logic).

> **Virtualenv note**: `scripts/quickstart.py` installs dependencies into `.venv` without activating your shell. Before switching from `quickstart.py` to direct `python -m ...` commands below, activate `.venv` (Linux/WSL/macOS: `source .venv/bin/activate`; Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; Windows CMD: `.venv\Scripts\activate.bat`) or invoke `.venv/bin/python -m ...` (POSIX) / `.\.venv\Scripts\python.exe -m ...` (Windows) directly (unless you passed `--use-current-python`).
>
> For strict audit mode instead of `auto`, run:
> ```bash
> python -m scripts.prepare_latent_mopd_three build
> sha256sum runs/latent_mopd_three/candidate/candidate_manifest.json
> python -m scripts.prepare_latent_mopd_three approve --candidate-sha256 <SHA> --approver <NAME> --note <NOTE>
> ```

### Step 3 — 6-Step GPU Smoke Test & 62-Step Formal Training

```bash
# 6-step GPU smoke (validates pure-latent + mixed-loss + checkpoint save)
python scripts/quickstart.py --mode smoke

# Formal 62-step run (32 prompts x 4 responses, max 16,384 new tokens, lr=1e-5)
python scripts/quickstart.py --mode train
```

For smaller GPUs (< 80 GB VRAM), you can lower `--rollout-batch` (directly reduces rollout-phase concurrency only; all 4 models, FP32 student weights, AdamW states, and `PACK_TOKENS=24576` / 16-response training packing remain) or `--max-new-tokens` (changes the experimental token budget; exact lower-VRAM ceilings remain unverified):

```bash
python -m src.training.latent_mopd_three latent \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --output-root runs/custom \
  --rollout-batch 2 --max-new-tokens 8192
```

### Step 4 — Resume & Derived Continuation

- **Same-budget resume**: Re-run the exact same command with `--resume`.
- **Extended-budget continuation (e.g., 62 -> 80 steps, preserving Step 70)**:
  ```bash
  python -m scripts.continue_latent_mopd_three \
    --manifest runs/latent_mopd_three/release/manifest.json \
    --parent-checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
    --output-root runs/extended80 \
    --target-step 80 --checkpoint-every 5 --pin-steps 70
  ```
  Pass `--stop-at-step 70` to stop directly at Step 70; when resuming a segmented continuation, re-pass `--pin-steps 70` so rolling cleanup continues protecting Step 70.

### Step 5 — Dev Evaluation & Docker Sandboxed Code Scoring

```bash
python -m scripts.evaluate_latent_mopd_three_dev \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-dir runs/dev/step62

docker pull python:3.8-slim-bookworm
CODE_IMG=$(docker image inspect --format '{{.Id}}' python:3.8-slim-bookworm)
python -m scripts.score_code_local_v3 runs/dev/step62 \
  --suites code_dev --code-image "$CODE_IMG" --scores-root runs/scores
```

### Step 6 — Student Model Deployment / Inference

Every newly sealed checkpoint stores a self-contained Hugging Face directory at `checkpoint-<N>/student/` (model weights, config with `use_cache=True`, effective generation config with `use_cache=True`, and the student tokenizer + chat template). Load it directly with `transformers` or `vLLM` (no teacher models needed):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

ckpt = "runs/formal/latent_mopd_three_latent/checkpoint-62/student"
tokenizer = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16, device_map="auto")
```

> **Historical weight copies without bundled tokenizer files**: Load the tokenizer from the pinned base student revision (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`) and pass `use_cache=True` explicitly to `model.generate(...)`.

---

## 6. Configurable Environment Variables (Zero Hardcoding)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LATENT_MOPD_OUTPUT_ROOT` | `runs` | Default output root for training runs |
| `LATENT_MOPD_ASSETS_DIR` | `runs/latent_mopd_three_assets` | Local cache directory for pinned tokenizers & weights |
| `LATENT_MOPD_MODEL_MIRROR` | `""` (empty) | Optional `rclone` remote mirror; empty downloads directly from Hugging Face |
| `LATENT_MOPD_SCORES_ROOT` | `runs/scores` | Output directory for Docker code scoring results |
| `LATENT_MOPD_CODE_IMAGE` | `""` | Docker image ID (`sha256:...`) for internal `code_dev` sandbox |
| `LATENT_MOPD_EVALPLUS_IMAGE` | `""` | Docker image ID (`sha256:...`) for EvalPlus v0.3.1 sandbox |
| `HF_HOME` / `HF_TOKEN` | Hugging Face defaults | Standard Hugging Face cache path and optional auth token |
| `OMP_NUM_THREADS` | `2` | Recommended CPU thread cap for deterministic pytest runs |

---

## 7. Hard Invariants & Safety Boundaries (Do Not Violate)

1. **Single-Template Token Routing**: Always tokenize prompts once using the student tokenizer and pass verbatim `input_ids` and `attention_mask` to teachers. Never decode and re-tokenize for teachers.
2. **151,665 Contiguous Common Vocabulary**: All teacher/student probabilities must normalize strictly over IDs `0..151664`, verified by `tokenizer_audit`.
3. **Docker-Only Code Execution**: Never execute model-generated code directly on the host OS. If Docker is unavailable, stop and report the missing prerequisite.
4. **No Personal Hardcoding**: Never introduce machine-specific paths, cloud drive aliases, credentials, or large weights into tracked files. Always pass `python tools/verify_repository.py` before finishing.
5. **Preserve Evaluation Isolation**: Never mix `dev` or benchmark test sets into training data, and always report original vs. prompt-retest benchmark scores separately.

---

## 8. Troubleshooting

- **CUDA OOM during rollout**: Lower `--rollout-batch` (e.g., `4 -> 2 -> 1`) or `--max-new-tokens` (`16384 -> 8192`).
- **Slow Hugging Face downloads**: Set `HF_ENDPOINT` or pre-populate `HF_HOME`; the model stager verifies official file SHA-256 / Git blob digests automatically.
- **Docker image not found**: Pull `python:3.8-slim-bookworm` for `code_dev`, or build `scripts/docker/evalplus-0.3.1.Dockerfile` for `humanevalplus`/`mbppplus`, then pass the `sha256:...` image ID explicitly.
- **Windows pytest / fcntl issues**: Use `python scripts/quickstart.py --mode test --use-current-python`; `model_drive_cache.py` gracefully falls back without `fcntl` on Windows.
