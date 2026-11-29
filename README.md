<div align="center">

# Qwen Three-Teacher Latent-MOPD

**Single-GPU Multi-Teacher On-Policy Distillation (Math + Code + Logic) for `DeepSeek-R1-Distill-Qwen-1.5B`**

**English** | [简体中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-green.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c.svg)](requirements/cuda.txt)
[![Paper](https://img.shields.io/badge/arXiv-2610.02381-b31b1b.svg)](https://arxiv.org/html/2610.02381v1)

</div>

---

## Overview

**Qwen Three-Teacher Latent-MOPD** is a clean, self-contained, single-GPU reproduction of the same-family **last-3 Latent-MOPD** recipe from [Latent-MOPD (arXiv:2610.02381, Table 1)](https://arxiv.org/html/2610.02381v1#S4.T1).

Three frozen 1.5B domain specialists (**Math**, **Code**, **Logic**) distill into a single **`DeepSeek-R1-Distill-Qwen-1.5B`** student via online rollouts, **Top-16 candidate token advantages**, and **last-3 layer normalized hidden-state alignment** with per-teacher linear crossfade. At inference and deployment time, **only the single 1.5B student model is loaded**.

```mermaid
flowchart LR
    P["Approved Domain Prompt<br/>(Math / Code / Logic)"] --> S["Student Online Rollout<br/>DeepSeek-R1-Distill-Qwen-1.5B<br/>32 prompts x 4 responses (<=16K)"]
    S --> T["Routed Frozen 1.5B Teacher<br/>(Verbatim Student Token IDs)<br/>151,665 Shared Vocab Support"]
    T --> L1["Top-16 Candidate Advantage<br/>(Full-Support Log-Prob Diff / Step Std)"]
    T --> L2["Last-3 Hidden Alignment<br/>(L2-Normalized Layer MSE)"]
    L1 --> U["Per-Teacher Crossfade<br/>(0->10 updates) + Single AdamW Step"]
    L2 --> U
```

### Pinned Models (151,665 Shared Contiguous Token IDs)

| Role | Hugging Face Model | Pinned Revision |
| :--- | :--- | :--- |
| **Student** (FP32 params + BF16 CUDA autocast) | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| **Math Teacher** (Frozen BF16) | `hbx/JustRL-DeepSeek-1.5B` | `0637e4096c789c67f9eecbe8355e0bdeddede1c2` |
| **Code Teacher** (Frozen BF16) | `Fate-Zero/Archer2.0-Code-1.5B-Preview` | `db1e1ff9f3c36f7177f3896358ce26edeb62ce56` |
| **Logic Teacher** (Frozen BF16) | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` | `a8e647c7a46f04e84ce732d6fa3fa627ba343b8d` |

---

## One-Command Quickstart (CPU — Zero GPU Required)

Clone or download the ZIP and run **one command** to verify repository integrity and execute one real backward + AdamW step on a tiny Qwen2 model (auto-creates `.venv` if core dependencies are not already installed):

```bash
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd

python scripts/quickstart.py
```

Or with `Makefile`:

```bash
make demo   # Verify repo + run 1 real trainer backward/AdamW step on CPU
make test   # Run full CPU regression suite + compile check + anti-hardcoding check
```

Seeing **`1 passed`** confirms the real training loop, Top-16 + last-3 loss, and optimizer step work end-to-end on your machine.

---

## End-to-End GPU Reproduction Pipeline

Training requires **one BF16-capable CUDA GPU** (the formal 16K run was executed on a single 96 GB GPU with all four 1.5B models resident; lowering `--rollout-batch` reduces rollout-phase concurrency only—all four models, FP32 student parameters, AdamW state, and `PACK_TOKENS=24576` / 16-response training packing remain, while lowering `--max-new-tokens` changes the experimental token budget; exact lower-VRAM ceilings remain unverified). All weights and datasets download automatically from pinned Hugging Face / GitHub releases with zero hardcoded private paths (`stage_weights()` reuses verified local weight bytes without re-downloading, though it currently still queries Hugging Face model metadata online).

### 1. Install CUDA Environment

```bash
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
```

<details>
<summary>Manual installation commands</summary>

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/cuda.txt
python -m pip install --no-deps -e .
```

</details>

### 2. Audit Tokenizers & Prepare Pinned Datasets

One-command preparation (audits the 4 pinned tokenizers, restores EvalPlus benchmarks, builds & deduplicates all three domains against protected evaluation sets, and writes `runs/latent_mopd_three/release/manifest.json`):

```bash
python scripts/quickstart.py --mode prepare
```

> Want strict two-step human manifest review? Run `python -m scripts.prepare_latent_mopd_three build` followed by `approve --candidate-sha256 <SHA256> --approver <name> --note <note>`. See [docs/latent_mopd_three.md](docs/latent_mopd_three.md).

### 3. GPU Smoke Run & Formal Training

```bash
# 6-step GPU smoke test (covers pure latent steps 1-3 and mixed steps 4-6)
python scripts/quickstart.py --mode smoke

# Full 62-step formal training (32 prompts x 4 responses, max 16,384 new tokens, lr=1e-5)
python scripts/quickstart.py --mode train
```

To resume an interrupted run in the same output directory, append `--resume` to `python -m src.training.latent_mopd_three latent ...`. To extend a completed checkpoint into a new derived budget (e.g., `62 -> 80` steps without mutating the parent checkpoint), use [`scripts/continue_latent_mopd_three.py`](scripts/continue_latent_mopd_three.py) with `--pin-steps 70` to protect Step 70 from rolling cleanup (or `--stop-at-step 70` to stop directly at Step 70; see [docs/latent_mopd_three_continuation.md](docs/latent_mopd_three_continuation.md)).

### 4. Dev Evaluation & Docker Sandboxed Code Scoring

> **Virtualenv note**: `scripts/quickstart.py` installs dependencies into `.venv` without activating your current shell. Before running direct `python -m ...` commands below, activate `.venv` (Linux/WSL/macOS: `source .venv/bin/activate`; Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; Windows CMD: `.venv\Scripts\activate.bat`) or invoke the interpreter directly (`.venv/bin/python -m ...` on POSIX, `.\.venv\Scripts\python.exe -m ...` on Windows; skip if you used `--use-current-python`).

```bash
# Generate three-domain dev predictions (omit --checkpoint to evaluate Base R1)
python -m scripts.evaluate_latent_mopd_three_dev \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-dir runs/dev/step62

# Score generated code strictly inside Docker (never executed on the host)
docker pull python:3.8-slim-bookworm
CODE_IMG=$(docker image inspect --format '{{.Id}}' python:3.8-slim-bookworm)
python -m scripts.score_code_local_v3 runs/dev/step62 \
  --suites code_dev --code-image "$CODE_IMG" --scores-root runs/scores
```

Full evaluation protocols and EvalPlus Docker instructions are documented in [docs/latent_mopd_three_final_evaluation.md](docs/latent_mopd_three_final_evaluation.md).

---

## Main Results (Step 70 Across Nine Benchmarks)

The deduplicated candidate pool holds `5,952 × 3` prompts, of which the 62-step formal run consumes **1,984 prompts / 7,936 rollouts** (2,240 prompts / 8,960 rollouts through Step 70). Checkpoint selection compared steps **60, 70, and 80** on paired three-domain dev sets: Steps 60 and 70 tied on the 32-item/domain screen (`72.92%` vs. `72.92%`, with fewer truncations at Step 70), and expanded paired `math_dev` (256 items) selected **Step 70** (+5.08 pp over Step 60, McNemar exact $p = 0.0410$; paired 95% CIs on `code_dev` and `logic_dev` crossed zero).

All scores below compare **published paper baselines** ([Table 1](https://arxiv.org/html/2610.02381v1#S4.T1), which reports final **Step 62**) against our dev-selected **Step 70** student checkpoint. Original scores and prompt-adjusted retest scores (using the exact same verified Step 70 weights) are reported separately for full transparency. MBPP/MBPP+ `378×2` scores report **pass@1 estimated from 2 samples per task**, and MuSR retest (`51.07%`, `383/750`) re-ran only the **250 object-placement items** while reusing 500 original outputs.

| Domain | Benchmark | Paper Base | Paper Step 62 | Local Step 70 (Original) | Local Step 70 (Retest) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Math** | AIME24 ($30\times16$) | 29.2 | 50.8 | **50.42** | — |
| **Math** | AIME25 ($30\times16$) | 21.9 | 36.9 | **36.88** | — |
| **Math** | Minerva ($272\times4$) | 29.9 | 36.3 | **38.60** | — |
| **Code** | MBPP ($378\times2$) | 54.4 | 65.7 | 16.40 | **70.90** *(536/756)* |
| **Code** | MBPP+ ($378\times2$) | 45.2 | 55.7 | 14.55 | **58.60** *(443/756)* |
| **Code** | LiveCodeBench-e ($67\times4$) | 51.1 | 73.1 | 70.90 | **73.13** *(196/268)* |
| **Logic** | BBH ($1080\times1$) | 39.9 | 66.3 | **68.15** | — |
| **Logic** | MuSR ($750\times1$) | 46.4 | 52.4 | 50.40 | **51.07** *(383/750)* |
| **Logic** | Reasoning Gym ($925\times1$) | 24.6 | 52.4 | **70.52** *(local rebuild)* | — |

- Full machine-readable scores, denominators, sampling hyperparameters, and retest notes: [reports/latent_mopd_three_closeout_20261121/README.md](reports/latent_mopd_three_closeout_20261121/README.md) & [scores.json](reports/latent_mopd_three_closeout_20261121/scores.json).
- Comprehensive architecture, math derivations, and full multi-stage experiment report (including historical OPD-v3 dual-teacher ablations): [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

### Evidence Scope, Limitations & Planned Follow-Ups

- **Executable scope vs. historical closeout records**: This public repository provides end-to-end runnable pipelines for data preparation, single-GPU training/continuation, three-domain dev evaluation, and Docker-sandboxed scoring (`code_dev` and external EvalPlus candidates, single- or multi-sample). The nine-benchmark Step 70 numbers above are **historical closeout records** verified by schema/arithmetic checks and recorded receipt hashes; the repository does not bundle an external nine-benchmark inference harness, and the archived local Step 70 weight copy lacks its original sealed `checkpoint_manifest.json` (so third-party weight-to-score hash chain verification remains an explicit audit gap).
- **Attribution & selection boundaries**: Paper Base and Paper Step 62 are cross-source published references; a matched-protocol local three-teacher `Base` vs. `token-only` vs. `last-3 latent` ablation was not run, so these results demonstrate single-GPU reproduction reaching paper-comparable levels rather than isolated causal attribution of the latent channel. Step 70 selection over Step 60 was driven primarily by `math_dev` (`211/256 -> 224/256`, truncations `34 -> 20`; jointly completed items `204/215 -> 206/215`), while `code_dev` and `logic_dev` paired intervals crossed zero. Reasoning Gym (`70.52%`) uses a local 925-item rebuild (621/925 full credit + 3.39 pp partial credit), and MBPP/MBPP+ show high sensitivity to reasoning prompt/extraction protocol.
- **Planned follow-ups (P1)**: (1) Research: matched-protocol local `Base` vs. `token-only` vs. `last-3` at Steps 62 and 70, plus an MBPP `2x2` (prompt × extractor) diagnostic reusing one generation per prompt, and optional full nine-benchmark replay on newly sealed checkpoints; (2) Engineering: portable cross-machine run identity with explicit path remapping and verification.

---

## Repository Layout

```text
.
├── README.md                    # English documentation (default)
├── README_ZH.md                 # Simplified Chinese documentation
├── AGENTS.md                    # Standardized handbook for external AI agents
├── LICENSE                      # Apache License 2.0
├── CONTRIBUTING.md              # Contribution guidelines & core invariants
├── pyproject.toml               # PEP 621 package metadata & CLI entry points
├── Makefile                     # Standard task shortcuts
├── requirements/                # cpu.txt & cuda.txt pinned dependency sets
├── configs/                     # Prompt rendering contract
├── src/
│   ├── training/                # Three-teacher Latent-MOPD trainer, rollout, runtime, cache
│   ├── losses/                  # Top-16 candidate advantage & last-3 hidden alignment
│   ├── teachers/                # Single-template routing contract & vocabulary audit
│   ├── data/                    # Approved input loader, decontamination, Docker code sandbox
│   └── evaluation/              # Math-Verify, reviewed code comparators, EvalPlus integration
├── scripts/
│   ├── quickstart.py            # Cross-platform one-command setup, demo & training runner
│   ├── prepare_latent_mopd_three.py
│   ├── evaluate_latent_mopd_three_dev.py
│   ├── score_code_local_v3.py   # Docker-sandboxed local code scorer
│   ├── continue_latent_mopd_three.py
│   ├── restore_official_benchmarks.py
│   └── docker/                  # EvalPlus v0.3.1 Dockerfile
├── data/                        # Fixed dev/test evaluation inputs & comparator registry
├── tests/                       # CPU unit & contract regression suite
├── tools/verify_repository.py   # Community files, digests & anti-hardcoding verifier
├── docs/                        # Architecture, training, continuation, eval & full report
└── reports/                     # Step 70 closeout scores & structured receipts
```

---

## For AI Agents

Automated coding agents setting up, downloading weights/data, running tests, training, or deploying this repository should read **[AGENTS.md](AGENTS.md)** first.

## Citation

If you use this codebase or reproduction, please cite the original Latent-MOPD paper and this repository:

```bibtex
@article{latent_mopd_2026,
  title   = {Latent-MOPD: Multi-Teacher On-Policy Distillation via Latent Alignment},
  journal = {arXiv preprint arXiv:2610.02381},
  year    = {2026},
  url     = {https://arxiv.org/html/2610.02381v1}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
