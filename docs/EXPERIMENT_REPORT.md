# Qwen Three-Teacher Latent-MOPD: Technical Architecture, End-to-End Pipeline & Full Experiment Report

> **Evidence Scope**: This report consolidates verified results from our single-GPU reproduction (`reports/latent_mopd_three_closeout_20261121/scores.json`) and historical baseline stages. It strictly distinguishes measured GPU/Docker results, published paper references, original vs. prompt-adjusted retest scores, and CPU-only configurations.

---

## 1. Three-Stage Research & Engineering Evolution

```mermaid
flowchart LR
    S1["Stage 1: Qwen2.5 Dual-Teacher OPD-v3<br/>Student: Qwen2.5-1.5B-Instruct<br/>Teachers: Math-7B / 14B-Inst + Coder-7B<br/>Objective: Mixed-batch Reverse KL"] --> S2["Stage 2: R1 Dual-Domain Latent-MOPD<br/>Student: DeepSeek-R1-Distill-Qwen-1.5B (LoRA)<br/>Teachers: JustRL-1.5B + Archer2.0-Code-1.5B<br/>Objective: Top-16 + Last-3 Alignment"]
    S2 --> S3["Stage 3 (Mainline): R1 Three-Teacher Latent-MOPD<br/>Student: DeepSeek-R1-Distill-Qwen-1.5B (Full-Param)<br/>Teachers: Math + Code + Logic (1.5B each)<br/>62 Formal + Derived 70/80 Steps -> Step 70 Final Eval"]
```

- **Stage 1 (OPD-v3, Historical)**: Demonstrated that on-policy distillation significantly outperforms offline SeqKD SFT on an instruction-tuned 1.5B student, and revealed that teacher prior distance governs high-LR stability (`Qwen2.5-Math-7B-Instruct` initial KL `0.369` vs. `Qwen2.5-14B-Instruct` `0.170`). Replacing `Math-7B` with `14B-Instruct + Coder-7B` (`d4_math14b_lr1e-4`) passed Gate v2 with zero warnings and beat D0 across all 6 benchmarks at step 50.
- **Stage 2 (Dual-Domain R1 LoRA, Exploratory)**: Improved `code_dev` (+4.00 pp, 35.0% -> 39.0%) but degraded `math_dev` (-3.13 pp) under 8K greedy evaluation, motivating full-parameter three-teacher alignment with paper-matched datasets.
- **Stage 3 (Three-Teacher Full-Param Latent-MOPD, Mainline)**: Independent single-GPU reconstruction of [arXiv:2610.02381 Table 1](https://arxiv.org/html/2610.02381v1#S4.T1) with pinned Math/Code/Logic 1.5B teachers, 5,952 deduplicated prompts per domain, 62 formal steps + derived continuation to 80 steps, selecting **Step 70** via paired three-domain dev evaluation for nine-benchmark final scoring.

---

## 2. Core Algorithm & Mathematical Formulation

### 2.1 Single-Template Routing & 151,665 Shared Support

1. Every prompt is tokenized **once** using the student chat template (`enable_thinking=False`).
2. Student online rollouts produce `[prefix_ids + response_ids]`, passed **verbatim** to the domain-routed frozen teacher without re-decoding or applying teacher chat templates.
3. Startup `tokenizer_audit` verifies that all 4 models share identical, contiguous token IDs `0..151664` (`SUPPORT = 151665`) and identical Qwen2 architecture (`28` layers, `1536` hidden size). All logits are sliced and normalized strictly over `[:151665]`.

### 2.2 Top-16 Candidate Advantage & Last-3 Latent Alignment

Core math helpers live in `src/losses/latent_opd.py`, while the training loop executes the chunked scoring and objective path in `score()`, `objective()`, and `update()` inside `src/training/latent_mopd_three.py`:

1. **Full-Support Log-Probabilities** (LM head linear projection executes inside BF16 CUDA autocast, then logits are cast via `.float()` to FP32 in chunks of `LOGIT_ROWS = 256` shifted prediction positions for `[:151665]` slicing, Top-16 selection, and `logsumexp`):
   $$\log p_S(v \mid x, y_{<i}) = z_S^{(i)}[v] - \operatorname{logsumexp}_{u < 151665} z_S^{(i)}[u], \qquad \log p_T(v \mid x, y_{<i}) = z_T^{(i)}[v] - \operatorname{logsumexp}_{u < 151665} z_T^{(i)}[u]$$
2. **Top-16 Candidate Reward & Uncentered Step-Std Scaling** ($\sigma_{\text{step}}$ is computed across the **entire step** via `reward_scale()`, whereas $N_{\text{tok}}$ below is the count of valid shifted prediction positions in the **current packed microbatch**, accumulated across microbatches weighted by `len(microbatch_responses) / len(step_responses)`):
   $$r_{i,k} = \operatorname{softmax}_{u \in \mathcal{C}_i}(z_S^{(i)}[u])[v_k] \cdot \big(\log p_T(v_k) - \log p_S(v_k)\big), \quad \mathcal{C}_i = \operatorname{TopK}_{16}(z_S^{(i)})$$
   $$\sigma_{\text{step}} = \max\!\big(\operatorname{std}_{\text{ddof}=1}(\{r_{i,k}\}),\; 10^{-6}\big), \qquad A_{i,k} = \frac{r_{i,k}}{\sigma_{\text{step}}}$$
   $$\mathcal{L}_{\text{token}} = -\frac{1}{N_{\text{tok}}} \sum_{i=1}^{N_{\text{tok}}} \sum_{k=1}^{16} \operatorname{stopgrad}(A_{i,k}) \cdot \log p_S(v_k \mid x, y_{<i})$$
3. **Last-3 Hidden-State Alignment** ($N_{\text{tok}}$ is likewise the current microbatch's valid shifted positions, weighted across microbatches by response fraction):
   $$\mathcal{L}_{\text{latent}} = \frac{1}{N_{\text{tok}}} \sum_{i=1}^{N_{\text{tok}}} \frac{1}{3D} \sum_{\ell \in \{26,27,28\}} \left\| \frac{h_S^{(\ell,i)}}{\|h_S^{(\ell,i)}\|_2} - \operatorname{stopgrad}\!\left(\frac{h_T^{(\ell,i)}}{\|h_T^{(\ell,i)}\|_2}\right) \right\|_2^2$$
4. **Per-Teacher Linear Crossfade** (domain round-robin `math -> code -> logic`, teacher-local completed update count $u_d$):
   $$w_{\text{token}}(u_d) = \min\!\left(1.0,\; \frac{u_d}{10}\right), \qquad w_{\text{latent}}(u_d) = \max\!\left(0.0,\; 1.0 - \frac{u_d}{10}\right)$$
   - Global steps `1–3`: pure latent alignment ($w_{\text{latent}}=1.0, w_{\text{token}}=0.0$).
   - Global steps `4–30`: linear crossfade.
   - Global steps `31+`: pure Top-16 token objective ($w_{\text{token}}=1.0, w_{\text{latent}}=0.0$).
   - *Scale note*: Because each hidden state is L2-normalized before width-averaged MSE, squared distance between unit vectors is bounded by $4$, so at $D = 1536$ per-position $\mathcal{L}_{\text{latent}}$ is bounded by $4 / 1536 \approx 0.00260$, whereas $\mathcal{L}_{\text{token}}$ operates on a different scale with step-std advantage normalization. Thus `0.5 / 0.5` reflects explicit schedule coefficients rather than equal gradient-norm contribution; quantifying relative gradient contributions requires dedicated gradient-norm diagnostics.
5. **Single-GPU Precision, Hidden-State Extraction & Gradient Accumulation**: The trainable student holds **FP32 master parameters** with **BF16 CUDA autocast** during rollout/scoring/backward (including the LM head projection, before `.float()` FP32 logit scoring), while the three frozen teachers load directly in **BF16**. For latent supervision (`rep_weight > 0`), Qwen2 forward requests `output_hidden_states=True` and slices the final 3 states (ending at the pre-LM-head RMSNorm output). Each step generates 32 prompts × 4 responses = 128 responses (1,984 prompts / 7,936 rollouts across the 62-step formal run; 2,240 prompts / 8,960 rollouts through Step 70), packs them within 16-response logical worker boundaries under `PACK_TOKENS = 24576`, weights microbatches by response fraction, and executes one fused AdamW update (`lr = 1e-5`).

---

## 3. Pinned Models & Public Data Sources

| Component | Source / Repo | Pinned Revision / Version |
| :--- | :--- | :--- |
| Student | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| Math Teacher | `hbx/JustRL-DeepSeek-1.5B` | `0637e4096c789c67f9eecbe8355e0bdeddede1c2` |
| Code Teacher | `Fate-Zero/Archer2.0-Code-1.5B-Preview` | `db1e1ff9f3c36f7177f3896358ce26edeb62ce56` |
| Logic Teacher | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` | `a8e647c7a46f04e84ce732d6fa3fa627ba343b8d` |
| Math Pool | `BytedTsinghua-SIA/DAPO-Math-17k` | `65877096c24ffa7abc4e4fa5edb95cf3413a5674` |
| Code Pool | `nvidia/OpenCodeReasoning` | `20a1ca19c0d050fe9057fc08339d6b370ec1c67a` |
| Logic Pool | `reasoning-gym` | `0.1.19` (38 tasks; seeds `test=4242`, `dev=42430021`, `train=42440021`) |
| Decontamination Sets | `aime24`, `aime25`, `minervamath`, `code_generation_lite`, `MATH-500`, v5 `dev`, EvalPlus | Pinned revisions & SHA-256 digests |

- **Source pinning, release rebuilds, and deduplication scope**: `scripts/prepare_latent_mopd_three.py` binds local caches to `(repo, revision, path)` and enforces pinned upstream SHA-256 digests on both download and cache reuse, as well as pinned `MATH-500` and EvalPlus digests during decontamination. Sealed releases are byte-verified against their manifests; rebuilding a fresh release follows the same public rules, though because some `reasoning-gym` generators can depend on Python hash ordering (which is why logic evaluation grades sealed questions and metadata rather than re-indexing), `write_rows()` uses platform line endings, and approval records UTC timestamps, cross-platform rebuild equivalence is evaluated semantically via selected prompts, schedule order, and `prefix_sha256`. Deduplication uses disjoint seeds plus normalized exact-text filtering for logic and adds near-duplicate screening (`ProtectedIndex`) for math and code, scoped to this project's visible training inputs.
- **Public dev formatting contract**: `scripts/evaluate_latent_mopd_three_dev.py` loads `math_dev`/`code_dev` from the pinned v5 dev release with v3 prompt rendering and `logic_dev` from the current release with training `render_prefix()`, and passes only the substring after the first `</think>` tag to each grader (responses lacking `</think>` pass an empty string). Public dev scores therefore reflect this formatting protocol, and each dev summary records `source_sha256`, `prompt_contract_sha256`, and `rendered_prompts_sha256`.

---

## 4. Three-Teacher Mainline Results

### 4.1 Mid-Run Milestone: Checkpoint-28 (8K Greedy Dev)

| Metric | Base R1 | Step 28 | Delta (pp) | Paired Bootstrap 95% CI |
| :--- | ---: | ---: | ---: | :---: |
| `math_dev` (Math-Verify, 256) | 66.41% (170/256) | 68.75% (176/256) | +2.34 | `[-5.08, +9.77]` |
| `code_dev` (Docker, 200) | 35.00% (70/200) | 48.50% (97/200) | **+13.50** | `[+8.50, +19.00]` |
| `logic_dev` (Strict=1.0, 200) | 4.50% (9/200) | 22.50% (45/200) | **+18.00** | `[+11.50, +24.50]` |

*Diagnostic note*: 45 of 46 newly wrong math problems at Step 28 hit the 8,192-token truncation cap, motivating longer generation budgets in final dev selection and benchmark scoring.

### 4.2 Checkpoint Selection: Steps 60 vs. 70 vs. 80

- **32-item/domain initial screen**: Step 60 = **72.92%**, Step 70 = **72.92%** (fewer truncations: 1/8/2 vs. 2/8/3), Step 80 = 68.75%.
- **Expanded paired comparison (Step 60 vs. Step 70)**:
  - `math_dev` (256 items): **224/256 (87.50%, 20 truncated)** vs. 211/256 (82.42%, 34 truncated) — **+5.08 pp**, 95% bootstrap `[+0.78, +9.38]`, McNemar exact $p = 0.0410$. On the 215 jointly completed items, accuracy was **206/215 vs. 204/215** (+0.93 pp, McNemar $p = 0.7539$).
  - `code_dev` (128 items): 72/128 vs. 73/128 (−0.78 pp, 95% CI `[-8.59, +7.03]`).
  - `logic_dev` (128 items): 81/128 vs. 83/128 (−1.56 pp, 95% CI `[-9.38, +6.25]`, truncations 9 vs. 14).
- **Decision**: Select **Step 70** for nine-benchmark final evaluation (within-run dev selection evidence, driven mainly by `math_dev` and lower truncation).

### 4.3 Nine-Benchmark Final Evaluation (Step 70 vs. Paper Table 1)

| Domain | Benchmark | Sampling ($n \times k$, $T$, `max_tokens`) | Paper Base | Paper Step 62 | Local Step 70 Original | Local Step 70 Review | Local Step 70 Retest |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Math | AIME24 | $30\times16$, $T=0.7$, 31,744 | 29.2 | 50.8 | **50.42** | 50.42 | — |
| Math | AIME25 | $30\times16$, $T=0.6$, 31,744 | 21.9 | 36.9 | **36.88** | 37.08 | — |
| Math | Minerva | $272\times4$, $T=0.7$, 31,744 | 29.9 | 36.3 | **38.60** | 39.15 | — |
| Code | MBPP | $378\times2$, $T=0.7$, 16,384 | 54.4 | 65.7 | 16.40 | 24.21 | **70.90** (536/756) |
| Code | MBPP+ | $378\times2$, $T=0.7$, 16,384 | 45.2 | 55.7 | 14.55 | 20.37 | **58.60** (443/756) |
| Code | LiveCodeBench-e | 67 scored $\times 4$, $T=0.6$, 16,384 | 51.1 | 73.1 | 70.90 | 70.90 | **73.13** (196/268) |
| Logic | BBH | $1080\times1$, $T=0.7$, 8,192 | 39.9 | 66.3 | **68.15** | 68.15 | — |
| Logic | MuSR | $750\times1$, $T=0.7$, 8,192 | 46.4 | 52.4 | 50.40 | 50.40 | **51.07** (383/750) |
| Logic | Reasoning Gym | $925\times1$, $T=0.7$, 16,384 | 24.6 | 52.4 | **70.52** *(local rebuild)* | 70.86 | — |

See `reports/latent_mopd_three_closeout_20261121/scores.json` for complete denominators, truncation counts, and receipt hashes.

---

## 5. Historical Stage-1 Reference: Qwen2.5-1.5B Dual-Teacher OPD-v3

| Model / Checkpoint | `math_dev` (MV) | `code_dev` (200) | `MATH-500` (MV) | `GSM8K` (MV) | `HumanEval` Base / Plus | `MBPP` Base / Plus |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| D0 (`Qwen2.5-1.5B-Instruct`) | 58.20% | 39.00% | 55.00% | 73.92% | 51.22% / 46.95% | 64.55% / 55.29% |
| SFT (`SeqKD-Mix`) | 58.59% | 38.50% | — | — | — | — |
| D3 General (`7B-Instruct` @80) | 61.33% | 40.00% | **58.80%** | 77.26% | 54.27% / 50.61% | **67.72% / 59.52%** |
| D4 Dual (`Math-7B+Coder-7B` 3e-5 @80) | 59.77% | 41.00% | 58.00% | 74.60% | 59.76% / 54.88% | 65.34% / 56.61% |
| D4 Prox07 (`α=0.7` @80) | 55.47% | 43.00% | 55.20% | 73.77% | **62.80% / 57.32%** | 63.76% / 54.23% |
| **D4 Math14B (`14B-Inst+Coder-7B` @50)** | 58.59% | **43.00%** | 56.80% | **78.09%** | 61.59% / 54.88% | 65.08% / 55.82% |
| **D4 Math14B (`14B-Inst+Coder-7B` @80)** | **60.94%** | 41.50% | 56.80% | 77.26% | 60.37% / 55.49% | 64.55% / 55.03% |

---

## 6. Key Engineering Lessons

1. **Single-GPU 16K Memory Discipline**: Keeping FP32 student master weights with BF16 CUDA autocast and BF16 frozen teachers, separating rollout (`rollout_batch=4`) from chunked `fp32` logit scoring (`LOGIT_ROWS=256`), packing within worker boundaries (`PACK_TOKENS=24576`), non-reentrant activation checkpointing, and releasing rollout allocator cache between rollout and scoring prevented 96 GB OOMs across 80 full steps.
2. **Atomic Checkpoint Sealing & Pinning**: Historical runs persisted student weights, full AdamW state, Python/NumPy/Torch/CUDA RNGs, and SHA-256 manifests for cold recovery after interruptions. In the current closeout codebase (verified by offline CPU regressions), checkpoint export additionally bundles the student tokenizer with `use_cache=True` and supports `--pin-steps` so rolling cleanup preserves selection checkpoints such as Step 70 during `62 -> 80` continuation.
3. **Evaluation Prompt & Sandbox Rigor**: MBPP rose from 16.40% to 70.90% on identical Step-70 weights once reasoning output formatting and function extraction matched EvalPlus 0.3.1, underscoring the need to version prompts, extractors, candidate digests, and Docker images alongside scores.

---

## 7. Evidence Boundaries & Planned Follow-Ups (P1)

- **Cross-source comparison & causal attribution**: Table 4.3 compares local Step 70 against published paper Base and Step 62 references; a matched-protocol local three-teacher `Base` vs. `token-only` vs. `last-3 latent` ablation was not executed, so this report does not claim isolated causal attribution of the latent channel in the three-teacher setting.
- **Audit & benchmark boundaries**: The public repository verifies `scores.json` schema and internal arithmetic and provides runnable dev/Docker scoring pipelines, but does not ship an external nine-benchmark inference harness; the archived local Step 70 weight copy lacks its original sealed `checkpoint_manifest.json`. Reasoning Gym uses a local 925-item rebuild (`621/925` full credit + `3.39 pp` partial credit), and MuSR diagnostic retest re-ran 250 object-placement items while reusing 500 original outputs.
- **Planned research follow-ups (P1)**: (1) Same-protocol local comparison of `Base`, three-teacher `token-only`, and `last-3 latent` at both **Step 62** and **Step 70**; (2) MBPP `2x2` (original/adjusted prompt × original/adjusted extractor) reusing one generation per prompt; (3) Optional full nine-benchmark replay on newly sealed checkpoints depending on release goals and GPU budget.
- **Planned engineering follow-up (P1)**: Portable cross-machine `run_identity` with explicit path mapping and verification.
