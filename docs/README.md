# Documentation & Architecture Index

Read this repository in execution order:

1. [English](../README.md#english) and [简体中文](../README.md#简体中文) describe the CPU demo and GPU workflow.
2. [AGENTS.md](../AGENTS.md) — Standardized guide for external AI agents (install, download, run, evaluate, deploy).
3. [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) — Full mathematical formulation, three-stage evolution, all benchmark numbers, and engineering lessons.
4. [latent_mopd_three.md](latent_mopd_three.md) — Step-by-step CUDA setup, pinned dataset build, smoke test, and 62-step formal training.
5. [latent_mopd_three_continuation.md](latent_mopd_three_continuation.md) — Sealed checkpoint anatomy, same-identity resume, and derived budget continuation (`62 -> 80`).
6. [latent_mopd_three_final_evaluation.md](latent_mopd_three_final_evaluation.md) — Three-domain dev evaluation, Docker code sandboxing, and the historical nine-benchmark protocol.
7. [scripts/README.md](../scripts/README.md) — Command entry points and Docker workers.
8. [data/README.md](../data/README.md) — Data layout and benchmark provenance.

## End-to-End Execution Walkthrough

1. **Data entry**: [`scripts/prepare_latent_mopd_three.py`](../scripts/prepare_latent_mopd_three.py) downloads pinned DAPO-Math-17k, OpenCodeReasoning, and Reasoning Gym sources, filters against `ProtectedIndex` (`src/data/decontamination_v5.py`), enforces the 2,048-token prompt budget, and writes `runs/latent_mopd_three/release/manifest.json`.
2. **One training step**: [`src/training/latent_mopd_three.py`](../src/training/latent_mopd_three.py) routes the current domain (`math -> code -> logic`), generates `32 x 4 = 128` online rollouts (`src/training/rollout_v3.py`), passes student token IDs verbatim to the frozen domain teacher (`src/teachers/opd_contract.py`), computes chunked Top-16 candidate advantages + last-3 L2-normalized hidden MSE (`src/losses/latent_opd.py`), accumulates gradients across `PACK_TOKENS=24576` microbatches, and executes one full-parameter AdamW update.
3. **Artifacts & checkpoints**: Runtime logs (`metrics.jsonl`, `phase_metrics.jsonl`) and sealed checkpoints (`checkpoint-N/student/`, `engine.pt`, `checkpoint_manifest.json`) are written under `runs/` (git-ignored).
4. **Evaluation**: [`scripts/evaluate_latent_mopd_three_dev.py`](../scripts/evaluate_latent_mopd_three_dev.py) scores math (`Math-Verify`) and logic (`reasoning-gym`) directly and exports `code_dev.candidates.jsonl` for Docker-sandboxed execution via [`scripts/score_code_local_v3.py`](../scripts/score_code_local_v3.py).
