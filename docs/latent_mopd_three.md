# From Public Sources to Single-GPU Three-Teacher Training

This guide covers end-to-end training with the pinned 1.5B student and Math/Code/Logic teachers on **one BF16-capable CUDA GPU**. The full 16K run was verified on a single 96 GB GPU; smaller GPUs can reduce `--rollout-batch` or `--max-new-tokens`.

## 1. Set Up the CUDA Environment

```bash
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
```

Or manually:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/cuda.txt
python -m pip install --no-deps -e .
```

## 2. Audit Tokenizers & Prepare Pinned Training Data

Ensure `curl` and network access to Hugging Face and GitHub Releases are available.

### Option A: One-Command Preparation

```bash
python scripts/quickstart.py --mode prepare
```

### Option B: Strict Two-Step Review & Approval

```bash
python -m src.training.latent_mopd_three audit
python -m scripts.restore_official_benchmarks
python -m scripts.prepare_latent_mopd_three build

# Inspect runs/latent_mopd_three/candidate/candidate_manifest.json, then approve:
CAND_SHA=$(sha256sum runs/latent_mopd_three/candidate/candidate_manifest.json | awk '{print $1}')
python -m scripts.prepare_latent_mopd_three approve \
  --candidate-sha256 "$CAND_SHA" --approver "<your-name>" --note "Reviewed candidate manifest"
```

The finalized release lives at `runs/latent_mopd_three/release/manifest.json` (5,952 deduplicated prompts per domain).

## 3. Smoke Run, Formal 62-Step Training & Resume

All pinned model weights download and verify automatically from Hugging Face (no private mirror required).

```bash
# 6-step GPU smoke test (covers pure latent steps 1-3 + mixed steps 4-6)
python scripts/quickstart.py --mode smoke

# Formal 62-step run (32 prompts x 4 responses, max 16,384 new tokens, lr=1e-5)
python scripts/quickstart.py --mode train
```

Direct CLI invocation with custom options:

```bash
python -m src.training.latent_mopd_three latent \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --output-root runs/formal \
  --checkpoint-every 10 --keep-checkpoints 2
```

To run in segments, add `--stop-at-step N`, then re-run the same command without `--stop-at-step` and with `--resume`. To extend beyond the original budget into a new derived directory, see [latent_mopd_three_continuation.md](latent_mopd_three_continuation.md).

## 4. Inspect Telemetry & Evaluate

- `metrics.jsonl`: One JSON line per completed AdamW step (step duration, truncation counts, gradient norm, peak VRAM).
- `phase_metrics.jsonl`: Fine-grained per-phase timestamps (rollout microbatches, scoring, backward, optimizer, checkpointing).
- Proceed to [latent_mopd_three_final_evaluation.md](latent_mopd_three_final_evaluation.md) to evaluate checkpoints.
