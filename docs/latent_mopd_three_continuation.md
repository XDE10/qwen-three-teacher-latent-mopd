# Sealed Checkpoints, Resume & Derived Continuation

Each sealed checkpoint (`checkpoint-<N>/`) preserves complete training state:

- `student/`: Standard Hugging Face model weights and config (ready for standalone inference/deployment).
- `engine.pt`: AdamW first/second moments, step counter, parameter groups, and Python/NumPy/Torch/CUDA RNG states.
- `run_identity.json` & `checkpoint_manifest.json`: Hard/soft run identity and canonical SHA-256 digests of every file in the checkpoint.

## Same-Identity Resume

Keep the same `--output-root`, `--manifest`, and hyperparameters, and add `--resume`:

```bash
python -m src.training.latent_mopd_three latent \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --output-root runs/formal \
  --resume
```

The trainer verifies every file digest before deserializing `engine.pt` and automatically falls back to the highest valid checkpoint if the latest one is incomplete.

## Derived Budget Continuation (e.g. Step 62 -> 80)

To extend a completed run without modifying or overwriting the parent checkpoint:

```bash
# 1. Dry-run schedule check on CPU (verifies prefix preservation and unused pool rows)
python -m scripts.continue_latent_mopd_three \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --target-step 80 --plan-only

# 2. Launch derived continuation on GPU
python -m scripts.continue_latent_mopd_three \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --parent-checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-root runs/extended80 \
  --target-step 80 --checkpoint-every 5
```

`scripts/continue_latent_mopd_three.py` binds the parent checkpoint manifest hash and extended schedule hash into the child's hard identity, appends unused prompts from the same approved pool, and preserves optimizer/RNG continuity with zero reset.
