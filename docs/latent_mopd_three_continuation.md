# Sealed Checkpoints, Resume & Derived Continuation

Each newly sealed checkpoint (`checkpoint-<N>/`) preserves complete training and standalone inference state:

- `student/`: Self-contained Hugging Face model directory (weights, config and effective generation config with `use_cache=True`, plus student tokenizer and chat template). For historical checkpoints exported without bundled tokenizer files, load the tokenizer from pinned `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`) and pass `use_cache=True` explicitly to `generate()`.
- `engine.pt`: AdamW first/second moments, step counter, parameter groups, and Python/NumPy/Torch/CUDA RNG states.
- `run_identity.json` & `checkpoint_manifest.json`: Hard/soft run identity and canonical SHA-256 digests of every file in the checkpoint.

## Same-Identity Resume & Source Hash Guard

Keep the same `--output-root`, `--manifest`, and hyperparameters, and add `--resume`:

```bash
python -m src.training.latent_mopd_three latent \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --output-root runs/formal \
  --resume
```

The trainer verifies every file digest before deserializing `engine.pt` and automatically falls back to the highest valid checkpoint if the latest one is incomplete. Resume granularity is the **last sealed optimizer step** (interrupting mid-rollout restarts generation cleanly from that sealed step rather than resuming individual rollout microbatches). During `--resume`, `prepare_output()` stages replacement logs before archiving and atomically replaces live logs, verifying contiguous `metrics.jsonl` history `1..resume_step` for three-teacher runs (continuing to fail on corruption within `1..resume_step`, while legacy `opd_v3` uses an explicit monotonic contract) and safely archiving any future steps or truncated trailing log lines strictly after `resume_step` alongside post-rewind `phase_metrics.jsonl` entries (each run attempt also tags `phase_metrics.jsonl` events with an `attempt_id`). Because `hard` identity hashes tracked trainer source files, pinned package versions, and resolved paths (external `--assets-dir` tokenizers outside the repo are hashed relative to their configured `tokenizer_path`), resuming an older training state requires the matching source revision, environment, and path layout (standalone inference only needs `checkpoint-<N>/student/`). Note that `stage_weights()` reuses verified local weight bytes but currently still queries Hugging Face model metadata online on startup and segment re-entry.

## Derived Budget Continuation (e.g. Step 62 -> 80)

To extend a completed run without modifying or overwriting the parent checkpoint:

```bash
# 1. Dry-run schedule check on CPU (verifies prefix preservation and unused pool rows)
python -m scripts.continue_latent_mopd_three \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --target-step 80 --plan-only

# 2. Launch derived continuation on GPU (pin Step 70 so rolling cleanup keeps 70, 75, and 80)
python -m scripts.continue_latent_mopd_three \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --parent-checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-root runs/extended80 \
  --target-step 80 --checkpoint-every 5 --keep-checkpoints 2 --pin-steps 70
```

- **Stopping directly at Step 70**: Pass `--target-step 80 --stop-at-step 70` if you only need Step 70 for evaluation without running Steps 71–80.
- **Pin & rolling retention semantics**: Rolling cleanup keeps the latest `--keep-checkpoints` sealed checkpoints **plus** all steps listed in `--pin-steps` (pinned steps also force a save even if not on a `--checkpoint-every` multiple). Neither `--keep-checkpoints` nor `--pin-steps` enters `hard` identity; when resuming a segmented continuation (e.g., `62 -> 70` then `70 -> 80`), re-pass `--pin-steps 70` so Step 70 remains protected. If a requested pin step is already `<= completed` after resolving the latest valid checkpoint, the script verifies that `checkpoint-<step>` exists and passes manifest verification before continuing (rejecting retroactive pins for already-pruned steps); if corruption forces fallback to an earlier step, future pins beyond the fallback step are archived and regenerated cleanly during re-run.
- **Disk budget note**: Normal saving holds up to `keep_checkpoints + len(active_pinned) + 1` (the in-progress temporary directory before pruning) full checkpoints containing FP32 student weights and AdamW state; resume archives and other run directories require separate space.
- **Path & lineage prerequisites**: `scripts/continue_latent_mopd_three.py` verifies the sealed `schedule.jsonl` manifest digest, validates the contiguous `1..parent_step` prefix of parent history (so pinned historical checkpoints such as `checkpoint-70` inside a completed `62 -> 80` run can be used as `--parent-checkpoint`, copying only `1..parent_step` telemetry into the child run), binds the parent checkpoint manifest hash and extended schedule hash into the child's hard identity, and allows changing the **child** output directory and target step while still requiring the **parent** `data_manifest` path, parent `tokenizer_path`, and parent `hard` identity to match. Portable cross-machine run identity is tracked as a future engineering follow-up (P1).
- Derived runs use the parent's prompts-per-step setting and verify the executed prefix against the approved pools. If an archive step raises an error during resume, the trainer restores any logs and checkpoints it has already moved or replaced.
