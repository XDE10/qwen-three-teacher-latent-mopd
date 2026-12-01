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

The trainer verifies every file digest before reading `engine.pt` with `weights_only=True`. It checks RNG state before selecting a checkpoint, skips invalid candidates in descending step order, and fails without archiving if none can resume. Resume granularity is the **last sealed optimizer step**. An interruption mid-rollout restarts generation from that step. During `--resume`, `prepare_output()` verifies a contiguous `metrics.jsonl` prefix `1..resume_step` for three-teacher runs (legacy `opd_v3` uses a monotonic contract). It stages replacement logs and archives future checkpoints, truncated trailing log lines, and phase events beyond the selected step. The hard identity checks the training recipe, pinned packages, resolved paths, and source digests. External `--assets-dir` tokenizers are hashed relative to the configured `tokenizer_path`. Exact source fingerprints for the reviewed checkpoint-format transition are accepted. Standalone inference only needs `checkpoint-<N>/student/`. `stage_weights()` reuses verified local weights and still queries Hugging Face model metadata on startup and segment re-entry.

## Migrate a trusted legacy checkpoint

Checkpoints saved before the new engine schema stored the NumPy RNG array in its legacy representation. Run the migration on CPU with the project's pinned dependencies:

```bash
python -m scripts.migrate_checkpoint_engine \
  runs/formal/latent_mopd_three_latent/checkpoint-62 \
  runs/migrated/checkpoint-62 --trust-legacy-source
```

The command verifies the source seal, loads with `weights_only=True` and a scoped NumPy allowlist, and publishes a verified copy at a new path with the same `checkpoint-<N>` name. The source stays intact. The copy retains student files, optimizer values, RNG values, and run identity. Engine serialization changes, so the new manifest digest identifies the migrated copy.

For same-budget resume, keep a backup of the original checkpoint and place the migrated copy at its original `checkpoint-<N>` path within the existing run alongside its metrics. For a new derived run, point `--parent-checkpoint` at the migrated copy with the original parent metrics available in its run directory. For an existing derived run, use the same parent and seal recorded when it was created. Other recipe, path, package, and lineage mismatches still fail the usual checks.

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
