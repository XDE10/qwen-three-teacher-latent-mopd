"""CPU regression tests for Round 9 hardening fixes (reproducibility, integrity, resume, continuation, JSONL)."""

import copy
import hashlib
import json
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Fix 1: Pinned source cache isolation, SHA-256 verification & transfer timeouts
# ---------------------------------------------------------------------------


def test_prepare_source_sha256_covers_all_pinned_files():
    from scripts import prepare_latent_mopd_three as prep

    expected_keys = {
        ('dapo', 'data/dapo-math-17k.parquet'),
        *[('ocr', f'split_0/train-{i:05d}-of-00030.parquet') for i in range(3)],
        ('aime24', 'test-00000-of-00001.parquet'),
        ('aime25', 'test.jsonl'),
        ('minerva', 'test.jsonl'),
        *[('lcb', f'test{n}.jsonl') for n in ('', 2, 3, 4, 5, 6)],
    }
    assert set(prep.SOURCE_SHA256) == expected_keys
    for digest_hex in prep.SOURCE_SHA256.values():
        assert len(digest_hex) == 64 and all(c in '0123456789abcdef' for c in digest_hex)


def test_prepare_fetch_ignores_stale_flat_cache_verifies_digest_and_sets_timeouts(tmp_path, monkeypatch):
    from scripts import prepare_latent_mopd_three as prep

    payload = b'{"problem": "verified upstream bytes"}\n'
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Stale flat file with old legacy name in root must NEVER be reused silently
    stale_flat = tmp_path / 'aime25-test.jsonl'
    stale_flat.write_bytes(b'stale unverified content\n')

    seen_cmds = []

    def fake_run(cmd, check=False):
        seen_cmds.append(list(cmd))
        out_idx = cmd.index('-o') + 1
        Path(cmd[out_idx]).write_bytes(payload)

    monkeypatch.setattr(prep.subprocess, 'run', fake_run)

    path, meta = prep.fetch(tmp_path, 'aime25', 'test.jsonl', expected_sha256=expected_sha)
    assert path != stale_flat
    assert path.read_bytes() == payload
    assert meta['sha256'] == expected_sha
    assert len(seen_cmds) == 1
    assert '--connect-timeout' in seen_cmds[0]
    assert '--max-time' in seen_cmds[0]
    assert '--speed-limit' in seen_cmds[0]
    assert '--speed-time' in seen_cmds[0]

    # Second call reuses verified scoped cache without re-downloading
    path2, meta2 = prep.fetch(tmp_path, 'aime25', 'test.jsonl', expected_sha256=expected_sha)
    assert path2 == path and meta2 == meta and len(seen_cmds) == 1

    # Tampering with scoped cache file must raise ValueError instead of sealing tampered bytes
    path.write_bytes(b'tampered cache bytes\n')
    with pytest.raises(ValueError, match='Cached source.*SHA-256 mismatch'):
        prep.fetch(tmp_path, 'aime25', 'test.jsonl', expected_sha256=expected_sha)

    # Tampered/corrupt mirror download must raise ValueError and leave no target or .part residue
    path.unlink()

    def fake_corrupt_download(cmd, check=False):
        out_idx = cmd.index('-o') + 1
        Path(cmd[out_idx]).write_bytes(b'bad mirror bytes\n')

    monkeypatch.setattr(prep.subprocess, 'run', fake_corrupt_download)
    with pytest.raises(ValueError, match='Downloaded source.*SHA-256 mismatch'):
        prep.fetch(tmp_path, 'aime25', 'test.jsonl', expected_sha256=expected_sha)
    assert not path.exists()
    assert not list(path.parent.glob('*.part'))


# ---------------------------------------------------------------------------
# Fix 2: Official EvalPlus SHA-256 enforcement & code_dev dataset/registry fingerprint
# ---------------------------------------------------------------------------


def test_official_evalplus_tampered_file_rejected_by_both_entrypoints(tmp_path, monkeypatch):
    from scripts import evaluate_evalplus_v2, score_code_local_v3 as scorer

    fake_root = tmp_path / 'repo'
    official_mbpp = fake_root / 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl'
    official_mbpp.parent.mkdir(parents=True)
    # Valid JSONL with identical task_id structure, but wrong SHA-256 (tampered tests)
    official_mbpp.write_text('{"task_id": "Mbpp/1", "prompt": "tampered"}\n', encoding='utf-8')

    preds = tmp_path / 'mbppplus.candidates.jsonl'
    preds.write_text('{"task_id": "Mbpp/1", "text": "```python\\ndef f(): return 1\\n```"}\n', encoding='utf-8')

    # 1. Direct scripts/evaluate_evalplus_v2 entrypoint must fail BEFORE creating outputs
    monkeypatch.chdir(fake_root)
    out_dir = tmp_path / 'evalplus_out'
    with pytest.raises(ValueError, match='restore_official_benchmarks'):
        evaluate_evalplus_v2.main([
            '--dataset', 'mbpp',
            '--predictions', str(preds),
            '--output-dir', str(out_dir),
            '--image-id', 'sha256:' + 'b' * 64,
        ])
    assert not out_dir.exists()

    # 2. Outer scripts/score_code_local_v3 entrypoint must reject tampered file, exit 1, and preserve old scores
    monkeypatch.setattr(scorer, 'ROOT', fake_root)
    monkeypatch.setattr(scorer, 'docker_ready', lambda _images: '27.0-fake')
    cand_dir = tmp_path / 'cands'
    cand_dir.mkdir()
    (cand_dir / 'mbppplus.candidates.jsonl').write_text(preds.read_text(encoding='utf-8'), encoding='utf-8')
    scores_root = tmp_path / 'scores'
    existing_dir = scores_root / 'local' / 'cands'
    existing_dir.mkdir(parents=True)
    existing_payload = {'suites': {'mbppplus': {'status': 'executed', 'pass_at_1_base': 0.7}}}
    scores_file = existing_dir / 'scores.json'
    scores_file.write_text(json.dumps(existing_payload), encoding='utf-8')
    before_bytes = scores_file.read_bytes()

    rc = scorer.main([
        str(cand_dir), '--suites', 'mbppplus',
        '--evalplus-image', 'sha256:' + 'b' * 64,
        '--scores-root', str(scores_root),
    ])
    assert rc == 1
    assert scores_file.read_bytes() == before_bytes


def test_code_dev_reuse_invalidated_when_dataset_or_registry_changes(tmp_path, monkeypatch):
    from scripts import score_code_local_v3 as scorer

    fake_root = tmp_path / 'repo'
    code_dev = fake_root / scorer.CODE_DEV
    code_dev.parent.mkdir(parents=True)
    code_dev.write_text('{"sample_id": "c1", "interface": "function"}\n', encoding='utf-8')
    registry = fake_root / scorer.REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text('{"c1": {"type": "exact", "status": "reviewed", "protocol_version": "review-v3"}}\n', encoding='utf-8')
    worker = fake_root / 'scripts/code_eval_worker_v3.py'
    worker.parent.mkdir(parents=True)
    worker.write_text('# synthetic worker v3\n', encoding='utf-8')
    monkeypatch.setattr(scorer, 'ROOT', fake_root)
    monkeypatch.setattr(scorer, 'docker_ready', lambda _images: '27.0-fake')

    calls = []

    def fake_code_dev(candidates, out, image):
        calls.append(True)
        out.mkdir()
        (out / 'student.json').write_text('{}', encoding='utf-8')
        return {'status': 'scored', 'tasks': 1, 'passed': 1, 'pass_rate': 1.0, 'image_id': image}

    monkeypatch.setattr(scorer, 'score_code_dev', fake_code_dev)
    cand_dir = tmp_path / 'model_x'
    cand_dir.mkdir()
    (cand_dir / 'code_dev.candidates.jsonl').write_text('{"sample_id": "c1", "text": "pass"}\n', encoding='utf-8')
    scores_root = tmp_path / 'scores'
    img = 'sha256:' + 'a' * 64

    # Initial score records dataset_sha256 and registry_sha256
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', str(scores_root)]) == 0
    assert len(calls) == 1
    saved = json.loads((scores_root / 'local' / 'model_x' / 'scores.json').read_text(encoding='utf-8'))
    assert saved['suites']['code_dev']['dataset_sha256'] == scorer.file_sha256(code_dev)
    assert saved['suites']['code_dev']['registry_sha256'] == scorer.file_sha256(registry)

    # Exact repeat reuses
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', str(scores_root)]) == 0
    assert len(calls) == 1

    # Mutating code_dev problem file invalidates reuse without --force
    orig_code_dev = code_dev.read_text(encoding='utf-8')
    code_dev.write_text('{"sample_id": "c1", "interface": "function", "edited": true}\n', encoding='utf-8')
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', str(scores_root)]) == 1
    assert len(calls) == 1
    code_dev.write_text(orig_code_dev, encoding='utf-8')

    # Mutating reviewed_comparators.json invalidates reuse without --force
    registry.write_text('{"c1": {"type": "float", "status": "reviewed", "protocol_version": "review-v3"}}\n', encoding='utf-8')
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', str(scores_root)]) == 1
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Fix 3: Truncated trailing metrics.jsonl & phase_metrics.jsonl rewind on resume
# ---------------------------------------------------------------------------


def test_prepare_output_archives_truncated_post_checkpoint_logs_and_rejects_prefix_corruption(tmp_path):
    from src.training.latent_progress import RunProgress
    from src.training.runtime_v3 import VERSION, prepare_output

    identity = {'schema': VERSION, 'hard': {'config': {'seed': 42}, 'variant': 'latent'}, 'soft': {}}
    prepare_output(tmp_path, identity)

    # Valid steps 1..2 + truncated step 3 tail in metrics.jsonl
    (tmp_path / 'metrics.jsonl').write_text(
        '{"step": 1, "loss": 1.0}\n{"step": 2, "loss": 0.9}\n{"step": 3, "loss":',
        encoding='utf-8',
    )
    # phase_metrics.jsonl has steps 1, 2, plus in-flight step 3 and a truncated line
    (tmp_path / 'phase_metrics.jsonl').write_text(
        '{"step": 1, "phase": "optimizer_done"}\n'
        '{"step": 2, "phase": "checkpoint_saved"}\n'
        '{"step": 3, "phase": "rollout_start"}\n'
        '{"step": 3, "phase":',
        encoding='utf-8',
    )

    # Policy 'reject' must block rewinding truncated/future telemetry
    with pytest.raises(ValueError, match='archive_future_v2'):
        prepare_output(tmp_path, identity, resume_step=2, policy='reject')

    # Policy 'archive_future_v2' must isolate post-checkpoint tail and restore clean 1..2 logs
    prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2')
    archives = list(tmp_path.glob('resume_archive_*'))
    assert len(archives) == 1
    assert sorted(p.name for p in archives[0].iterdir()) == [
        'metrics.jsonl', 'phase_metrics.jsonl', 'phase_metrics_rewind.json',
    ]
    rewind_meta = json.loads((archives[0] / 'phase_metrics_rewind.json').read_text(encoding='utf-8'))
    assert rewind_meta['skipped_future'] == 1 and rewind_meta['skipped_corrupt'] == 1
    assert '{"step": 3, "loss":' in (archives[0] / 'metrics.jsonl').read_text(encoding='utf-8')
    assert [json.loads(l)['step'] for l in (tmp_path / 'metrics.jsonl').open(encoding='utf-8')] == [1, 2]
    assert [json.loads(l)['step'] for l in (tmp_path / 'phase_metrics.jsonl').open(encoding='utf-8')] == [1, 2]

    # RunProgress tags events with distinct attempt_id per run attempt
    p1 = RunProgress(tmp_path, identity, 'cpu')
    p2 = RunProgress(tmp_path, identity, 'cpu')
    assert p1.attempt_id and p2.attempt_id and p1.attempt_id != p2.attempt_id
    p1.event(3, 'logic', 'rollout_start')
    last_event = json.loads((tmp_path / 'phase_metrics.jsonl').read_text(encoding='utf-8').splitlines()[-1])
    assert last_event['attempt_id'] == p1.attempt_id

    # Corruption strictly WITHIN 1..resume_step must still raise ValueError
    (tmp_path / 'metrics.jsonl').write_text('{"step": 1}\n{"step": 2, "loss":', encoding='utf-8')
    with pytest.raises(ValueError, match='Corrupted metrics.jsonl'):
        prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2')

    # Missing step gap inside 1..resume_step must still raise ValueError
    (tmp_path / 'metrics.jsonl').write_text('{"step": 1}\n{"step": 3}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Non-contiguous metrics.jsonl'):
        prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2')


# ---------------------------------------------------------------------------
# Fix 4: Pinned historical parent checkpoint continuation & schedule.jsonl SHA guard
# ---------------------------------------------------------------------------


def test_continuation_accepts_pinned_historical_parent_prefix_and_verifies_schedule_sha(tmp_path):
    from scripts import continue_latent_mopd_three as ext
    from tests.test_latent_three_continuation import synthetic_release

    release_dir = tmp_path / 'release'
    release_dir.mkdir()
    manifest = synthetic_release(release_dir)
    plan80 = ext.make_plan(manifest, target=80)

    # Parent ran 1..80 (plus a truncated line at 81), and we want to continue from pinned checkpoint-70
    parent_dir = tmp_path / 'parent_run'
    parent_dir.mkdir()
    metrics_lines = [
        json.dumps({
            'step': row['step'],
            'domain': row['domain'],
            'sample_ids': row['sample_ids'],
            'optimizer_updates': 1,
        })
        for row in plan80
    ]
    metrics_lines.append('{"step": 81, "domain":')
    (parent_dir / 'metrics.jsonl').write_text('\n'.join(metrics_lines) + '\n', encoding='utf-8')
    (parent_dir / 'phase_metrics.jsonl').write_text(
        '{"step": 69, "phase": "optimizer_done"}\n'
        '{"step": 70, "phase": "checkpoint_saved"}\n'
        '{"step": 71, "phase": "rollout_start"}\n'
        '{"step": 80, "phase": "checkpoint_saved"}\n',
        encoding='utf-8',
    )

    prefix = ext.validate_parent_history_prefix(parent_dir / 'metrics.jsonl', plan80, parent_step=70)
    assert [r['step'] for r in prefix] == list(range(1, 71))

    child_dir = tmp_path / 'child_run'
    child_dir.mkdir()
    ext.copy_parent_telemetry_prefix(parent_dir, child_dir, prefix, parent_step=70)
    assert [r['step'] for r in ext.read_rows(child_dir / 'metrics.jsonl')] == list(range(1, 71))
    assert [r['step'] for r in ext.read_rows(child_dir / 'phase_metrics.jsonl')] == [69, 70]

    # Corruption inside 1..70 must still fail
    bad_metrics = tmp_path / 'bad_metrics.jsonl'
    bad_lines = list(metrics_lines)
    bad_lines[69] = '{"step": 70, "domain": "wrong", "sample_ids": [], "optimizer_updates": 1}'
    bad_metrics.write_text('\n'.join(bad_lines) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='differs from the approved schedule'):
        ext.validate_parent_history_prefix(bad_metrics, plan80, parent_step=70)

    # Tampering with schedule.jsonl bytes must fail manifest SHA check inside make_plan()
    sched = release_dir / 'schedule.jsonl'
    sched.write_text(sched.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Schedule digest mismatch'):
        ext.make_plan(manifest, target=80)


# ---------------------------------------------------------------------------
# Fix 5: Quickstart --mode prepare honors custom --manifest path
# ---------------------------------------------------------------------------


def test_quickstart_prepare_passes_custom_manifest_output_and_rejects_bad_filename(tmp_path, monkeypatch):
    from scripts import quickstart

    commands = []
    monkeypatch.setattr(quickstart, 'probe_python_version', lambda _exe: (3, 12, 4))
    monkeypatch.setattr(quickstart, 'missing_modules', lambda _exe, _mods: [])
    monkeypatch.setattr(quickstart, 'run_cmd', lambda cmd, **kw: commands.append(cmd))

    custom_manifest = tmp_path / 'my_release' / 'manifest.json'
    rc = quickstart.main(['--mode', 'prepare', '--use-current-python', '--manifest', str(custom_manifest)])
    assert rc == 0
    prep_cmd = commands[-1]
    assert prep_cmd[2:4] == ['scripts.prepare_latent_mopd_three', 'auto']
    assert '--output' in prep_cmd and prep_cmd[prep_cmd.index('--output') + 1] == str(custom_manifest.parent)
    assert '--candidate' in prep_cmd and prep_cmd[prep_cmd.index('--candidate') + 1] == str(tmp_path / 'my_release_candidate')

    # Reject non-manifest.json target before running any command
    commands.clear()
    with pytest.raises(SystemExit, match="end with 'manifest.json'"):
        quickstart.main(['--mode', 'prepare', '--use-current-python', '--manifest', str(tmp_path / 'custom.json')])
    assert not commands


# ---------------------------------------------------------------------------
# Fix 6: Physical JSONL line reading preserves U+2028 / U+2029 inside JSON strings
# ---------------------------------------------------------------------------


def test_jsonl_readers_handle_unicode_line_separators_u2028_u2029(tmp_path, monkeypatch):
    from scripts import evaluate_evalplus_v2
    from src.evaluation import benchmark_inputs, eval_v3

    tricky_text = 'line1\u2028line2\u2029```python\ndef add(a, b):\n    return a + b\n```'
    raw_line = json.dumps({'sample_id': 'u1', 'problem': tricky_text}, ensure_ascii=False) + '\n'
    # Sanity check: str.splitlines() WOULD break this valid JSONL line
    assert len(raw_line.splitlines()) == 3

    # 1. eval_v3.suite_rows reads physical lines without splitting U+2028/U+2029
    dev_file = tmp_path / 'project2_code_dev.jsonl'
    dev_file.write_text(raw_line, encoding='utf-8')
    _, _, rows = eval_v3.suite_rows('code_dev', tmp_path / 'manifest.json')
    assert len(rows) == 1 and rows[0]['problem'] == tricky_text

    # 2. evaluate_evalplus_v2 reads predictions & tasks with U+2028/U+2029 cleanly
    fake_root = tmp_path / 'repo'
    official_mbpp = fake_root / 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl'
    official_mbpp.parent.mkdir(parents=True)
    official_mbpp.write_text(
        json.dumps({'task_id': 'Mbpp/1', 'prompt': 'desc\u2028part2'}, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    preds = tmp_path / 'preds.jsonl'
    preds.write_text(
        json.dumps({'task_id': 'Mbpp/1', 'text': tricky_text}, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    patched = copy.deepcopy(benchmark_inputs.OFFICIAL_CODE)
    patched['mbppplus']['sha256'] = hashlib.sha256(official_mbpp.read_bytes()).hexdigest()
    monkeypatch.setattr(benchmark_inputs, 'OFFICIAL_CODE', patched)
    monkeypatch.chdir(fake_root)

    out_dir = tmp_path / 'evalplus_u2028'
    evaluate_evalplus_v2.main([
        '--dataset', 'mbpp',
        '--predictions', str(preds),
        '--output-dir', str(out_dir),
        '--image-id', 'sha256:' + 'c' * 64,
    ])
    samples = benchmark_inputs.read_jsonl(out_dir / 'samples.jsonl')
    assert len(samples) == 1 and samples[0]['task_id'] == 'Mbpp/1'
    assert 'def add(a, b):' in samples[0]['solution']
