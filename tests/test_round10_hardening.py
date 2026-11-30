"""CPU regression tests for Round 10 hardening fixes (A1-A6 and B1-B3)."""

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# A1: Metrics resume contracts (opd_v3 monotonic vs latent contiguous, resume_step=0)
# ---------------------------------------------------------------------------


def test_a1_opd_monotonic_contract_survives_sealed_before_log_and_second_interrupt(tmp_path):
    from src.training.runtime_v3 import VERSION, prepare_output

    identity = {'schema': VERSION, 'hard': {'config': {'seed': 42}, 'variant': 'opd'}, 'soft': {}}
    prepare_output(tmp_path, identity)

    # Legacy opd_v3 seals checkpoint-60 before flushing step 60 metrics -> log ends at 59
    (tmp_path / 'metrics.jsonl').write_text(
        ''.join(json.dumps({'step': s, 'loss': 1.0}) + '\n' for s in range(1, 60)),
        encoding='utf-8',
    )
    # Contiguous contract rejects missing step 60, whereas monotonic contract allows it without fabricating step 60
    with pytest.raises(ValueError, match='Incomplete metrics.jsonl'):
        prepare_output(tmp_path, identity, resume_step=60, policy='archive_future_v2', metrics_contract='contiguous')

    prepare_output(tmp_path, identity, resume_step=60, policy='archive_future_v2', metrics_contract='monotonic')
    steps_after_r1 = [json.loads(l)['step'] for l in (tmp_path / 'metrics.jsonl').open(encoding='utf-8')]
    assert steps_after_r1 == list(range(1, 60))

    # Run step 61 (logs step 61), then interrupt during step 62 leaving a truncated line
    with (tmp_path / 'metrics.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'step': 61, 'loss': 0.8}) + '\n{"step": 62, "loss":')

    # Second resume at step 61 under monotonic contract must succeed and isolate truncated step 62
    prepare_output(tmp_path, identity, resume_step=61, policy='archive_future_v2', metrics_contract='monotonic')
    steps_after_r2 = [json.loads(l)['step'] for l in (tmp_path / 'metrics.jsonl').open(encoding='utf-8')]
    assert steps_after_r2 == [*range(1, 60), 61]

    # Duplicate/out-of-order steps still rejected under monotonic contract
    (tmp_path / 'metrics.jsonl').write_text('{"step": 1}\n{"step": 2}\n{"step": 2}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Non-monotonic'):
        prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2', metrics_contract='monotonic')


def test_a1_contiguous_rejects_missing_or_empty_log_and_handles_resume_step_zero(tmp_path):
    from src.training.runtime_v3 import VERSION, prepare_output

    identity = {'schema': VERSION, 'hard': {'config': {'seed': 42}, 'variant': 'latent'}, 'soft': {}}
    prepare_output(tmp_path, identity)

    # Missing or empty metrics.jsonl with resume_step > 0 must fail under contiguous contract
    with pytest.raises(ValueError, match='Missing metrics.jsonl'):
        prepare_output(tmp_path, identity, resume_step=5, policy='archive_future_v2', metrics_contract='contiguous')

    (tmp_path / 'metrics.jsonl').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='Empty metrics.jsonl'):
        prepare_output(tmp_path, identity, resume_step=5, policy='archive_future_v2', metrics_contract='contiguous')

    # resume_step=0 allows empty log, and archives any stray line after step 0
    prepare_output(tmp_path, identity, resume_step=0, policy='archive_future_v2', metrics_contract='contiguous')
    (tmp_path / 'metrics.jsonl').write_text('{"step": 1, "loss": 1.0}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='archive_future_v2'):
        prepare_output(tmp_path, identity, resume_step=0, policy='reject', metrics_contract='contiguous')
    prepare_output(tmp_path, identity, resume_step=0, policy='archive_future_v2', metrics_contract='contiguous')
    assert (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8') == ''


# ---------------------------------------------------------------------------
# A2: Safe archive-replace order (never loses live log) & full phase_metrics scan
# ---------------------------------------------------------------------------


def test_a2_replace_failure_preserves_live_log_and_mid_corrupt_phase_keeps_later_valid(tmp_path, monkeypatch):
    from src.training import runtime_v3

    identity = {'schema': runtime_v3.VERSION, 'hard': {'config': {'seed': 42}, 'variant': 'latent'}, 'soft': {}}
    runtime_v3.prepare_output(tmp_path, identity)
    orig_metrics = '{"step": 1}\n{"step": 2}\n{"step": 3, "loss":'
    (tmp_path / 'metrics.jsonl').write_text(orig_metrics, encoding='utf-8')
    # step 1 -> corrupt line -> valid step 2 -> future step 3
    (tmp_path / 'phase_metrics.jsonl').write_text(
        '{"step": 1, "phase": "a"}\n'
        '{"step": 1, "corrupt":\n'
        '{"step": 2, "phase": "b"}\n'
        '{"step": 3, "phase": "c"}\n',
        encoding='utf-8',
    )

    # Fault injection: os.replace raises PermissionError -> live metrics.jsonl must remain untouched, no .tmp residue
    real_replace = runtime_v3.os.replace

    def fail_replace(src, dst):
        if Path(dst) == tmp_path / 'metrics.jsonl':
            raise PermissionError('metrics locked')
        return real_replace(src, dst)

    monkeypatch.setattr(runtime_v3.os, 'replace', fail_replace)
    with pytest.raises(PermissionError, match='metrics locked'):
        runtime_v3.prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2')
    monkeypatch.setattr(runtime_v3.os, 'replace', real_replace)
    assert (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8') == orig_metrics
    assert not list(tmp_path.glob('*.tmp'))

    # Normal run preserves BOTH step 1 and step 2 in phase_metrics.jsonl despite mid-file corrupt line
    runtime_v3.prepare_output(tmp_path, identity, resume_step=2, policy='archive_future_v2')
    kept_phase = [json.loads(l) for l in (tmp_path / 'phase_metrics.jsonl').open(encoding='utf-8')]
    assert [(r['step'], r['phase']) for r in kept_phase] == [(1, 'a'), (2, 'b')]


# ---------------------------------------------------------------------------
# A3: Derived continuation validates existing child BEFORE any write & atomic prefix copy
# ---------------------------------------------------------------------------


def test_a3_continuation_main_rejects_mismatched_target_without_mutating_existing_schedule(tmp_path, monkeypatch):
    from scripts import continue_latent_mopd_three as ext
    from src.training import latent_mopd_three as trainer
    from src.training.runtime_v3 import VERSION
    from tests.test_latent_three_continuation import synthetic_release

    release_dir = tmp_path / 'release'
    release_dir.mkdir()
    manifest = synthetic_release(release_dir)
    plan80 = ext.make_plan(manifest, target=80)

    parent_run = tmp_path / 'formal' / 'latent_mopd_three_latent'
    parent_ckpt = parent_run / 'checkpoint-62'
    parent_ckpt.mkdir(parents=True)
    (parent_run / 'metrics.jsonl').write_text(
        ''.join(
            json.dumps({
                'step': r['step'], 'domain': r['domain'], 'sample_ids': r['sample_ids'], 'optimizer_updates': 1,
            }) + '\n'
            for r in plan80[:62]
        ),
        encoding='utf-8',
    )
    tok_dir = tmp_path / 'assets' / 'tok'
    tok_dir.mkdir(parents=True)
    audit_path = tmp_path / 'assets' / 'tokenizer_audit.json'
    audit_path.write_text('{}', encoding='utf-8')

    parent_hard = {
        'config': {
            'steps': 62,
            'variant': 'latent',
            'prompts': 32,
            'responses': 4,
            'seed': 42,
            'rollout_batch': 4,
            'max_new_tokens': 16384,
            'data_manifest': str(manifest.resolve()),
            'tokenizer_path': str(tok_dir.resolve()),
            'output_dir': str(parent_run.resolve()),
        },
        'generation': {'do_sample': True},
        'source_files': {},
        'manifest_sha': 'm',
        'audit_sha': 'a',
        'prompt_contract_sha': 'p',
        'tokenizer_files': {},
        'pinned_packages': {},
    }
    parent_identity = {'schema': VERSION, 'hard': parent_hard, 'soft': {}}
    (parent_ckpt / 'run_identity.json').write_text(json.dumps(parent_identity), encoding='utf-8')

    # Pre-populate an existing 62->80 derived run directory with its valid schedule and identity
    out_root = tmp_path / 'ext_out'
    child_dir = out_root / 'latent_mopd_three_latent'
    child_dir.mkdir(parents=True)
    sched80_bytes = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in plan80).encode('utf-8')
    sched_path = child_dir / 'extension_schedule.jsonl'
    sched_path.write_bytes(sched80_bytes)
    child_hard_80 = copy.deepcopy(parent_hard)
    child_hard_80['config']['steps'] = 80
    child_hard_80['config']['output_dir'] = str(child_dir.resolve())
    child_hard_80['continuation'] = {'schema': 'explicit-chain-continuation-1', 'parent_step': 62, 'target_step': 80}
    id_path = child_dir / 'run_identity.json'
    id_path.write_text(json.dumps({'schema': VERSION, 'hard': child_hard_80, 'soft': {}}), encoding='utf-8')
    before_sched = sched_path.read_bytes()
    before_id = id_path.read_bytes()

    monkeypatch.setattr(trainer, 'tokenizer_audit', lambda _p: (object(), tok_dir, audit_path))
    monkeypatch.setattr(trainer, 'verify_checkpoint_files', lambda _p: 'seal62')
    monkeypatch.setattr(
        trainer, 'read_schedule',
        lambda _m, _tok, target, _prompts: [
            (r['domain'], [[1]], r['sample_ids']) for r in ext.make_plan(manifest, target=target)
        ],
    )
    monkeypatch.setattr(
        'src.training.runtime_v3.build_identity',
        lambda cfg, gen, _root, sources=None: {
            'schema': VERSION,
            'hard': {**parent_hard, 'config': copy.deepcopy(cfg), 'generation': copy.deepcopy(gen)},
            'soft': {},
        },
    )

    # Mis-invoking with --target-step 90 on the existing 62->80 directory must fail BEFORE touching schedule/logs
    with pytest.raises(ValueError, match='Run identity mismatch'):
        ext.main([
            '--project-root', str(tmp_path),
            '--manifest', str(manifest),
            '--parent-checkpoint', str(parent_ckpt),
            '--output-root', str(out_root),
            '--target-step', '90',
        ])
    assert sched_path.read_bytes() == before_sched
    assert id_path.read_bytes() == before_id
    assert not (child_dir / 'metrics.jsonl').exists()

    # copy_parent_telemetry_prefix must reject a truncated/corrupt pre-existing child metrics.jsonl
    corrupt_child = tmp_path / 'corrupt_child'
    corrupt_child.mkdir()
    (corrupt_child / 'metrics.jsonl').write_text('{"step": 1, "domain":', encoding='utf-8')
    prefix = ext.validate_parent_history_prefix(parent_run / 'metrics.jsonl', plan80, parent_step=62)
    with pytest.raises(ValueError, match='corrupted'):
        ext.copy_parent_telemetry_prefix(parent_run, corrupt_child, prefix, parent_step=62)


# ---------------------------------------------------------------------------
# A4: MATH-500 digest check, atomic approve/build staging & verified auto()
# ---------------------------------------------------------------------------


def test_a4_prepare_verifies_math500_stages_atomically_and_validates_existing_release(tmp_path, monkeypatch):
    from scripts import prepare_latent_mopd_three as prep

    # 1. Tampered MATH-500 must be rejected by protected_rows()
    fake_repo = tmp_path / 'repo'
    v5_dir = fake_repo / 'data/project2_release_v5_20261108/release'
    v5_dir.mkdir(parents=True)
    for dom in ('math', 'code'):
        f = v5_dir / f'project2_{dom}_dev.jsonl'
        f.write_text(json.dumps({'sample_id': f'{dom}/1', 'problem': 'p'}) + '\n', encoding='utf-8')
    (v5_dir / 'manifest.json').write_text(json.dumps({
        'files': {
            f'project2_{dom}_dev.jsonl': {'sha256': prep.sha(v5_dir / f'project2_{dom}_dev.jsonl')}
            for dom in ('math', 'code')
        }
    }), encoding='utf-8')
    math500 = fake_repo / 'data/math/math500_test.jsonl'
    math500.parent.mkdir(parents=True)
    math500.write_text('{"sample_id": "m1", "problem": "tampered"}\n', encoding='utf-8')
    monkeypatch.chdir(fake_repo)
    with pytest.raises(ValueError, match='MATH-500 benchmark digest mismatch'):
        prep.protected_rows({})

    # 2. approve() atomic staging: failure mid-copy must leave no partial target dir or .staging-* residue
    cand = tmp_path / 'candidate'
    cand.mkdir()
    for dom in prep.DOMAINS:
        (cand / f'{dom}_train.jsonl').write_text(
            json.dumps({'sample_id': f'{dom}/1', 'training_approved': False}) + '\n', encoding='utf-8'
        )
    for extra in ('logic_dev.jsonl', 'logic_test.jsonl', 'schedule.jsonl'):
        (cand / extra).write_text('{}\n', encoding='utf-8')
    (cand / 'protected_ids.json').write_text('{"sample_ids": []}', encoding='utf-8')
    cand_doc = {
        'schema': 'latent-mopd-three-candidate-1',
        'approved_training_files': [],
        'approved_evaluation_files': [],
        'files': {p.name: {'sha256': prep.sha(p)} for p in cand.iterdir() if p.is_file()},
    }
    (cand / 'candidate_manifest.json').write_text(json.dumps(cand_doc), encoding='utf-8')
    cand_sha = prep.sha(cand / 'candidate_manifest.json')

    rel_out = tmp_path / 'release_fail'
    real_copyfile = prep.shutil.copyfile

    def fail_on_schedule(src, dst):
        if Path(src).name == 'schedule.jsonl':
            raise OSError('disk full')
        return real_copyfile(src, dst)

    monkeypatch.setattr(prep.shutil, 'copyfile', fail_on_schedule)
    with pytest.raises(OSError, match='disk full'):
        prep.approve(argparse.Namespace(
            candidate=cand, candidate_sha256=cand_sha, output=rel_out, approver='t', note='n'
        ))
    monkeypatch.setattr(prep.shutil, 'copyfile', real_copyfile)
    assert not rel_out.exists()
    assert not list(tmp_path.glob('.staging-*'))

    # 3. Valid approve() succeeds, then auto() verifies existing release without calling build()
    rel_ok = tmp_path / 'release_ok'
    prep.approve(argparse.Namespace(
        candidate=cand, candidate_sha256=cand_sha, output=rel_ok, approver='t', note='n'
    ))
    build_called = []
    monkeypatch.setattr(prep, 'build', lambda *a, **kw: build_called.append(True))
    prep.auto(argparse.Namespace(
        sources=tmp_path / 'src', candidate=tmp_path / 'unused_cand', output=rel_ok,
        seed=42, approver='t', note='n',
    ))
    assert not build_called

    # 4. auto() rejects a corrupt existing release manifest instead of claiming success
    (rel_ok / 'manifest.json').write_text('{corrupt json', encoding='utf-8')
    with pytest.raises(ValueError, match='Unreadable'):
        prep.auto(argparse.Namespace(
            sources=tmp_path / 'src', candidate=cand, output=rel_ok,
            seed=42, approver='t', note='n',
        ))

    # 5. auto() rejects an incomplete candidate directory (missing candidate_manifest.json)
    bad_cand = tmp_path / 'partial_cand'
    bad_cand.mkdir()
    with pytest.raises(ValueError, match='missing candidate_manifest.json'):
        prep.auto(argparse.Namespace(
            sources=tmp_path / 'src', candidate=bad_cand, output=tmp_path / 'fresh_rel',
            seed=42, approver='t', note='n',
        ))


# ---------------------------------------------------------------------------
# A5 + B2: TOCTOU candidate check, measured identity check, worker_sha256, dev source lock
# ---------------------------------------------------------------------------


def test_a5_b2_scorer_blocks_toctou_measured_mismatch_worker_change_and_resolves_paths(tmp_path, monkeypatch):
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
    worker.write_text('# worker v3 original\n', encoding='utf-8')
    monkeypatch.setattr(scorer, 'ROOT', fake_root)
    monkeypatch.setattr(scorer, 'docker_ready', lambda _images: '27.0-fake')

    cand_dir = tmp_path / 'model_z'
    cand_dir.mkdir()
    (cand_dir / 'code_dev.candidates.jsonl').write_text('{"sample_id": "c1", "text": "v1"}\n', encoding='utf-8')
    img = 'sha256:' + 'a' * 64

    # Call from an external CWD with a relative --scores-root to verify absolute staging paths
    caller_cwd = tmp_path / 'caller_cwd'
    caller_cwd.mkdir()
    monkeypatch.chdir(caller_cwd)
    seen_paths = []

    def fake_code_dev_ok(candidates, out, image):
        seen_paths.append((Path(candidates).is_absolute(), Path(out).is_absolute()))
        out.mkdir()
        (out / 'student.json').write_text('{}', encoding='utf-8')
        return {
            'status': 'scored', 'tasks': 1, 'passed': 1, 'pass_rate': 1.0,
            'dataset_sha256': scorer.file_sha256(code_dev),
            'registry_sha256': scorer.file_sha256(registry),
            'worker_sha256': scorer.file_sha256(worker),
            'image_id': image,
        }

    monkeypatch.setattr(scorer, 'score_code_dev', fake_code_dev_ok)
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', 'rel_scores']) == 0
    assert seen_paths == [(True, True)]
    scores_path = caller_cwd / 'rel_scores' / 'local' / 'model_z' / 'scores.json'
    saved = json.loads(scores_path.read_text(encoding='utf-8'))
    assert saved['suites']['code_dev']['worker_sha256'] == scorer.file_sha256(worker)
    saved_bytes = scores_path.read_bytes()

    # B2: Mutating worker script invalidates code_dev reuse without --force
    worker.write_text('# worker v3 modified\n', encoding='utf-8')
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img, '--scores-root', 'rel_scores']) == 1
    assert scores_path.read_bytes() == saved_bytes

    # A5-1: Candidate TOCTOU between preflight and staging copy fails and preserves old score
    real_copy = scorer.copy_suite_candidate

    def mutate_before_copy(local_dir, target_dir, suite):
        (Path(local_dir) / f'{suite}.candidates.jsonl').write_text('{"sample_id": "c1", "text": "toctou"}\n', encoding='utf-8')
        return real_copy(local_dir, target_dir, suite)

    monkeypatch.setattr(scorer, 'copy_suite_candidate', mutate_before_copy)
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img,
                        '--scores-root', 'rel_scores', '--force']) == 1
    monkeypatch.setattr(scorer, 'copy_suite_candidate', real_copy)
    assert scores_path.read_bytes() == saved_bytes

    # A5-2: Subprocess measured hash disagreeing with preflight must fail (never clobbered by expected)
    def fake_code_dev_mismatch(candidates, out, image):
        return {
            'status': 'scored', 'tasks': 1, 'passed': 1, 'pass_rate': 1.0,
            'dataset_sha256': '0' * 64,
            'registry_sha256': scorer.file_sha256(registry),
            'worker_sha256': scorer.file_sha256(worker),
            'image_id': image,
        }

    monkeypatch.setattr(scorer, 'score_code_dev', fake_code_dev_mismatch)
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', img,
                        '--scores-root', 'rel_scores', '--force']) == 1
    assert scores_path.read_bytes() == saved_bytes


def test_a5_dev_locks_source_sha256_before_generation(tmp_path, monkeypatch):
    from scripts import evaluate_latent_mopd_three_dev as evaluation

    dev = tmp_path / 'code_dev.jsonl'
    dev.write_text('{"sample_id": "probe"}\n', encoding='utf-8')
    original_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    monkeypatch.setattr(evaluation, 'load_dev', lambda _: {'code_dev': ('code', dev, [{'sample_id': 'probe'}])})
    monkeypatch.setattr(evaluation, 'render', lambda *_: [1, 2])
    monkeypatch.setattr(evaluation, 'tokenizer_audit', lambda _: (SimpleNamespace(eos_token_id=2), None, None))

    def fake_generate_mutates_file(*_args):
        # Mutate file during generation; summary must record pre-generation locked digest
        dev.write_text('{"sample_id": "probe", "mutated_after_load": true}\n', encoding='utf-8')
        return {'code_dev': [('thinking</think>pass', 4, 'stop', [1, 2, 3, 4])]}, {}

    monkeypatch.setattr(evaluation, 'hf_generate', fake_generate_mutates_file)
    out_dir = tmp_path / 'dev_out'
    monkeypatch.setattr(sys, 'argv', ['eval', '--manifest', str(tmp_path / 'm.json'), '--output-dir', str(out_dir)])
    evaluation.main()
    summary = json.loads((out_dir / 'code_dev.summary.json').read_text(encoding='utf-8'))
    assert summary['source_sha256'] == original_sha


# ---------------------------------------------------------------------------
# A6: Makefile MANIFEST consistency & quickstart rejects repo root / partial dirs early
# ---------------------------------------------------------------------------


def test_a6_makefile_and_quickstart_prepare_guards(tmp_path, monkeypatch):
    from scripts import quickstart

    makefile_text = (Path(__file__).resolve().parents[1] / 'Makefile').read_text(encoding='utf-8')
    assert '--mode prepare --manifest "$(MANIFEST)"' in makefile_text
    assert '--mode smoke --manifest "$(MANIFEST)"' in makefile_text
    assert '--mode train --manifest "$(MANIFEST)"' in makefile_text

    commands = []
    monkeypatch.setattr(quickstart, 'probe_python_version', lambda _exe: (3, 12, 4))
    monkeypatch.setattr(quickstart, 'missing_modules', lambda _exe, _mods: [])
    monkeypatch.setattr(quickstart, 'run_cmd', lambda cmd, **kw: commands.append(cmd))

    # Reject repo root (--manifest manifest.json) BEFORE running audit/restore/prepare
    with pytest.raises(SystemExit, match='repository or filesystem root'):
        quickstart.main(['--mode', 'prepare', '--use-current-python', '--manifest', 'manifest.json'])
    assert not commands

    # Reject existing incomplete release directory BEFORE running audit/restore/prepare
    partial_dir = tmp_path / 'partial_release'
    partial_dir.mkdir()
    with pytest.raises(SystemExit, match='without manifest.json'):
        quickstart.main(['--mode', 'prepare', '--use-current-python', '--manifest', str(partial_dir / 'manifest.json')])
    assert not commands


# ---------------------------------------------------------------------------
# B1: Direct code scoring CLIs return non-zero on Docker infrastructure/execution failure
# ---------------------------------------------------------------------------


def test_b1_direct_scoring_clis_return_nonzero_on_docker_failure(tmp_path, monkeypatch):
    from scripts import evaluate_code_v2, evaluate_evalplus_v2
    from src.data import code_sandbox_v2
    from src.evaluation import benchmark_inputs

    # 1. evaluate_code_v2 returns 1 on sandbox RuntimeError while preserving receipt
    data_file = tmp_path / 'code_dev.jsonl'
    data_file.write_text(json.dumps({
        'sample_id': 'c1', 'interface': 'function', 'entry_point': 'f',
        'function_signature': 'def f():', 'reference_code': 'def f():\n    return 1',
        'test_cases': [{'args': [], 'kwargs': {}, 'expected_repr': '1'}],
    }) + '\n', encoding='utf-8')
    cands_file = tmp_path / 'cands.jsonl'
    cands_file.write_text(json.dumps({'sample_id': 'c1', 'text': '```python\ndef f():\n    return 1\n```'}) + '\n', encoding='utf-8')
    reg_file = tmp_path / 'reg.json'
    reg_file.write_text(json.dumps({'c1': {'type': 'exact', 'status': 'reviewed'}}), encoding='utf-8')
    monkeypatch.setattr(code_sandbox_v2, 'environment', lambda _w, img: {'image_id': img})

    def fail_docker(_jobs, **_kw):
        raise RuntimeError('docker daemon unavailable')

    monkeypatch.setattr(code_sandbox_v2, 'run_jobs', fail_docker)
    out_code = tmp_path / 'out_code'
    rc = evaluate_code_v2.main([
        '--mode', 'student', '--data', str(data_file), '--candidates', str(cands_file),
        '--registry', str(reg_file), '--output-dir', str(out_code), '--image-id', 'sha256:' + 'a' * 64,
    ])
    assert rc == 1
    receipt = json.loads((out_code / 'student.json').read_text(encoding='utf-8'))
    assert receipt['status'] == '未验证'
    assert receipt['registry_sha256'] == hashlib.sha256(reg_file.read_bytes()).hexdigest()

    # 2. evaluate_evalplus_v2 returns non-zero when --execute-docker fails, preserving official_protocol.json
    fake_repo = tmp_path / 'repo_ep'
    official_mbpp = fake_repo / 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl'
    official_mbpp.parent.mkdir(parents=True)
    official_mbpp.write_text('{"task_id": "Mbpp/1", "prompt": "p"}\n', encoding='utf-8')
    preds = tmp_path / 'mbpp.jsonl'
    preds.write_text('{"task_id": "Mbpp/1", "text": "```python\\ndef f(): return 1\\n```"}\n', encoding='utf-8')
    patched = copy.deepcopy(benchmark_inputs.OFFICIAL_CODE)
    patched['mbppplus']['sha256'] = hashlib.sha256(official_mbpp.read_bytes()).hexdigest()
    monkeypatch.setattr(benchmark_inputs, 'OFFICIAL_CODE', patched)
    monkeypatch.chdir(fake_repo)
    monkeypatch.setattr(evaluate_evalplus_v2, 'docker_binary', lambda: 'docker')

    def fake_subproc_run(cmd, **_kw):
        if 'inspect' in cmd:
            return SimpleNamespace(returncode=0, stdout='')
        return SimpleNamespace(returncode=137, stdout='oom killed\n')

    monkeypatch.setattr(evaluate_evalplus_v2.subprocess, 'run', fake_subproc_run)
    out_ep = tmp_path / 'out_ep'
    rc_ep = evaluate_evalplus_v2.main([
        '--dataset', 'mbpp', '--predictions', str(preds), '--output-dir', str(out_ep),
        '--image-id', 'sha256:' + 'b' * 64, '--execute-docker',
    ])
    assert rc_ep == 137
    proto = json.loads((out_ep / 'official_protocol.json').read_text(encoding='utf-8'))
    assert proto['status'] == 'failed' and proto['exit_code'] == 137


# ---------------------------------------------------------------------------
# B2: EvalPlus candidates cannot write the trusted host result channel
# ---------------------------------------------------------------------------


def test_b2_evalplus_command_uses_readonly_input_tmpfs_and_private_export(tmp_path):
    from scripts.evaluate_evalplus_v2 import _split_result_frame
    from src.evaluation.evalplus_v2 import (
        EVALPLUS_RESULT_FRAME,
        EVALPLUS_RESULTS_FILE,
        docker_command,
    )

    samples = tmp_path / 'samples.jsonl'
    official = tmp_path / 'official.jsonl'
    samples.write_text('{}\n', encoding='utf-8')
    official.write_text('{}\n', encoding='utf-8')
    command = docker_command('sha256:' + 'a' * 64, 'mbpp', samples, official)

    mounts = [command[index + 1] for index, value in enumerate(command) if value == '--mount']
    assert any(value.startswith('/results:rw,') and 'size=128m' in value and 'mode=0700' in value for value in command)
    assert f'source={samples.resolve().as_posix()},target=/results/samples.jsonl,readonly' in mounts
    assert all(value.endswith(',readonly') for value in mounts)
    assert not any(value.endswith('target=/results') for value in mounts)
    assert command[command.index('--cap-add') + 1] == 'SETUID'
    assert 'SETGID' in command
    assert '--user' not in command

    entry = command[command.index('-c') + 1]
    assert 'os.register_at_fork(after_in_child=_isolate_forked_child)' in entry
    assert 'os.set_inheritable(_result_fd, False)' in entry
    assert 'os.setuid(65534)' in entry and 'os.setgid(65534)' in entry
    assert "('CapPrm', 'CapEff', 'CapAmb')" in entry
    assert "mp.set_start_method('fork', force=True)" in entry
    assert "os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)" in entry

    result = json.dumps({'eval': {'Mbpp/1': [{'base_status': 'pass', 'plus_status': 'pass'}]}}).encode()
    log, imported = _split_result_frame(b'evaluator log' + EVALPLUS_RESULT_FRAME + str(len(result)).encode() + b'\n' + result)
    assert log == b'evaluator log'
    assert imported == result
    assert EVALPLUS_RESULTS_FILE == 'samples_eval_results.json'


def test_b2_evalplus_import_uses_one_bounded_regular_filename(tmp_path, monkeypatch):
    from scripts import score_code_local_v3 as scorer

    forged = tmp_path / '000_eval_results.json'
    forged.write_text('{"eval": {"forged": []}}', encoding='utf-8')
    expected = tmp_path / scorer.EVALPLUS_RESULTS_FILE
    expected.write_text('{"eval": {"Mbpp/1": []}}', encoding='utf-8')
    assert scorer.read_exact_evalplus_result(expected)['eval'] == {'Mbpp/1': []}

    expected.unlink()
    if os.name != 'nt':
        expected.symlink_to(forged)
        with pytest.raises(scorer.ScoreError, match='regular file'):
            scorer.read_exact_evalplus_result(expected)
        expected.unlink()

    expected.mkdir()
    with pytest.raises(scorer.ScoreError, match='regular file'):
        scorer.read_exact_evalplus_result(expected)

    expected.rmdir()
    expected.write_bytes(b'0123456789')
    monkeypatch.setattr(scorer, 'MAX_EVALPLUS_RESULTS_BYTES', 8)
    with pytest.raises(scorer.ScoreError, match='byte limit'):
        scorer.read_exact_evalplus_result(expected)


# ---------------------------------------------------------------------------
# B3: build_identity supports external --assets-dir outside repo_root
# ---------------------------------------------------------------------------


def test_b3_build_identity_supports_external_and_in_repo_tokenizer_paths(tmp_path):
    from src.training.runtime_v3 import build_identity

    repo = tmp_path / 'repo'
    (repo / 'configs').mkdir(parents=True)
    (repo / 'configs/project2_prompt_contract.json').write_text('{}', encoding='utf-8')
    src_file = repo / 'src/dummy.py'
    src_file.parent.mkdir(parents=True)
    src_file.write_text('x = 1\n', encoding='utf-8')
    manifest = repo / 'manifest.json'
    manifest.write_text('{}', encoding='utf-8')
    audit = repo / 'audit.json'
    audit.write_text('{}', encoding='utf-8')

    # 1. In-repo tokenizer keeps repo-relative keys (backward compatible)
    in_repo_tok = repo / 'assets/student'
    in_repo_tok.mkdir(parents=True)
    (in_repo_tok / 'tokenizer.json').write_text('{"v": 1}', encoding='utf-8')
    cfg_in = {
        'tokenizer_path': str(in_repo_tok),
        'data_manifest': str(manifest),
        'tokenizer_audit': str(audit),
    }
    id_in = build_identity(cfg_in, {'do_sample': True}, repo, sources=['src/dummy.py'])
    assert list(id_in['hard']['tokenizer_files']) == ['assets/student/tokenizer.json']

    # 2. External tokenizer outside repo_root hashes relative to tokenizer_path without ValueError
    ext_tok = tmp_path / 'external_disk_assets/student'
    ext_tok.mkdir(parents=True)
    (ext_tok / 'tokenizer.json').write_text('{"v": 1}', encoding='utf-8')
    (ext_tok / 'config.json').write_text('{}', encoding='utf-8')
    cfg_ext = {
        'tokenizer_path': str(ext_tok),
        'data_manifest': str(manifest),
        'tokenizer_audit': str(audit),
    }
    id_ext = build_identity(cfg_ext, {'do_sample': True}, repo, sources=['src/dummy.py'])
    assert sorted(id_ext['hard']['tokenizer_files']) == ['config.json', 'tokenizer.json']
