"""CPU regression tests for P0 closeout invariants (Quickstart, EvalPlus multi-sample, pin-steps, self-contained export, verifier)."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# P0-1: Python >=3.11,<3.14, Quickstart preflight, and HF_ENDPOINT
# ---------------------------------------------------------------------------


def test_hf_dataset_url_respects_endpoint_and_preserves_revision(monkeypatch):
    from scripts.prepare_latent_mopd_three import hf_dataset_url

    monkeypatch.delenv('HF_ENDPOINT', raising=False)
    default_url = hf_dataset_url('math-ai/aime24', 'rev123', 'test.parquet')
    assert default_url == 'https://huggingface.co/datasets/math-ai/aime24/resolve/rev123/test.parquet'

    monkeypatch.setenv('HF_ENDPOINT', 'https://hf-mirror.com/')
    mirror_url = hf_dataset_url('math-ai/aime24', 'rev123', 'test.parquet')
    assert mirror_url == 'https://hf-mirror.com/datasets/math-ai/aime24/resolve/rev123/test.parquet'


def test_quickstart_rejects_stale_python310_venv_before_install(tmp_path, monkeypatch):
    from scripts import quickstart

    venv = tmp_path / '.venv'
    py = quickstart.venv_python(venv)
    py.parent.mkdir(parents=True)
    py.write_text('', encoding='utf-8')

    install_called = []
    monkeypatch.setattr(quickstart, 'install_deps', lambda *a, **kw: install_called.append(True))
    monkeypatch.setattr(
        quickstart,
        'probe_python_version',
        lambda exe: (3, 10, 14) if Path(exe) == py else (3, 12, 4),
    )

    with pytest.raises(SystemExit) as exc:
        quickstart.main(['--mode', 'install-cpu', '--venv', str(venv)])
    msg = str(exc.value)
    assert '3.10.14' in msg
    assert str(venv) in msg
    assert '>=3.11,<3.14' in msg
    assert not install_called


def test_quickstart_rejects_python_upper_bound(monkeypatch):
    from scripts import quickstart

    monkeypatch.setattr(quickstart, 'probe_python_version', lambda _exe: (3, 14, 0))
    with pytest.raises(SystemExit, match='3.14.0'):
        quickstart.main(['--mode', 'verify', '--use-current-python'])


@pytest.mark.parametrize(('platform', 'device', 'tag', 'suffix'), [
    ('win32', 'cpu', 'cpu', '+cpu'),
    ('darwin', 'cpu', 'cpu', ''),
    ('linux', 'cuda', 'cu128', '+cu128'),
])
def test_quickstart_pins_torch_wheel_variant(monkeypatch, platform, device, tag, suffix):
    from scripts import quickstart

    commands = []
    monkeypatch.setattr(quickstart.sys, 'platform', platform)
    monkeypatch.setattr(quickstart, 'run_cmd', commands.append)
    quickstart.install_deps(Path('python'), device, 'cu128')
    assert f'torch=={quickstart.TORCH_VERSION}{suffix}' in commands[1]
    assert commands[1][-1] == f'https://download.pytorch.org/whl/{tag}'


def test_quickstart_prepare_preflight_blocks_missing_data_deps_before_audit(monkeypatch):
    from scripts import quickstart

    commands = []
    monkeypatch.setattr(quickstart, 'probe_python_version', lambda _exe: (3, 12, 4))
    monkeypatch.setattr(quickstart, 'run_cmd', lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(
        quickstart,
        'missing_modules',
        lambda _exe, mods: [m for m in mods if m in ('pyarrow', 'reasoning_gym')],
    )

    with pytest.raises(SystemExit) as exc:
        quickstart.main(['--mode', 'prepare', '--use-current-python'])
    msg = str(exc.value)
    assert 'pyarrow' in msg and 'reasoning_gym' in msg
    assert 'pip install pyarrow==21.0.0 reasoning-gym==0.1.19' in msg
    assert '--no-deps' not in msg
    assert not commands

    # Also verify missing torch + transformers emits explicit torch wheel install before requirements/cpu.txt
    monkeypatch.setattr(
        quickstart,
        'missing_modules',
        lambda _exe, mods: [m for m in mods if m in ('torch', 'transformers', 'pyarrow')],
    )
    with pytest.raises(SystemExit) as exc2:
        quickstart.main(['--mode', 'prepare', '--use-current-python'])
    msg2 = str(exc2.value)
    assert f'pip install torch=={quickstart.TORCH_VERSION}' in msg2
    assert 'pip install -r requirements/cpu.txt' in msg2
    assert 'pip install pyarrow==21.0.0' in msg2
    assert msg2.index('torch==') < msg2.index('requirements/cpu.txt')
    assert not commands


def test_quickstart_prepare_proceeds_when_all_deps_present(monkeypatch):
    from scripts import quickstart

    commands = []
    monkeypatch.setattr(quickstart, 'probe_python_version', lambda _exe: (3, 12, 4))
    monkeypatch.setattr(quickstart, 'missing_modules', lambda _exe, _mods: [])
    monkeypatch.setattr(quickstart, 'run_cmd', lambda cmd, **kw: commands.append(cmd))

    rc = quickstart.main(['--mode', 'prepare', '--use-current-python'])
    assert rc == 0
    assert [c[2] for c in commands] == [
        'src.training.latent_mopd_three',
        'scripts.restore_official_benchmarks',
        'scripts.prepare_latent_mopd_three',
    ]


# ---------------------------------------------------------------------------
# P0-2: EvalPlus multi-sample conversion, aggregation & per-suite safe reuse
# ---------------------------------------------------------------------------


def test_evalplus_convert_predictions_single_and_multi_sample():
    from src.evaluation.evalplus_v2 import convert_predictions

    tasks = [{'task_id': 'Mbpp/1'}, {'task_id': 'Mbpp/2'}]

    # Single-sample backward compatibility
    single = [
        {'task_id': 'Mbpp/1', 'text': '```python\ndef f(): return 1\n```'},
        {'task_id': 'Mbpp/2', 'text': '```python\ndef g(): return 2\n```'},
    ]
    out_single = convert_predictions(single, tasks)
    assert len(out_single) == 2
    assert [r['task_id'] for r in out_single] == ['Mbpp/1', 'Mbpp/2']

    with pytest.raises(ValueError, match='one candidate per task'):
        convert_predictions([single[0], single[0]], tasks, samples_per_task=1)

    # Multi-sample valid (out-of-order rows sorted deterministically by task order + sample_index)
    multi = [
        {'task_id': 'Mbpp/2', 'sample_index': 1, 'text': '```python\ndef g(): return 21\n```'},
        {'task_id': 'Mbpp/1', 'sample_index': 0, 'text': '```python\ndef f(): return 10\n```'},
        {'task_id': 'Mbpp/2', 'sample_index': 0, 'text': '```python\ndef g(): return 20\n```'},
        {'task_id': 'Mbpp/1', 'sample_index': 1, 'text': '```python\ndef f(): return 11\n```'},
    ]
    out_multi = convert_predictions(multi, tasks, samples_per_task=2)
    assert len(out_multi) == 4
    assert [r['task_id'] for r in out_multi] == ['Mbpp/1', 'Mbpp/1', 'Mbpp/2', 'Mbpp/2']
    assert '10' in out_multi[0]['solution'] and '11' in out_multi[1]['solution']

    # Reject missing/duplicate/bad sample_index
    with pytest.raises(ValueError, match='sample_index'):
        convert_predictions(
            [
                {'task_id': 'Mbpp/1', 'text': 'x'},
                {'task_id': 'Mbpp/1', 'text': 'y'},
                {'task_id': 'Mbpp/2', 'text': 'x'},
                {'task_id': 'Mbpp/2', 'text': 'y'},
            ],
            tasks,
            samples_per_task=2,
        )
    with pytest.raises(ValueError, match='Duplicate sample_index'):
        convert_predictions(
            [
                {'task_id': 'Mbpp/1', 'sample_index': 0, 'text': 'x'},
                {'task_id': 'Mbpp/1', 'sample_index': 0, 'text': 'y'},
                {'task_id': 'Mbpp/2', 'sample_index': 0, 'text': 'x'},
                {'task_id': 'Mbpp/2', 'sample_index': 1, 'text': 'y'},
            ],
            tasks,
            samples_per_task=2,
        )
    with pytest.raises(ValueError, match='incomplete sample_index'):
        convert_predictions(
            [
                {'task_id': 'Mbpp/1', 'sample_index': 0, 'text': 'x'},
                {'task_id': 'Mbpp/2', 'sample_index': 0, 'text': 'x'},
                {'task_id': 'Mbpp/2', 'sample_index': 1, 'text': 'y'},
            ],
            tasks,
            samples_per_task=2,
        )


def test_evalplus_summarize_first_fail_second_pass_and_plus_requires_base():
    from src.evaluation.evalplus_v2 import summarize_eval_results

    evaluated = {
        'Mbpp/1': [
            {'base_status': 'fail', 'plus_status': 'pass'},  # base fail => plus must NOT count
            {'base_status': 'pass', 'plus_status': 'pass'},
        ],
        'Mbpp/2': [
            {'base_status': 'pass', 'plus_status': 'fail'},
            {'base_status': 'fail', 'plus_status': 'fail'},
        ],
    }
    agg = summarize_eval_results(evaluated, ['Mbpp/1', 'Mbpp/2'], samples_per_task=2)
    assert agg['tasks'] == 2
    assert agg['samples_per_task'] == 2
    assert agg['total_candidates'] == 4
    assert agg['base_passed'] == 2
    assert agg['plus_passed'] == 1
    assert agg['pass_at_1_base'] == pytest.approx(0.5)
    assert agg['pass_at_1_plus'] == pytest.approx(0.25)

    with pytest.raises(ValueError, match='task ID set mismatch'):
        summarize_eval_results({'Mbpp/1': evaluated['Mbpp/1']}, ['Mbpp/1', 'Mbpp/2'], samples_per_task=2)
    with pytest.raises(ValueError, match='returned 1 candidates; expected 2'):
        summarize_eval_results(
            {'Mbpp/1': evaluated['Mbpp/1'][:1], 'Mbpp/2': evaluated['Mbpp/2']},
            ['Mbpp/1', 'Mbpp/2'],
            samples_per_task=2,
        )


def test_score_code_local_v3_incremental_reuse_and_conflict_rejection(tmp_path, monkeypatch):
    from scripts import score_code_local_v3 as scorer
    from src.evaluation import benchmark_inputs

    fake_root = tmp_path / 'repo'
    official_mbpp = fake_root / 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl'
    official_mbpp.parent.mkdir(parents=True)
    official_mbpp.write_text('{"task_id": "Mbpp/1"}\n{"task_id": "Mbpp/2"}\n', encoding='utf-8')
    fake_code_dev = fake_root / scorer.CODE_DEV
    fake_code_dev.parent.mkdir(parents=True, exist_ok=True)
    fake_code_dev.write_text('{"sample_id": "c1", "interface": "function"}\n', encoding='utf-8')
    fake_registry = fake_root / scorer.REGISTRY
    fake_registry.parent.mkdir(parents=True, exist_ok=True)
    fake_registry.write_text('{"c1": {"type": "exact", "status": "reviewed", "protocol_version": "review-v3"}}\n', encoding='utf-8')
    fake_worker = fake_root / 'scripts/code_eval_worker_v3.py'
    fake_worker.parent.mkdir(parents=True, exist_ok=True)
    fake_worker.write_text('# synthetic worker v3\n', encoding='utf-8')
    monkeypatch.setattr(scorer, 'ROOT', fake_root)
    patched_official = copy.deepcopy(benchmark_inputs.OFFICIAL_CODE)
    patched_official['mbppplus']['sha256'] = scorer.file_sha256(official_mbpp)
    monkeypatch.setattr(benchmark_inputs, 'OFFICIAL_CODE', patched_official)

    cand_dir = tmp_path / 'model_a'
    cand_dir.mkdir()
    (cand_dir / 'code_dev.candidates.jsonl').write_text('{"sample_id": "c1", "text": "pass"}\n', encoding='utf-8')
    (cand_dir / 'mbppplus.candidates.jsonl').write_text(
        '{"task_id": "Mbpp/1", "sample_index": 0, "text": "v1"}\n', encoding='utf-8'
    )
    scores_root = tmp_path / 'scores'

    monkeypatch.setattr(scorer, 'docker_ready', lambda _images: '27.0-fake')
    calls = []

    def fake_code_dev(candidates, out, image):
        calls.append(('code_dev', Path(candidates).read_text(encoding='utf-8')))
        out.mkdir()
        (out / 'student.json').write_text('{}', encoding='utf-8')
        return {'status': 'scored', 'tasks': 1, 'passed': 1, 'pass_rate': 1.0, 'image_id': image}

    def fake_evalplus(suite, candidates, out, image, samples_per_task=1, root=fake_root):
        calls.append((suite, samples_per_task, Path(candidates).read_text(encoding='utf-8')))
        out.mkdir()
        (out / 'samples_eval_results.json').write_text('{}', encoding='utf-8')
        return {
            'status': 'executed',
            'results_file': f'{suite}/samples_eval_results.json',
            'tasks': 2,
            'samples_per_task': samples_per_task,
            'total_candidates': 2 * samples_per_task,
            'base_passed': 2,
            'plus_passed': 1,
            'pass_at_1_base': 2 / (2 * samples_per_task),
            'pass_at_1_plus': 1 / (2 * samples_per_task),
            'image_id': image,
        }

    monkeypatch.setattr(scorer, 'score_code_dev', fake_code_dev)
    monkeypatch.setattr(scorer, 'score_evalplus', fake_evalplus)

    code_img = 'sha256:' + 'a' * 64
    ep_img = 'sha256:' + 'b' * 64

    # 1. Reject --samples-per-task > 1 for code_dev-only invocation
    with pytest.raises(SystemExit):
        scorer.main([str(cand_dir), '--suites', 'code_dev', '--samples-per-task', '2',
                     '--code-image', code_img, '--scores-root', str(scores_root)])

    # 2. Score code_dev only -> copies ONLY code_dev candidates
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', '--code-image', code_img,
                        '--scores-root', str(scores_root)]) == 0
    out_dir = scores_root / 'local' / 'model_a'
    assert (out_dir / 'candidates' / 'code_dev.candidates.jsonl').is_file()
    assert not (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').exists()
    assert len(calls) == 1

    # 3. Incrementally score mbppplus (n=2) -> code_dev stays intact, mbppplus is scored
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 0
    assert len(calls) == 2 and calls[-1][0] == 'mbppplus' and calls[-1][1] == 2
    saved_scores = json.loads((out_dir / 'scores.json').read_text(encoding='utf-8'))
    assert set(saved_scores['suites']) == {'code_dev', 'mbppplus'}
    assert saved_scores['suites']['code_dev']['candidate_sha256']
    assert saved_scores['suites']['mbppplus']['samples_per_task'] == 2
    assert saved_scores['suites']['mbppplus']['dataset_sha256'] == scorer.file_sha256(official_mbpp)

    # 4. Exact repeat -> reuses without re-scoring
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 0
    assert len(calls) == 2

    # 5. Mutate mbppplus candidates without --force -> rejected BEFORE overwriting copied candidate
    old_copied = (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_text(encoding='utf-8')
    (cand_dir / 'mbppplus.candidates.jsonl').write_text(
        '{"task_id": "Mbpp/1", "sample_index": 0, "text": "v2-changed"}\n', encoding='utf-8'
    )
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 1
    assert (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_text(encoding='utf-8') == old_copied
    assert len(calls) == 2

    # 6. Protocol / samples_per_task change without --force -> rejected
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '1',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 1
    assert len(calls) == 2

    # 7. --force re-scores ONLY requested mbppplus while preserving code_dev input & entry
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root), '--force']) == 0
    assert len(calls) == 3
    assert 'v2-changed' in (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_text(encoding='utf-8')
    updated_scores = json.loads((out_dir / 'scores.json').read_text(encoding='utf-8'))
    assert updated_scores['suites']['code_dev'] == saved_scores['suites']['code_dev']

    # 8. Legacy record missing identity fields without --force -> rejected
    legacy = copy.deepcopy(updated_scores)
    legacy['suites']['mbppplus'].pop('candidate_sha256')
    (out_dir / 'scores.json').write_text(json.dumps(legacy), encoding='utf-8')
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 1

    # 9. Unscoreable requests (no image / missing dataset / missing candidate) must NEVER overwrite valid scores and must return non-zero
    (out_dir / 'scores.json').write_text(json.dumps(updated_scores, indent=2) + '\n', encoding='utf-8')
    before_bytes = (out_dir / 'scores.json').read_bytes()

    # 9a. Missing --evalplus-image
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--scores-root', str(scores_root)]) == 1
    assert (out_dir / 'scores.json').read_bytes() == before_bytes

    # 9b. Missing official dataset file
    official_mbpp.unlink()
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 1
    assert (out_dir / 'scores.json').read_bytes() == before_bytes
    official_mbpp.write_text('{"task_id": "Mbpp/1"}\n{"task_id": "Mbpp/2"}\n', encoding='utf-8')

    # 9c. Missing candidate file alongside an already-scored suite
    saved_cand = (cand_dir / 'mbppplus.candidates.jsonl').read_text(encoding='utf-8')
    (cand_dir / 'mbppplus.candidates.jsonl').unlink()
    assert scorer.main([str(cand_dir), '--suites', 'code_dev', 'mbppplus', '--code-image', code_img,
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root)]) == 1
    assert (out_dir / 'scores.json').read_bytes() == before_bytes
    (cand_dir / 'mbppplus.candidates.jsonl').write_text(saved_cand, encoding='utf-8')

    # 10. --force failure (executed_without_results_file) on an existing valid suite must preserve old score, candidates & artifacts and return 1
    existing_artifact = out_dir / 'mbppplus' / 'samples_eval_results.json'
    existing_artifact.write_text('{"preserved": true}\n', encoding='utf-8')
    prev_cand_bytes = (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_bytes()
    (cand_dir / 'mbppplus.candidates.jsonl').write_text(
        '{"task_id": "Mbpp/1", "sample_index": 0, "text": "v3-failing-force"}\n', encoding='utf-8'
    )

    def fake_evalplus_no_results(suite, candidates, out, image, samples_per_task=1, root=fake_root):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'evaluate.log').write_text('no results produced\n', encoding='utf-8')
        return {
            'status': 'executed_without_results_file',
            'image_id': image,
            'samples_per_task': samples_per_task,
        }

    monkeypatch.setattr(scorer, 'score_evalplus', fake_evalplus_no_results)
    assert scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                        '--evalplus-image', ep_img, '--scores-root', str(scores_root), '--force']) == 1
    assert (out_dir / 'scores.json').read_bytes() == before_bytes
    assert (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_bytes() == prev_cand_bytes
    assert existing_artifact.read_text(encoding='utf-8') == '{"preserved": true}\n'

    # 11. Mixed request on a fresh scores dir where one explicitly requested suite lacks candidates:
    #     must save the succeeding suite AND return non-zero exit code 1.
    fresh_cand = tmp_path / 'model_b'
    fresh_cand.mkdir()
    (fresh_cand / 'code_dev.candidates.jsonl').write_text('{"sample_id": "c1", "text": "pass"}\n', encoding='utf-8')
    fresh_scores = tmp_path / 'fresh_scores'
    assert scorer.main([str(fresh_cand), '--suites', 'code_dev', 'mbppplus',
                        '--code-image', code_img, '--evalplus-image', ep_img,
                        '--scores-root', str(fresh_scores)]) == 1
    fresh_doc = json.loads((fresh_scores / 'local' / 'model_b' / 'scores.json').read_text(encoding='utf-8'))
    assert fresh_doc['suites']['code_dev']['status'] == 'scored'
    assert fresh_doc['suites']['mbppplus']['status'] == 'no candidates'

    # 12. Fault injection A: locked/failing suite directory promotion during --force must roll back cleanly
    #     so old scores.json, old candidate copy, and old suite artifacts all stay on the previous batch.
    def fake_evalplus_ok_staged(suite, candidates, out, image, samples_per_task=1, root=fake_root):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'samples_eval_results.json').write_text('{"new_batch": true}\n', encoding='utf-8')
        return {
            'status': 'executed',
            'results_file': f'{suite}/samples_eval_results.json',
            'tasks': 2,
            'samples_per_task': samples_per_task,
            'total_candidates': 2 * samples_per_task,
            'base_passed': 2,
            'plus_passed': 2,
            'pass_at_1_base': 1.0,
            'pass_at_1_plus': 1.0,
            'image_id': image,
        }

    # 12a. Fault injection A1: staged suite rename fails after backup -> restores backup cleanly with zero residue
    monkeypatch.setattr(scorer, 'score_evalplus', fake_evalplus_ok_staged)
    real_rename = Path.rename

    def fail_staged_rename(self, target):
        if '.staging-mbppplus-' in str(self) and Path(target) == out_dir / 'mbppplus':
            raise PermissionError('dir locked')
        return real_rename(self, target)

    monkeypatch.setattr(Path, 'rename', fail_staged_rename)
    with pytest.raises(PermissionError, match='dir locked'):
        scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                     '--evalplus-image', ep_img, '--scores-root', str(scores_root), '--force'])
    monkeypatch.setattr(Path, 'rename', real_rename)
    assert (out_dir / 'scores.json').read_bytes() == before_bytes
    assert (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_bytes() == prev_cand_bytes
    assert existing_artifact.read_text(encoding='utf-8') == '{"preserved": true}\n'
    assert not list(out_dir.glob('.backup-*'))
    assert not list(out_dir.glob('.scores.*.tmp'))

    # 12b. Fault injection A2: candidate os.replace fails AFTER suite dir was promoted ->
    #      rolls back suite dir from backup AND cleans up .candidates.*.tmp with zero residue
    real_replace = scorer.os.replace

    def fail_candidate_replace(src, dst):
        if Path(dst) == out_dir / 'candidates' / 'mbppplus.candidates.jsonl':
            raise PermissionError('candidate locked')
        return real_replace(src, dst)

    monkeypatch.setattr(scorer.os, 'replace', fail_candidate_replace)
    with pytest.raises(PermissionError, match='candidate locked'):
        scorer.main([str(cand_dir), '--suites', 'mbppplus', '--samples-per-task', '2',
                     '--evalplus-image', ep_img, '--scores-root', str(scores_root), '--force'])
    monkeypatch.setattr(scorer.os, 'replace', real_replace)
    assert (out_dir / 'scores.json').read_bytes() == before_bytes
    assert (out_dir / 'candidates' / 'mbppplus.candidates.jsonl').read_bytes() == prev_cand_bytes
    assert existing_artifact.read_text(encoding='utf-8') == '{"preserved": true}\n'
    assert not list(out_dir.glob('.backup-*'))
    assert not list(out_dir.glob('.scores.*.tmp'))
    assert not list((out_dir / 'candidates').glob('.*.tmp'))

    # 13. Fault injection B: if a later suite raises an exception, the earlier committed suite already has
    #     matching candidate, output dir, and scores.json on disk, while the failing suite leaves no partial state.
    crash_cand = tmp_path / 'model_c'
    crash_cand.mkdir()
    (crash_cand / 'code_dev.candidates.jsonl').write_text('{"sample_id": "c1", "text": "v-commit"}\n', encoding='utf-8')
    (crash_cand / 'mbppplus.candidates.jsonl').write_text('{"task_id": "Mbpp/1", "text": "v-crash"}\n', encoding='utf-8')
    crash_scores = tmp_path / 'crash_scores'

    def fake_code_dev_with_artifact(candidates, out, image):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'student.json').write_text('{"results": []}\n', encoding='utf-8')
        return {'status': 'scored', 'tasks': 1, 'passed': 1, 'pass_rate': 1.0, 'image_id': image}

    monkeypatch.setattr(scorer, 'score_code_dev', fake_code_dev_with_artifact)
    monkeypatch.setattr(
        scorer,
        'score_evalplus',
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('subsequent suite boom')),
    )
    with pytest.raises(RuntimeError, match='subsequent suite boom'):
        scorer.main([str(crash_cand), '--suites', 'code_dev', 'mbppplus',
                     '--code-image', code_img, '--evalplus-image', ep_img,
                     '--scores-root', str(crash_scores)])
    crash_out = crash_scores / 'local' / 'model_c'
    crash_doc = json.loads((crash_out / 'scores.json').read_text(encoding='utf-8'))
    assert set(crash_doc['suites']) == {'code_dev'}
    assert crash_doc['suites']['code_dev']['status'] == 'scored'
    assert (crash_out / 'code_dev' / 'student.json').is_file()
    assert (crash_out / 'candidates' / 'code_dev.candidates.jsonl').is_file()
    assert not (crash_out / 'candidates' / 'mbppplus.candidates.jsonl').exists()
    assert not (crash_out / 'mbppplus').exists()


# ---------------------------------------------------------------------------
# P0-3 & P0-4: Checkpoint pin-steps, fallback ordering & self-contained export
# ---------------------------------------------------------------------------


def _build_offline_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {'<pad>': 0, '<eos>': 1, '<unk>': 2, 'hello': 3, 'world': 4, 'math': 5}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token='<pad>',
        eos_token='<eos>',
        unk_token='<unk>',
    )
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return tok


def test_checkpoint_pin_steps_segmented_continuation_and_fallback_ordering(tmp_path):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from src.training.latent_mopd_three import (
        latest_resumable_checkpoint,
        parse_pin_steps,
        save_checkpoint,
        should_save_checkpoint,
        validate_pin_steps,
        verify_checkpoint_files,
        verify_completed_pinned_checkpoints,
    )
    from src.training.runtime_v3 import VERSION, prepare_output

    assert parse_pin_steps(['70,65', '70']) == (65, 70)
    assert validate_pin_steps((65, 70), min_step=63, max_step=80) == (65, 70)
    with pytest.raises(ValueError, match='within'):
        validate_pin_steps((62,), min_step=63, max_step=80)

    # Non-periodic pin step (68 with checkpoint_every=5) must trigger save predicate
    assert should_save_checkpoint(68, checkpoint_every=5, last=80, pin_steps=(68, 70)) is True
    assert should_save_checkpoint(67, checkpoint_every=5, last=80, pin_steps=(68, 70)) is False
    assert should_save_checkpoint(70, checkpoint_every=5, last=80, pin_steps=()) is True

    cfg = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1)
    model = Qwen2ForCausalLM(cfg)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
    identity = {'schema': VERSION, 'hard': {'variant': 'latent'}, 'soft': {}}
    prepare_output(tmp_path, identity)

    # Segment 1: 63..70 using real should_save_checkpoint predicate with non-periodic pin 68 + periodic pin 70
    pins = (68, 70)
    for step in range(63, 71):
        if should_save_checkpoint(step, checkpoint_every=5, last=70, pin_steps=pins):
            save_checkpoint(tmp_path, model, optim, identity, step, keep=2, pin_steps=pins)
    assert sorted(p.name for p in tmp_path.glob('checkpoint-*')) == ['checkpoint-68', 'checkpoint-70']

    # Segment 2: re-pass pins, verify completed pins (68, 70), continue 71..80
    selected, saved = latest_resumable_checkpoint(tmp_path, identity)
    assert selected.name == 'checkpoint-70' and saved['step'] == 70
    verify_completed_pinned_checkpoints(tmp_path, pins, completed=70, min_step=63)
    for step in range(71, 81):
        if should_save_checkpoint(step, checkpoint_every=5, last=80, pin_steps=pins):
            save_checkpoint(tmp_path, model, optim, identity, step, keep=2, pin_steps=pins)

    remaining = sorted(p.name for p in tmp_path.glob('checkpoint-*'))
    assert remaining == ['checkpoint-68', 'checkpoint-70', 'checkpoint-75', 'checkpoint-80']
    verify_checkpoint_files(tmp_path / 'checkpoint-68')
    verify_checkpoint_files(tmp_path / 'checkpoint-70')

    # Retroactive pin on an already-pruned step (65) must fail before continuing
    with pytest.raises(ValueError, match='checkpoint-65 is missing'):
        verify_completed_pinned_checkpoints(tmp_path, (65, 70), completed=80, min_step=63)

    # Corrupt future checkpoint-80 and checkpoint-75 -> fallback to 70, then pin (70, 75) passes & 75 regenerates
    (tmp_path / 'metrics.jsonl').write_text(
        ''.join(json.dumps({'step': s}) + '\n' for s in range(1, 81)),
        encoding='utf-8',
    )
    (tmp_path / 'checkpoint-80/student/model.safetensors').write_bytes(b'corrupt')
    (tmp_path / 'checkpoint-75/student/model.safetensors').write_bytes(b'corrupt')
    fallback_path, fallback_saved = latest_resumable_checkpoint(tmp_path, identity)
    assert fallback_path.name == 'checkpoint-70' and fallback_saved['step'] == 70
    verify_completed_pinned_checkpoints(tmp_path, (70, 75), completed=fallback_saved['step'], min_step=63)
    prepare_output(tmp_path, identity, resume_step=70, policy='archive_future_v2')
    assert sorted(p.name for p in tmp_path.glob('checkpoint-*')) == ['checkpoint-68', 'checkpoint-70']
    save_checkpoint(tmp_path, model, optim, identity, 75, keep=2, pin_steps=(68, 70, 75))
    assert sorted(p.name for p in tmp_path.glob('checkpoint-*')) == ['checkpoint-68', 'checkpoint-70', 'checkpoint-75']
    verify_checkpoint_files(tmp_path / 'checkpoint-75')


def test_self_contained_student_export_tokenizer_kv_cache_and_exception_restore(tmp_path, monkeypatch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Qwen2Config, Qwen2ForCausalLM
    from src.training.latent_mopd_three import save_checkpoint, verify_checkpoint_files
    from src.training.runtime_v3 import VERSION

    tok = _build_offline_tokenizer()
    cfg = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1)
    model = Qwen2ForCausalLM(cfg)
    model.config.use_cache = False
    model.generation_config.use_cache = False
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
    identity = {'schema': VERSION, 'hard': {'variant': 'latent'}, 'soft': {}}

    save_checkpoint(tmp_path, model, optim, identity, 70, keep=2, tokenizer=tok, pin_steps=(70,))

    # Training-time flags must be restored after export
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False

    ckpt = tmp_path / 'checkpoint-70'
    student_dir = ckpt / 'student'
    verify_checkpoint_files(ckpt)

    # Offline reload tokenizer + model + effective GenerationConfig and generate with KV cache
    reloaded_tok = AutoTokenizer.from_pretrained(student_dir, local_files_only=True)
    reloaded_model = AutoModelForCausalLM.from_pretrained(student_dir, local_files_only=True)
    reloaded_gen_cfg = GenerationConfig.from_pretrained(student_dir, local_files_only=True)

    assert reloaded_tok.chat_template == tok.chat_template
    assert reloaded_model.config.use_cache is True
    assert reloaded_gen_cfg.use_cache is True

    inputs = reloaded_tok('hello world', return_tensors='pt')
    gen_out = reloaded_model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs['attention_mask'],
        max_new_tokens=2,
        do_sample=False,
        return_dict_in_generate=True,
    )
    assert gen_out.sequences.shape[1] > inputs['input_ids'].shape[1]
    assert gen_out.past_key_values is not None

    # Save failure must still restore BOTH model.config.use_cache and generation_config.use_cache
    def boom(*_args, **_kwargs):
        assert model.config.use_cache is True
        assert model.generation_config.use_cache is True
        raise RuntimeError('simulated disk error')

    monkeypatch.setattr(model, 'save_pretrained', boom)
    with pytest.raises(RuntimeError, match='simulated disk error'):
        save_checkpoint(tmp_path, model, optim, identity, 71, keep=2, tokenizer=tok)
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False


# ---------------------------------------------------------------------------
# P0-5: verify_repository.py scores.json structural & arithmetic checks
# ---------------------------------------------------------------------------


def test_verify_scores_record_passes_repo_scores_and_rejects_tampering():
    from tools.verify_repository import RESULTS, read_json, verify_scores_record

    scores = read_json(RESULTS)
    verify_scores_record(scores)

    bad_hash = copy.deepcopy(scores)
    bad_hash['checkpoint_manifest_sha256'] = 'not-a-sha256'
    with pytest.raises(ValueError, match='Invalid SHA-256'):
        verify_scores_record(bad_hash)

    bad_macro = copy.deepcopy(scores)
    bad_macro['dev']['small_per_checkpoint']['70']['macro_pct'] = 99.0
    with pytest.raises(ValueError, match='macro_pct mismatch'):
        verify_scores_record(bad_macro)

    bad_retest = copy.deepcopy(scores)
    bad_retest['benchmarks']['mbpp']['diagnostic_retest']['score_pct'] = 71.0
    with pytest.raises(ValueError, match='score_pct mismatch'):
        verify_scores_record(bad_retest)

    bad_gym = copy.deepcopy(scores)
    bad_gym['benchmarks']['gym']['local_fixture']['partial_credit_pp'] = 1.0
    with pytest.raises(ValueError, match='full\\+partial'):
        verify_scores_record(bad_gym)

    # Impossible 2x2 contingency table (both_wrong < 0 even though net delta matches)
    bad_table = copy.deepcopy(scores)
    bad_table['dev']['math_256_reviewed']['only60'] = 100
    bad_table['dev']['math_256_reviewed']['only70'] = 113
    with pytest.raises(ValueError, match='impossible 2x2 contingency table'):
        verify_scores_record(bad_table)

    # Tampered McNemar exact two-sided p-value (still inside [0, 1] but wrong)
    bad_p = copy.deepcopy(scores)
    bad_p['dev']['math_256_reviewed']['mcnemar_exact_two_sided_p'] = 0.05
    with pytest.raises(ValueError, match='McNemar p-value mismatch'):
        verify_scores_record(bad_p)

    # Fractional discordant counts must be rejected even if marginal differences match
    bad_float = copy.deepcopy(scores)
    bad_float['dev']['code_logic_128']['code_dev']['only_60'] += 0.5
    bad_float['dev']['code_logic_128']['code_dev']['only_70'] += 0.5
    with pytest.raises(ValueError, match='must be an integer'):
        verify_scores_record(bad_float)

    # Boolean values must not pass integer checks
    bad_bool = copy.deepcopy(scores)
    bad_bool['dev']['small_per_checkpoint']['70']['truncated']['math_dev'] = True
    with pytest.raises(ValueError, match='must be an integer'):
        verify_scores_record(bad_bool)


def test_pyproject_package_discovery_covers_all_cli_modules():
    import setuptools
    import tomllib

    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / 'pyproject.toml').read_text(encoding='utf-8'))
    find_cfg = pyproject['tool']['setuptools']['packages']['find']
    discovered = set(setuptools.find_packages(
        where=str(repo_root),
        include=find_cfg['include'],
        exclude=find_cfg.get('exclude', ()),
    ))
    assert {'src', 'src.data', 'src.evaluation', 'src.losses', 'src.teachers', 'src.training', 'scripts', 'tools'} <= discovered
    assert 'scripts.docker' not in discovered
    for entry in pyproject['project']['scripts'].values():
        module_name, _ = entry.split(':', 1)
        top_pkg = module_name.split('.')[0]
        assert top_pkg in discovered and module_name.rsplit('.', 1)[0] in discovered
