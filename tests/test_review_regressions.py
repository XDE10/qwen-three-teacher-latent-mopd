import json
import multiprocessing
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import score_code_local_v3 as scorer


def _score_args(source, root, suite):
    return [str(source), '--scores-root', str(root), '--suites', suite,
            '--evalplus-image', 'sha256:fixture']


def _score_identity(suite, path, **kwargs):
    return {'candidate_sha256': scorer.file_sha256(path), 'dataset_sha256': 'fixture'}


def _write_score(suite, out):
    out.mkdir()
    name = 'student.json' if suite == 'code_dev' else 'samples_eval_results.json'
    (out / name).write_text('{}\n', encoding='utf-8')
    return {'status': 'scored', 'results_file': f'{suite}/{name}'}


def _concurrent_scorer(source, root, suite, ready):
    def code_dev(candidates, out, image):
        ready.wait(timeout=20)
        return _write_score('code_dev', out)

    def evalplus(name, candidates, out, image, **kwargs):
        ready.wait(timeout=20)
        return _write_score(name, out)

    with patch.multiple(scorer, docker_ready=lambda _: 'fixture', suite_expected_identity=_score_identity,
                        score_code_dev=code_dev, score_evalplus=evalplus):
        raise SystemExit(scorer.main(_score_args(source, root, suite)))


def test_concurrent_cli_processes_merge_different_suites(tmp_path):
    source = tmp_path / 'step70'
    source.mkdir()
    suites = ('code_dev', 'mbppplus')
    for suite in suites:
        (source / f'{suite}.candidates.jsonl').write_text('{}\n', encoding='utf-8')
    root = tmp_path / 'scores'
    ctx = multiprocessing.get_context('spawn')
    ready = ctx.Barrier(len(suites))
    workers = [ctx.Process(target=_concurrent_scorer, args=(source, root, suite, ready)) for suite in suites]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=30)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join()
    out = root / 'local' / source.name
    records = scorer.read_suites(out)
    assert set(records) == set(suites)
    assert all(scorer.reusable_artifacts(out, suite, records[suite]) for suite in suites)


@pytest.mark.parametrize('defect', [
    'missing_candidate', 'changed_candidate', 'missing_result', 'changed_result', 'legacy_score',
])
def test_cli_rescores_incomplete_or_modified_cache(tmp_path, monkeypatch, defect):
    source = tmp_path / 'step70'
    source.mkdir()
    (source / 'code_dev.candidates.jsonl').write_text('{}\n', encoding='utf-8')
    root = tmp_path / 'scores'
    out = root / 'local' / source.name
    candidate = out / 'candidates/code_dev.candidates.jsonl'
    result = out / 'code_dev/student.json'
    calls = []

    def code_dev(candidates, report_dir, image):
        calls.append(candidates)
        return _write_score('code_dev', report_dir)

    monkeypatch.setattr(scorer, 'suite_expected_identity', _score_identity)
    monkeypatch.setattr(scorer, 'docker_ready', lambda _: 'fixture')
    monkeypatch.setattr(scorer, 'score_code_dev', code_dev)
    argv = _score_args(source, root, 'code_dev')
    assert scorer.main(argv) == 0
    assert scorer.main(argv) == 0
    assert len(calls) == 1
    original = candidate.read_bytes(), result.read_bytes()
    if defect == 'legacy_score':
        scores_path = out / 'scores.json'
        scores = json.loads(scores_path.read_text(encoding='utf-8'))
        del scores['suites']['code_dev']['results_sha256']
        scores_path.write_text(json.dumps(scores), encoding='utf-8')
    else:
        damaged = candidate if defect.endswith('candidate') else result
        if defect.startswith('missing'):
            damaged.unlink()
        else:
            damaged.write_text('{"changed": true}\n', encoding='utf-8')
    assert scorer.main(argv) == 0
    assert len(calls) == 2
    assert (candidate.read_bytes(), result.read_bytes()) == original
    assert scorer.reusable_artifacts(out, 'code_dev', scorer.read_suites(out)['code_dev'])


def test_continuation_cli_extends_custom_parent_below_release_budget(tmp_path, monkeypatch):
    from scripts import continue_latent_mopd_three as extension
    from src.training import latent_mopd_three as trainer, runtime_v3
    from tests.test_latent_three_continuation import synthetic_release, write_jsonl

    release = tmp_path / 'release'
    release.mkdir()
    manifest = synthetic_release(release)
    pools = {domain: extension.read_rows(release / f'{domain}_train.jsonl') for domain in extension.DOMAINS}
    parent = tmp_path / 'formal/checkpoint-6'
    parent.mkdir(parents=True)
    tokenizer_path = tmp_path / 'assets/tokenizer'
    audit = tokenizer_path.parent / 'audit.json'
    config = {'steps': 6, 'variant': 'latent', 'prompts': 1, 'seed': 42, 'responses': 1,
              'rollout_batch': 1, 'max_new_tokens': 128, 'output_dir': str(parent.parent),
              'data_manifest': str(manifest), 'tokenizer_path': str(tokenizer_path)}

    def identity(cfg, generation, root=None, sources=None):
        return {'schema': runtime_v3.VERSION, 'hard': {'config': cfg, 'generation': generation}, 'soft': {}}

    def training_schedule(manifest, tokenizer, steps, prompts):
        return [(domain, [[1]] * len(rows), [row['sample_id'] for row in rows])
                for domain, rows in trainer.build_schedule(pools, steps, prompts)]

    expected = [{'step': i, 'domain': domain, 'sample_ids': ids}
                for i, (domain, _, ids) in enumerate(training_schedule(manifest, None, 9, 1), 1)]
    write_jsonl(parent.parent / 'metrics.jsonl', [{**row, 'optimizer_updates': 1} for row in expected[:6]])
    (parent / 'run_identity.json').write_text(json.dumps(identity(config, {})), encoding='utf-8')
    monkeypatch.setattr(trainer, 'tokenizer_audit', lambda _: (None, tokenizer_path, audit))
    monkeypatch.setattr(trainer, 'verify_checkpoint_files', lambda _: 'sealed-parent')
    from types import SimpleNamespace
    monkeypatch.setattr(trainer, 'restore_checkpoint', lambda *args, **kwargs: {
        'step': 6, 'cuda_rng': ['fixture'], 'optimizer': {'state': {0: {'step': SimpleNamespace(item=lambda: 6)}}},
    })
    monkeypatch.setattr(trainer, 'read_schedule', training_schedule)
    monkeypatch.setattr(runtime_v3, 'build_identity', identity)
    monkeypatch.setattr(trainer, 'build_identity', trainer.build_identity)
    monkeypatch.setattr(trainer, 'latest_resumable_checkpoint', trainer.latest_resumable_checkpoint)
    trained = []
    monkeypatch.setattr(trainer, 'run', lambda args, *rest: trained.append((args.prompts, args.stop_at_step)))
    output = tmp_path / 'extended'
    assert extension.main(['--manifest', str(manifest), '--parent-checkpoint', str(parent),
                           '--output-root', str(output), '--target-step', '9']) == 0
    child = output / 'latent_mopd_three_latent'
    assert extension.read_rows(child / 'extension_schedule.jsonl') == expected
    assert extension.read_rows(child / 'metrics.jsonl') == [
        {**row, 'optimizer_updates': 1} for row in expected[:6]
    ]
    assert trained == [(1, 9)]


def test_prepare_auto_rejects_release_with_empty_approval_lists(tmp_path):
    from scripts import prepare_latent_mopd_three as prepare

    files = {}
    for name in ('schedule.jsonl', 'protected_ids.json'):
        path = tmp_path / name
        path.write_text('{}\n', encoding='utf-8')
        files[name] = {'sha256': prepare.sha(path)}
    manifest = {'schema': 'latent-mopd-three-release-1', 'approval': {'approver': 'fixture'},
                'approved_training_files': [], 'approved_evaluation_files': [],
                'protected_dev_ids_file': 'protected_ids.json', 'files': files}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='approved_training_files'):
        prepare.auto(Namespace(output=tmp_path, candidate=tmp_path / 'candidate'))


@pytest.mark.parametrize('failure', ['phase_replace', 'second_checkpoint_move'])
def test_resume_failure_rolls_back_previously_committed_changes(tmp_path, monkeypatch, failure):
    from src.training import runtime_v3

    identity = {'schema': runtime_v3.VERSION, 'hard': {}, 'soft': {}}
    log = tmp_path / 'metrics.jsonl'
    phases = tmp_path / 'phase_metrics.jsonl'
    original = b'{"step":1}\n{"step":2}\n{"step":3}\n'
    for path in (log, phases):
        path.write_bytes(original)
    for step in (2, 3):
        (tmp_path / f'checkpoint-{step}').mkdir()
    with monkeypatch.context() as injected:
        if failure == 'phase_replace':
            replace = runtime_v3.os.replace

            def replace_file(src, dst):
                if dst == phases:
                    raise PermissionError('phase log locked')
                return replace(src, dst)

            injected.setattr(runtime_v3.os, 'replace', replace_file)
        else:
            rename = Path.rename
            moved = []

            def move_checkpoint(src, dst):
                if src.parent == tmp_path and src.name.startswith('checkpoint-'):
                    if moved:
                        raise PermissionError('checkpoint locked')
                    moved.append(src)
                return rename(src, dst)

            injected.setattr(Path, 'rename', move_checkpoint)
        with pytest.raises(PermissionError, match='locked'):
            runtime_v3.prepare_output(tmp_path, identity, 1, 'archive_future_v2')
    assert log.read_bytes() == phases.read_bytes() == original
    assert len(list(tmp_path.glob('checkpoint-*'))) == 2
    assert not list(tmp_path.glob('resume_archive_*'))
    runtime_v3.prepare_output(tmp_path, identity, 1, 'archive_future_v2')
    archive, = tmp_path.glob('resume_archive_*')
    assert json.loads(log.read_text(encoding='utf-8')) == json.loads(phases.read_text(encoding='utf-8')) == {'step': 1}
    assert (archive / log.name).read_bytes() == (archive / phases.name).read_bytes() == original
    assert len(list(archive.glob('checkpoint-*'))) == 2
