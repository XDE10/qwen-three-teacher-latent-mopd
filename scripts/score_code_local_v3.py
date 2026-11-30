#!/usr/bin/env python3
"""Score local dev candidates or official EvalPlus suites inside Docker sandboxes."""
import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.data.code_sandbox_v2 import DEFAULT_IMAGE
from src.evaluation.benchmark_inputs import read_jsonl, verify_official_code_benchmark
from src.evaluation.evalplus_v2 import (
    EVALPLUS_RESULTS_FILE,
    MAX_EVALPLUS_RESULTS_BYTES,
    SCORING_PROTOCOL_VERSION,
    summarize_eval_results,
)

ROOT = Path(__file__).resolve().parents[1]
CODE_DEV = 'data/project2_release_v5_20261108/release/project2_code_dev.jsonl'
REGISTRY = 'data/evaluation/reviewed_comparators.json'
CODE_DEV_PROTOCOL_VERSION = 'code-dev-docker-v2'
EVALPLUS_PROTOCOL_VERSION = SCORING_PROTOCOL_VERSION
OFFICIAL = {
    'humanevalplus': ('humaneval', 'data/code_benchmarks/official/HumanEvalPlus-v0.1.10.jsonl'),
    'mbppplus': ('mbpp', 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl'),
}
SUITES = ('code_dev', 'humanevalplus', 'mbppplus')
SAFE = re.compile(r'[^A-Za-z0-9_.-]')


class ScoreError(Exception):
    pass


def say(text):
    print(f'[score] {text}', flush=True)


def run(cmd, log=None, timeout=None, check=False):
    result = subprocess.run(
        cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True, timeout=timeout,
    )
    if log:
        Path(log).write_text(result.stdout, encoding='utf-8')
    if check and result.returncode:
        raise ScoreError(f'{" ".join(cmd[:4])} ... failed (exit {result.returncode}): {result.stdout.strip()[-800:]}')
    return result


def docker_ready(images):
    docker = shutil.which('docker')
    if not docker:
        raise ScoreError('docker is not on PATH; install Docker Engine or Docker Desktop to score code candidates.')
    info = run([docker, 'info', '--format', '{{.ServerVersion}}'], timeout=60)
    if info.returncode:
        raise ScoreError('Docker daemon is not reachable: ' + info.stdout.strip()[-400:])
    for label, image in images.items():
        if image and run([docker, 'image', 'inspect', image], timeout=60).returncode:
            raise ScoreError(
                f'{label} image {image} is not present locally (images are never pulled implicitly). '
                'Pull/build the image first; see docs/latent_mopd_three_final_evaluation.md.'
            )
    return info.stdout.strip()


def naming(source):
    path = Path(os.path.expanduser(source))
    parts = [p for p in path.parts if p not in ('', '/')]
    model = SAFE.sub('_', parts[-1]) if parts else 'candidates'
    return 'local', model


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_exact_evalplus_result(path):
    """Read one bounded regular result without following a replaceable pathname."""
    path = Path(path)
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode):
        raise ScoreError('EvalPlus result must be a regular file')
    if before.st_size <= 0 or before.st_size > MAX_EVALPLUS_RESULTS_BYTES:
        raise ScoreError('EvalPlus result violates the byte limit')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ScoreError('EvalPlus result changed during import')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read(MAX_EVALPLUS_RESULTS_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > MAX_EVALPLUS_RESULTS_BYTES:
        raise ScoreError('EvalPlus result violates the byte limit')
    try:
        document = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ScoreError(f'EvalPlus result is not valid JSON: {error}') from error
    if not isinstance(document, dict):
        raise ScoreError('EvalPlus result must be a JSON object')
    return document


@contextmanager
def score_lock(out):
    """Keep the lock file in place so all writers lock the same file."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.scores.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt

            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
                else:
                    break
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_suites(out):
    scores_path = out / 'scores.json'
    if not scores_path.is_file():
        return {}
    return json.loads(scores_path.read_text(encoding='utf-8')).get('suites', {})


def is_scored(entry):
    return isinstance(entry, dict) and entry.get('status') in ('scored', 'executed')


def result_name(suite, entry):
    path = entry.get('results_file', 'code_dev/student.json' if suite == 'code_dev' else None)
    if not isinstance(path, str):
        return None
    rel = Path(path)
    return rel.name if rel.parent == Path(suite) and rel.name else None


def reusable_artifacts(out, suite, entry):
    result = result_name(suite, entry)
    if result is None:
        return False
    try:
        candidate = out / 'candidates' / f'{suite}.candidates.jsonl'
        report = out / suite / result
        return (bool(entry.get('results_sha256'))
                and file_sha256(candidate) == entry['candidate_sha256']
                and file_sha256(report) == entry['results_sha256'])
    except OSError:
        return False


def publish_suite(out, suite, entry, *, expected=None, force=False, staging=None):
    """Merge one suite while holding the same lock as other readers and writers."""
    succeeded = is_scored(entry)
    with score_lock(out):
        suites = read_suites(out)
        previous = suites.get(suite)
        if is_scored(previous):
            if not succeeded:
                return False
            if not force and any(previous.get(key) != value for key, value in expected.items()):
                raise ScoreError(f'{suite}: another scorer published a conflicting score; use --force to replace it')
        payload = {
            'source': entry['source'],
            'scored_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'suites': {**suites, suite: entry},
        }
        if staging is None:
            write_scores_atomic(out / 'scores.json', payload)
        else:
            commit_suite_artifacts(out, suite, staging / 'candidates', staging / suite, payload)
    return True


def copy_suite_candidate(local_dir, target_dir, suite):
    """Copy one requested <suite>.candidates.jsonl atomically without touching other suites."""
    target_dir.mkdir(parents=True, exist_ok=True)
    src = Path(local_dir) / f'{suite}.candidates.jsonl'
    dst = target_dir / f'{suite}.candidates.jsonl'
    tmp = target_dir / f'.{suite}.candidates.{uuid.uuid4().hex}.tmp'
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dst


def write_scores_atomic(scores_path, payload):
    scores_path = Path(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = scores_path.with_name(f'.{scores_path.name}.{uuid.uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, scores_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def commit_suite_artifacts(out_dir, suite, staged_cand_dir, staged_suite_dir, scores_payload):
    """Commit candidate copy, suite output dir, and scores.json together with rollback on failure."""
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_dst = cand_dir / f'{suite}.candidates.jsonl'
    suite_dst = out_dir / suite
    scores_dst = out_dir / 'scores.json'

    stamp = uuid.uuid4().hex
    cand_backup = None
    suite_backup = None
    cand_created = False
    suite_promoted = False
    scores_tmp = out_dir / f'.scores.{stamp}.tmp'

    try:
        scores_tmp.write_text(json.dumps(scores_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if cand_dst.is_file():
            cand_backup = cand_dir / f'.backup-{suite}.candidates.{stamp}.tmp'
            shutil.copyfile(cand_dst, cand_backup)
        if staged_suite_dir.exists():
            if suite_dst.exists():
                suite_backup = out_dir / f'.backup-{suite}-{stamp}'
                suite_dst.rename(suite_backup)
            # Same-filesystem rename inside out_dir avoids shutil.move's partial copytree fallback.
            staged_suite_dir.rename(suite_dst)
            suite_promoted = True
        copy_suite_candidate(staged_cand_dir, cand_dir, suite)
        cand_created = True
        os.replace(scores_tmp, scores_dst)
    except Exception:
        if scores_tmp.exists():
            scores_tmp.unlink()
        if cand_created:
            if cand_backup is not None and cand_backup.is_file():
                os.replace(cand_backup, cand_dst)
            elif cand_dst.is_file():
                cand_dst.unlink()
        elif cand_backup is not None and cand_backup.is_file():
            cand_backup.unlink()
        if suite_backup is not None and suite_backup.exists():
            if suite_dst.exists():
                shutil.rmtree(suite_dst)
            suite_backup.rename(suite_dst)
        elif suite_promoted and suite_dst.exists():
            shutil.rmtree(suite_dst)
        raise
    else:
        if cand_backup is not None and cand_backup.is_file():
            cand_backup.unlink()
        if suite_backup is not None and suite_backup.exists():
            shutil.rmtree(suite_backup)


def _code_dev_worker_rel(registry_path):
    registry = json.loads(Path(registry_path).read_text(encoding='utf-8'))
    reviewed_v3 = any(isinstance(s, dict) and s.get('protocol_version') == 'review-v3' for s in registry.values())
    return 'scripts/code_eval_worker_v3.py' if reviewed_v3 else 'scripts/code_eval_worker_v2.py'


def suite_expected_identity(suite, candidate_path, *, code_image, evalplus_image, samples_per_task, root=None):
    base_root = Path(ROOT if root is None else root)
    cand_sha = file_sha256(candidate_path)
    if suite == 'code_dev':
        code_dev_path = base_root / CODE_DEV
        registry_path = base_root / REGISTRY
        if not code_dev_path.is_file():
            raise ScoreError(f'Missing required code_dev dataset: {code_dev_path}')
        if not registry_path.is_file():
            raise ScoreError(f'Missing required comparator registry: {registry_path}')
        worker_rel = _code_dev_worker_rel(registry_path)
        worker_path = base_root / worker_rel
        if not worker_path.is_file():
            raise ScoreError(f'Missing required code_dev worker script: {worker_path}')
        return {
            'scoring_protocol_version': CODE_DEV_PROTOCOL_VERSION,
            'candidate_sha256': cand_sha,
            'dataset_sha256': file_sha256(code_dev_path),
            'registry_sha256': file_sha256(registry_path),
            'worker_sha256': file_sha256(worker_path),
            'image_id': code_image or DEFAULT_IMAGE,
        }
    try:
        _, dataset_sha = verify_official_code_benchmark(suite, root=base_root)
    except FileNotFoundError:
        dataset_sha = None
    except ValueError as error:
        raise ScoreError(str(error)) from error
    return {
        'scoring_protocol_version': EVALPLUS_PROTOCOL_VERSION,
        'candidate_sha256': cand_sha,
        'samples_per_task': samples_per_task,
        'dataset_sha256': dataset_sha,
        'image_id': evalplus_image,
    }


def plan_suite_actions(local_dir, requested_suites, existing_suites, *,
                       out, code_image, evalplus_image, samples_per_task, force=False, root=None):
    """Pre-flight per-suite reuse and conflict check before any candidate copy or scoring."""
    base_root = ROOT if root is None else root
    local = Path(os.path.expanduser(local_dir))
    if not local.is_dir():
        raise ScoreError(f'Candidate folder not found: {local}')
    actions = {}
    conflicts = []
    for suite in requested_suites:
        cand = local / f'{suite}.candidates.jsonl'
        if not cand.is_file():
            actions[suite] = ('missing', None)
            continue
        if suite in OFFICIAL and not evalplus_image:
            actions[suite] = ('skip_no_image', None)
            continue
        expected = suite_expected_identity(
            suite, cand,
            code_image=code_image,
            evalplus_image=evalplus_image,
            samples_per_task=samples_per_task,
            root=base_root,
        )
        if suite in OFFICIAL and expected['dataset_sha256'] is None:
            actions[suite] = ('skip_no_dataset', expected)
            continue
        prev = existing_suites.get(suite)
        if is_scored(prev):
            if force:
                actions[suite] = ('score', expected)
                continue
            missing_keys = [k for k in expected if k not in prev]
            mismatched = [
                f'{k}: existing={prev.get(k)!r} vs requested={v!r}'
                for k, v in expected.items()
                if k in prev and prev.get(k) != v
            ]
            if not missing_keys and not mismatched:
                actions[suite] = ('reuse' if reusable_artifacts(out, suite, prev) else 'score', expected)
            else:
                reasons = []
                if missing_keys:
                    reasons.append('legacy record missing identity fields ' + ', '.join(missing_keys))
                if mismatched:
                    reasons.extend(mismatched)
                conflicts.append(
                    f'{suite}: existing scored record conflicts with current request ({"; ".join(reasons)}). '
                    'Pass --force to re-score this suite or specify a fresh --scores-root.'
                )
        else:
            actions[suite] = ('score', expected)
    return actions, conflicts


def score_code_dev(candidates, out, image):
    candidates = Path(candidates).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, '-m', 'scripts.evaluate_code_v2',
        '--mode', 'student',
        '--data', CODE_DEV,
        '--candidates', str(candidates),
        '--registry', REGISTRY,
        '--output-dir', str(out),
    ]
    if image:
        cmd += ['--image-id', image]
    result = run(cmd, log=out / 'evaluate.log', timeout=4 * 3600)
    report_path = out / 'student.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if 'results' not in report:
            return {
                'status': report.get('status') or 'failed',
                'category': report.get('category'),
                'error': report.get('error'),
                'exit_code': result.returncode,
                'log': 'code_dev/evaluate.log',
            }
    if result.returncode or not report_path.is_file():
        return {'status': 'failed', 'exit_code': result.returncode, 'log': 'code_dev/evaluate.log'}
    rows = {row['sample_id']: row for row in read_jsonl(ROOT / CODE_DEV)}
    statuses, by_interface = {}, {}
    for item in report['results']:
        statuses[item['status']] = statuses.get(item['status'], 0) + 1
        interface = rows[item['sample_id']]['interface']
        cell = by_interface.setdefault(interface, {'tasks': 0, 'passed': 0, 'blocked': 0})
        cell['tasks'] += 1
        cell['passed'] += item['status'] == 'passed'
        cell['blocked'] += item['status'] == 'blocked_after_review'
    total = len(report['results'])
    passed = statuses.get('passed', 0)
    blocked = statuses.get('blocked_after_review', 0)
    return {
        'status': 'scored',
        'protocol': report.get('protocol'),
        'tasks': total,
        'passed': passed,
        'blocked_after_review': blocked,
        'pass_rate': passed / total if total else None,
        'pass_rate_excluding_blocked': passed / (total - blocked) if total > blocked else None,
        'by_interface': by_interface,
        'status_counts': statuses,
        'dataset_sha256': report.get('data_sha256'),
        'registry_sha256': report.get('registry_sha256'),
        'worker_sha256': report.get('worker_sha256'),
        'image_id': report.get('image_id'),
        'results_file': 'code_dev/student.json',
        'note': 'internal dev with reviewed comparators; not official EvalPlus',
    }


def score_evalplus(suite, candidates, out, image, samples_per_task=1, root=None):
    candidates = Path(candidates).resolve()
    out = Path(out).resolve()
    base_root = ROOT if root is None else root
    dataset, _ = OFFICIAL[suite]
    try:
        official_path, _ = verify_official_code_benchmark(suite, root=base_root)
    except FileNotFoundError as error:
        return {'status': 'skipped', 'reason': str(error)}
    except ValueError as error:
        return {'status': 'failed', 'error': str(error)}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = [
        sys.executable, '-m', 'scripts.evaluate_evalplus_v2',
        '--dataset', dataset,
        '--predictions', str(candidates),
        '--output-dir', str(out),
        '--image-id', image,
        '--samples-per-task', str(samples_per_task),
        '--execute-docker',
    ]
    result = run(cmd, log=out / 'evaluate.log', timeout=4 * 3600)
    protocol = out / 'official_protocol.json'
    summary = {
        'status': 'failed' if result.returncode else 'executed',
        'exit_code': result.returncode,
        'scoring_protocol_version': EVALPLUS_PROTOCOL_VERSION,
        'samples_per_task': samples_per_task,
        'image_id': image,
        'log': f'{suite}/evaluate.log',
    }
    if protocol.is_file():
        identity = json.loads(protocol.read_text(encoding='utf-8'))
        summary.update(
            status=identity.get('status'),
            evalplus_exit_code=identity.get('exit_code'),
            dataset_sha256=identity.get('dataset_sha256'),
            resource_protocol=identity.get('resource_protocol', 'legacy-fixed-1g'),
            core_dump_limit_bytes=identity.get('core_dump_limit_bytes'),
        )
    result_path = out / EVALPLUS_RESULTS_FILE
    if os.path.lexists(result_path):
        expected_task_ids = [row['task_id'] for row in read_jsonl(official_path)]
        try:
            evaluated = read_exact_evalplus_result(result_path).get('eval')
            agg = summarize_eval_results(evaluated, expected_task_ids, samples_per_task=samples_per_task)
        except (OSError, ScoreError, ValueError) as error:
            summary.update(status='failed', error=str(error), results_file=f'{suite}/{EVALPLUS_RESULTS_FILE}')
        else:
            summary.update(results_file=f'{suite}/{EVALPLUS_RESULTS_FILE}', **agg)
    elif summary['status'] == 'executed':
        summary['status'] = 'executed_without_results_file'
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('sources', nargs='+', metavar='CANDIDATE_DIR',
                   help='Local directory containing <suite>.candidates.jsonl')
    p.add_argument('--suites', nargs='+', choices=SUITES, default=list(SUITES))
    p.add_argument('--code-image',
                   default=os.environ.get('LATENT_MOPD_CODE_IMAGE', os.environ.get('OPD_CODE_IMAGE')),
                   help='Internal sandbox Docker image ID (sha256:...); default: $LATENT_MOPD_CODE_IMAGE')
    p.add_argument('--evalplus-image',
                   default=os.environ.get('LATENT_MOPD_EVALPLUS_IMAGE', os.environ.get('OPD_EVALPLUS_IMAGE')),
                   help='EvalPlus v0.3.1 Docker image ID (sha256:...); default: $LATENT_MOPD_EVALPLUS_IMAGE')
    p.add_argument('--scores-root',
                   default=os.environ.get('LATENT_MOPD_SCORES_ROOT', os.environ.get('OPD_SCORES_ROOT', 'runs/scores')),
                   help='Output directory for scoring artifacts (default: runs/scores)')
    p.add_argument('--samples-per-task', type=int, default=1,
                   help='Candidates per task for EvalPlus suites (default: 1)')
    p.add_argument('--force', action='store_true', help='Re-score requested suites even if matching/conflicting scores exist')
    a = p.parse_args(argv)
    if a.samples_per_task < 1:
        p.error('--samples-per-task must be positive')
    for image in (a.code_image, a.evalplus_image):
        if image and not image.startswith('sha256:'):
            p.error(f'image IDs must start with sha256:, got {image!r}')
    wants_official = [s for s in a.suites if s in OFFICIAL]
    if a.samples_per_task > 1 and not wants_official:
        p.error('--samples-per-task > 1 is only supported for EvalPlus suites (humanevalplus, mbppplus)')
    if wants_official and not a.evalplus_image:
        say('no --evalplus-image: humanevalplus and mbppplus are skipped (build scripts/docker/evalplus-0.3.1.Dockerfile)')
    images = {
        'code sandbox': a.code_image or DEFAULT_IMAGE if 'code_dev' in a.suites else None,
        'EvalPlus': a.evalplus_image if wants_official else None,
    }
    try:
        say(f'Docker server {docker_ready(images)}; images present')
    except (ScoreError, subprocess.TimeoutExpired) as error:
        say(f'FAILED: {error}')
        return 2
    root, status = Path(os.path.expanduser(a.scores_root)).resolve(), 0
    for source in a.sources:
        group, model = naming(source)
        out = root / group / model
        try:
            with score_lock(out):
                actions, conflicts = plan_suite_actions(
                    source, a.suites, read_suites(out),
                    code_image=a.code_image,
                    evalplus_image=a.evalplus_image,
                    samples_per_task=a.samples_per_task,
                    force=a.force,
                    out=out,
                )
        except ScoreError as error:
            say(f'FAILED: {error}')
            status = 1
            continue
        if conflicts:
            for conflict in conflicts:
                say(f'CONFLICT ({source}): {conflict}')
            status = 1
            continue
        if all(act == 'missing' for act, _ in actions.values()):
            say(f'{source}: no requested <suite>.candidates.jsonl files found')
            status = 1
            continue
        if all(act == 'reuse' for act, _ in actions.values()):
            say(f'{source}: all requested suites already match verified scores in {out} (use --force to re-score)')
            continue
        local_dir = Path(os.path.expanduser(source))
        for suite in a.suites:
            action, expected = actions[suite]
            if action == 'reuse':
                say(f'{model}: {suite}: reused verified existing score')
                continue
            if action != 'score':
                entry = {'status': 'skipped', 'source': str(source)}
                if action == 'missing':
                    entry['status'] = 'no candidates'
                elif action == 'skip_no_image':
                    entry['reason'] = 'no EvalPlus image'
                else:
                    entry['reason'] = f'{OFFICIAL[suite][1]} missing; run python -m scripts.restore_official_benchmarks'
                publish_suite(out, suite, entry)
                say(f'{model}: {suite}: {entry.get("reason", entry["status"])}; run incomplete')
                status = 1
                continue
            with tempfile.TemporaryDirectory(prefix=f'.staging-{suite}-', dir=out) as staging_root:
                staging = Path(staging_root).resolve()
                staged_candidates = copy_suite_candidate(local_dir, staging / 'candidates', suite)
                staged_suite_dir = staging / suite
                staged_cand_sha = file_sha256(staged_candidates)
                if staged_cand_sha != expected['candidate_sha256']:
                    entry = {
                        'status': 'failed',
                        'error': (
                            f'Candidate file changed between preflight and staging for {suite}: '
                            f'preflight={expected["candidate_sha256"]} vs staged={staged_cand_sha}'
                        ),
                        'candidate_sha256': staged_cand_sha,
                    }
                else:
                    if suite == 'code_dev':
                        say(f'{model}: code_dev ...')
                        entry = score_code_dev(staged_candidates, staged_suite_dir, a.code_image)
                    else:
                        say(f'{model}: {suite} (n={a.samples_per_task}) ...')
                        entry = score_evalplus(
                            suite, staged_candidates, staged_suite_dir, a.evalplus_image,
                            samples_per_task=a.samples_per_task,
                        )
                    # Verify measured identity fields never disagree with preflight expectations;
                    # never overwrite mismatched actual measurements with preflight hashes.
                    mismatches = [
                        f'{k}: preflight={v!r} vs measured={entry[k]!r}'
                        for k, v in expected.items()
                        if k in entry and entry[k] is not None and entry[k] != v
                    ]
                    if mismatches:
                        entry['status'] = 'failed'
                        entry['error'] = (
                            f'Input/protocol identity changed during scoring for {suite}: '
                            + '; '.join(mismatches)
                        )
                    else:
                        for k, v in expected.items():
                            if entry.get(k) is None:
                                entry[k] = v
                entry['source'] = str(source)
                if is_scored(entry):
                    name = result_name(suite, entry)
                    if name is None or not (staged_suite_dir / name).is_file():
                        entry.update(status='failed', error='Scorer did not produce the expected result file')
                    else:
                        entry['results_sha256'] = file_sha256(staged_suite_dir / name)
                try:
                    published = publish_suite(out, suite, entry, expected=expected, force=a.force, staging=staging)
                except ScoreError as error:
                    say(f'CONFLICT ({source}): {error}')
                    status = 1
                    continue
                if published:
                    say(f'{model}: wrote {out / "scores.json"}')
                else:
                    say(
                        f'{model}: {suite}: re-scoring failed (status={entry.get("status")!r}); '
                        'preserving existing verified score, candidates, and artifacts'
                    )
                say(f'{model}: {suite}: {json.dumps(entry, ensure_ascii=False)[:300]}')
                if not is_scored(entry):
                    status = 1
    return status


if __name__ == '__main__':
    sys.exit(main())
