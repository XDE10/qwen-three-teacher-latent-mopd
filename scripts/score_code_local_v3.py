#!/usr/bin/env python3
"""Score local dev candidates or official EvalPlus suites inside Docker sandboxes."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.data.code_sandbox_v2 import DEFAULT_IMAGE

ROOT = Path(__file__).resolve().parents[1]
CODE_DEV = 'data/project2_release_v5_20261108/release/project2_code_dev.jsonl'
REGISTRY = 'data/evaluation/reviewed_comparators.json'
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


def copy_local_candidates(source, target):
    """Copy <suite>.candidates.jsonl from a local evaluation folder."""
    target.mkdir(parents=True, exist_ok=True)
    local = Path(os.path.expanduser(source))
    if not local.is_dir():
        raise ScoreError(f'Candidate folder not found: {local}')
    found = []
    for suite in SUITES:
        name = f'{suite}.candidates.jsonl'
        if (local / name).is_file():
            shutil.copyfile(local / name, target / name)
            found.append(suite)
    return found


def score_code_dev(candidates, out, image):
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
    if result.returncode or not report_path.is_file():
        return {'status': 'failed', 'exit_code': result.returncode, 'log': 'code_dev/evaluate.log'}
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if 'results' not in report:
        return {'status': report.get('status'), 'category': report.get('category'), 'error': report.get('error')}
    rows = {
        json.loads(line)['sample_id']: json.loads(line)
        for line in (ROOT / CODE_DEV).read_text(encoding='utf-8').splitlines()
        if line.strip()
    }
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
        'image_id': report.get('image_id'),
        'note': 'internal dev with reviewed comparators; not official EvalPlus',
    }


def score_evalplus(suite, candidates, out, image):
    dataset, official = OFFICIAL[suite]
    if not (ROOT / official).is_file():
        return {'status': 'skipped', 'reason': f'{official} missing; run python -m scripts.restore_official_benchmarks'}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if os.name != 'nt':
        out.chmod(0o777)
    cmd = [
        sys.executable, '-m', 'scripts.evaluate_evalplus_v2',
        '--dataset', dataset,
        '--predictions', str(candidates),
        '--output-dir', str(out),
        '--image-id', image,
        '--execute-docker',
    ]
    result = run(cmd, log=out / 'evaluate.log', timeout=4 * 3600)
    protocol = out / 'official_protocol.json'
    summary = {
        'status': 'failed' if result.returncode else 'executed',
        'exit_code': result.returncode,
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
    found = sorted(out.glob('*eval_results.json'))
    if found:
        evaluated = json.loads(found[0].read_text(encoding='utf-8')).get('eval', {})
        tasks = len(evaluated)
        base = sum(1 for runs in evaluated.values() if runs and runs[0].get('base_status') == 'pass')
        plus = sum(
            1 for runs in evaluated.values()
            if runs and runs[0].get('base_status') == 'pass' and runs[0].get('plus_status') == 'pass'
        )
        summary.update(
            results_file=f'{suite}/{found[0].name}',
            tasks=tasks,
            pass_at_1_base=base / tasks if tasks else None,
            pass_at_1_plus=plus / tasks if tasks else None,
        )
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
    p.add_argument('--force', action='store_true', help='Re-score even if scores.json already exists')
    a = p.parse_args(argv)
    for image in (a.code_image, a.evalplus_image):
        if image and not image.startswith('sha256:'):
            p.error(f'image IDs must start with sha256:, got {image!r}')
    wants_official = [s for s in a.suites if s in OFFICIAL]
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
    root, status = Path(os.path.expanduser(a.scores_root)), 0
    for source in a.sources:
        group, model = naming(source)
        out = root / group / model
        if (out / 'scores.json').is_file() and not a.force:
            say(f'{source}: already scored in {out} (use --force to score again)')
            continue
        try:
            found = copy_local_candidates(source, out / 'candidates')
        except ScoreError as error:
            say(f'FAILED: {error}')
            status = 1
            continue
        if not found:
            say(f'{source}: no <suite>.candidates.jsonl files found')
            status = 1
            continue
        existing_scores = (
            json.loads((out / 'scores.json').read_text(encoding='utf-8'))
            if (out / 'scores.json').is_file() else {}
        )
        scores = {
            'source': str(source),
            'scored_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'suites': existing_scores.get('suites', {}),
        }
        for suite in a.suites:
            candidates = out / 'candidates' / f'{suite}.candidates.jsonl'
            if suite not in found:
                scores['suites'][suite] = {'status': 'no candidates'}
            elif suite == 'code_dev':
                say(f'{model}: code_dev ...')
                scores['suites'][suite] = score_code_dev(candidates, out / 'code_dev', a.code_image)
            elif not a.evalplus_image:
                scores['suites'][suite] = {'status': 'skipped', 'reason': 'no EvalPlus image'}
            else:
                say(f'{model}: {suite} ...')
                scores['suites'][suite] = score_evalplus(suite, candidates, out / suite, a.evalplus_image)
            say(f'{model}: {suite}: {json.dumps(scores["suites"][suite], ensure_ascii=False)[:300]}')
            if scores['suites'][suite].get('status') == 'failed':
                status = 1
        (out / 'scores.json').write_text(json.dumps(scores, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        say(f'{model}: wrote {out / "scores.json"}')
    return status


if __name__ == '__main__':
    sys.exit(main())
