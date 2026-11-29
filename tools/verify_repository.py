"""Verify repository community files, protected data digests, results schema, and zero hardcoding."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.reviewed_registry_v3 import validate_registry

RELEASE = ROOT / 'data/project2_release_v5_20261108/release'
RESULTS = ROOT / 'reports/latent_mopd_three_closeout_20261121/scores.json'
MATH500_SHA = '4a8ada6bff87e172a59d78467764e781ae92460a4c6a3ec23f11e99ecd97c04e'
BENCHMARKS = {'aime24', 'aime25', 'minerva', 'mbpp', 'mbpp_plus', 'lcb_easy', 'bbh', 'musr', 'gym'}

REQUIRED_FILES = (
    'LICENSE',
    'README.md',
    'README_ZH.md',
    'AGENTS.md',
    'CONTRIBUTING.md',
    'pyproject.toml',
    'Makefile',
    'requirements/cpu.txt',
    'requirements/cuda.txt',
    'scripts/quickstart.py',
    'scripts/prepare_latent_mopd_three.py',
    'scripts/evaluate_latent_mopd_three_dev.py',
    'scripts/score_code_local_v3.py',
    'scripts/continue_latent_mopd_three.py',
    'src/training/latent_mopd_three.py',
    'tests/test_latent_mopd_three.py',
)

FORBIDDEN_HARDCODED_PATTERNS = (
    'p2drive:',
    'mydrive:',
    '/content/project2',
    '/content/runs/',
    '/content/gh_credentials',
    '~/.config/opd',
    'C:/Users/Mr.Z',
    'D:/anaconda3',
    'kiro_ide_onboarding',
)

SCAN_DIRS = ('src', 'scripts', 'docs', 'requirements', 'configs', 'tools')
SCAN_ROOT_FILES = ('README.md', 'README_ZH.md', 'AGENTS.md', 'CONTRIBUTING.md', 'Makefile', 'pyproject.toml')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_digest(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'SHA-256 differs for {path.relative_to(ROOT)}')
    return actual


def verify_no_hardcoding():
    self_path = Path(__file__).resolve()
    candidates = [ROOT / name for name in SCAN_ROOT_FILES if (ROOT / name).is_file()]
    for folder in SCAN_DIRS:
        base = ROOT / folder
        if base.is_dir():
            candidates.extend(p for p in base.rglob('*') if p.is_file() and p.suffix in {'.py', '.md', '.txt', '.json', '.yml', '.yaml', '.sh'})
    violations = []
    for path in candidates:
        if path.resolve() == self_path:
            continue
        text = path.read_text(encoding='utf-8', errors='ignore')
        for pattern in FORBIDDEN_HARDCODED_PATTERNS:
            if pattern in text:
                violations.append(f'{path.relative_to(ROOT)} contains forbidden hardcoded token {pattern!r}')
    if violations:
        raise ValueError('Hardcoding check failed:\n  ' + '\n  '.join(violations))


def main():
    for required in REQUIRED_FILES:
        if not (ROOT / required).is_file():
            raise ValueError(f'Missing required repository file: {required}')

    verify_digest(ROOT / 'data/math/math500_test.jsonl', MATH500_SHA)

    manifest = read_json(RELEASE / 'manifest.json')
    for name in ('project2_math_dev.jsonl', 'project2_code_dev.jsonl'):
        if name not in manifest['approved_evaluation_files']:
            raise ValueError(f'{name} is outside the approved evaluation scope')
        meta = manifest['files'][name]
        verify_digest(RELEASE / name, meta['sha256'] if isinstance(meta, dict) else meta)

    code_dev = RELEASE / 'project2_code_dev.jsonl'
    rows = [json.loads(line) for line in code_dev.read_text(encoding='utf-8').splitlines() if line.strip()]
    registry = read_json(ROOT / 'data/evaluation/reviewed_comparators.json')
    validate_registry(rows, registry, digest(code_dev))

    scores = read_json(RESULTS)
    if scores['checkpoint_step'] != 70 or set(scores['benchmarks']) != BENCHMARKS:
        raise ValueError('The closing score record must describe step 70 and the nine benchmarks')

    verify_no_hardcoding()
    print('Verified community files, protected data, dev sets, Docker comparator registry, nine score records, and zero hardcoding.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(str(error)) from None
