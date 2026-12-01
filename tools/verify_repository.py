"""Verify repository community files, protected data digests, results schema, and zero hardcoding."""

import hashlib
import json
import math
import re
from pathlib import Path
import sys

_MODULE_ROOT = Path(__file__).resolve().parents[1]
ROOT = _MODULE_ROOT if (_MODULE_ROOT / 'pyproject.toml').is_file() else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_inputs import MATH500_SHA
from src.evaluation.reviewed_registry_v3 import validate_registry

RELEASE = ROOT / 'data/project2_release_v5_20261108/release'
RESULTS = ROOT / 'reports/latent_mopd_three_closeout_20261121/scores.json'
BENCHMARKS = {'aime24', 'aime25', 'minerva', 'mbpp', 'mbpp_plus', 'lcb_easy', 'bbh', 'musr', 'gym'}

REQUIRED_FILES = (
    'LICENSE',
    'README.md',
    'AGENTS.md',
    'docs/RESULTS.md',
    '.github/CONTRIBUTING.md',
    '.github/CODE_OF_CONDUCT.md',
    '.github/SECURITY.md',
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
SCAN_ROOT_FILES = (
    'README.md', 'AGENTS.md', 'Makefile', 'pyproject.toml',
    '.github/CONTRIBUTING.md', '.github/CODE_OF_CONDUCT.md', '.github/SECURITY.md',
)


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


SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _require_sha256(value, label):
    if not isinstance(value, str) or not SHA256_RE.match(value):
        raise ValueError(f'Invalid SHA-256 format for {label}: {value!r}')


def _require_int(value, label):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f'{label} must be an integer, got {value!r}')
    return value


def _require_pct(value, label):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not (0.0 <= float(value) <= 100.0):
        raise ValueError(f'Percentage out of [0, 100] for {label}: {value!r}')


def _exact_mcnemar_two_sided_p(only_a, only_b):
    total = only_a + only_b
    if total == 0:
        return 1.0
    m = min(only_a, only_b)
    tail = sum(math.comb(total, i) for i in range(m + 1))
    return min(1.0, 2.0 * tail / (2 ** total))


def _verify_paired_contingency(n, c60, c70, only60, only70, label):
    n = _require_int(n, f'{label}.n')
    c60 = _require_int(c60, f'{label}.correct_60')
    c70 = _require_int(c70, f'{label}.correct_70')
    only60 = _require_int(only60, f'{label}.only60')
    only70 = _require_int(only70, f'{label}.only70')
    if min(only60, only70) < 0:
        raise ValueError(f'{label} discordant counts must be non-negative')
    both_correct = c60 - only60
    if both_correct != c70 - only70:
        raise ValueError(f'{label} discordant pair counts do not match marginal counts')
    both_wrong = n - both_correct - only60 - only70
    if both_correct < 0 or both_wrong < 0:
        raise ValueError(
            f'{label} impossible 2x2 contingency table: '
            f'both_correct={both_correct}, only60={only60}, only70={only70}, both_wrong={both_wrong}'
        )


def verify_scores_record(scores):
    """Verify closing score schema, hash formats, count bounds, and derivable internal arithmetic."""
    if scores.get('checkpoint_step') != 70 or set(scores.get('benchmarks', {})) != BENCHMARKS:
        raise ValueError('The closing score record must describe step 70 and the nine benchmarks')
    _require_sha256(scores.get('checkpoint_manifest_sha256'), 'checkpoint_manifest_sha256')
    receipts = scores.get('source_receipts_sha256')
    if not isinstance(receipts, dict) or not receipts:
        raise ValueError('source_receipts_sha256 must be a non-empty mapping')
    for name, digest_hex in receipts.items():
        _require_sha256(digest_hex, f'source_receipts_sha256.{name}')

    dev = scores.get('dev')
    if not isinstance(dev, dict):
        raise ValueError('scores.json is missing dev section')
    small_n = _require_int(dev.get('small_per_task'), 'dev.small_per_task')
    if small_n <= 0:
        raise ValueError('dev.small_per_task must be a positive integer')
    small_ckpts = dev.get('small_per_checkpoint', {})
    if set(small_ckpts) != {'60', '70', '80'}:
        raise ValueError('dev.small_per_checkpoint must contain steps 60, 70, and 80')
    dev_domains = {'math_dev', 'code_dev', 'logic_dev'}
    for step_key, item in small_ckpts.items():
        correct = item.get('correct', {})
        truncated = item.get('truncated', {})
        if set(correct) != dev_domains or set(truncated) != dev_domains:
            raise ValueError(f'dev.small_per_checkpoint[{step_key}] missing required domains')
        for dom in dev_domains:
            c_val = _require_int(correct[dom], f'dev.small_per_checkpoint[{step_key}].correct.{dom}')
            t_val = _require_int(truncated[dom], f'dev.small_per_checkpoint[{step_key}].truncated.{dom}')
            if not (0 <= c_val <= small_n and 0 <= t_val <= small_n):
                raise ValueError(f'Out-of-range dev counts for step {step_key} domain {dom}')
        expected_macro = 100.0 * sum(correct.values()) / (len(dev_domains) * small_n)
        if not math.isclose(item['macro_pct'], expected_macro, abs_tol=1e-9):
            raise ValueError(f'dev macro_pct mismatch for step {step_key}')

    for block_name in ('math_256_reviewed', 'math_both_finished'):
        block = dev[block_name]
        n = _require_int(block['n'], f'dev.{block_name}.n')
        if n <= 0:
            raise ValueError(f'dev.{block_name}.n must be positive')
        c60 = _require_int(block['correct']['60'], f'dev.{block_name}.correct.60')
        c70 = _require_int(block['correct']['70'], f'dev.{block_name}.correct.70')
        t60 = _require_int(block['truncated']['60'], f'dev.{block_name}.truncated.60')
        t70 = _require_int(block['truncated']['70'], f'dev.{block_name}.truncated.70')
        if not (0 <= c60 <= n and 0 <= c70 <= n and 0 <= t60 <= n and 0 <= t70 <= n):
            raise ValueError(f'dev.{block_name} counts out of [0, {n}]')
        _verify_paired_contingency(n, c60, c70, block['only60'], block['only70'], f'dev.{block_name}')
        expected_delta = 100.0 * (c70 - c60) / n
        if not math.isclose(block['delta_70_minus_60_pp'], expected_delta, abs_tol=1e-9):
            raise ValueError(f'dev.{block_name} delta_70_minus_60_pp mismatch')
        lo, hi = block['paired_bootstrap95_pp']
        if not (lo <= expected_delta + 1e-9 and expected_delta <= hi + 1e-9):
            raise ValueError(f'dev.{block_name} delta outside reported bootstrap CI')
        expected_p = _exact_mcnemar_two_sided_p(block['only60'], block['only70'])
        if not math.isclose(block['mcnemar_exact_two_sided_p'], expected_p, abs_tol=1e-9):
            raise ValueError(
                f'dev.{block_name} McNemar p-value mismatch: '
                f'reported={block["mcnemar_exact_two_sided_p"]!r} vs exact={expected_p!r}'
            )

    for dom in ('code_dev', 'logic_dev'):
        block = dev['code_logic_128'][dom]
        n = _require_int(block['n'], f'dev.code_logic_128.{dom}.n')
        c60 = _require_int(block['correct_60'], f'dev.code_logic_128.{dom}.correct_60')
        c70 = _require_int(block['correct_70'], f'dev.code_logic_128.{dom}.correct_70')
        t60 = _require_int(block['truncated_60'], f'dev.code_logic_128.{dom}.truncated_60')
        t70 = _require_int(block['truncated_70'], f'dev.code_logic_128.{dom}.truncated_70')
        if n <= 0 or not (0 <= c60 <= n and 0 <= c70 <= n and 0 <= t60 <= n and 0 <= t70 <= n):
            raise ValueError(f'dev.code_logic_128.{dom} counts out of range')
        _verify_paired_contingency(n, c60, c70, block['only_60'], block['only_70'], f'dev.code_logic_128.{dom}')
        expected_delta = 100.0 * (c70 - c60) / n
        if not math.isclose(block['delta_70_minus_60_pp'], expected_delta, abs_tol=1e-9):
            raise ValueError(f'dev.code_logic_128.{dom} delta_70_minus_60_pp mismatch')
        lo, hi = block['paired_bootstrap95_pp']
        if not (lo <= expected_delta + 1e-9 and expected_delta <= hi + 1e-9):
            raise ValueError(f'dev.code_logic_128.{dom} delta outside reported bootstrap CI')

    for name, b in scores['benchmarks'].items():
        for field in ('paper_base_pct', 'paper_62_pct', 'local_70_original_pct', 'local_70_review_pct'):
            _require_pct(b[field], f'{name}.{field}')
        sq = _require_int(b['scored_questions'], f'benchmarks.{name}.scored_questions')
        sa = _require_int(b['scored_answers'], f'benchmarks.{name}.scored_answers')
        ga = _require_int(b['generated_answers'], f'benchmarks.{name}.generated_answers')
        ta = _require_int(b['truncated_answers'], f'benchmarks.{name}.truncated_answers')
        sampling = b['local_original_sampling']
        sn = _require_int(sampling['n'], f'benchmarks.{name}.local_original_sampling.n')
        ss = _require_int(sampling['samples'], f'benchmarks.{name}.local_original_sampling.samples')
        if sq <= 0 or sa <= 0 or ga < sa or not (0 <= ta <= ga):
            raise ValueError(f'benchmarks.{name} invalid question/answer/truncation counts')
        if sn * ss != ga:
            raise ValueError(f'benchmarks.{name} sampling n*samples != generated_answers')
        if sq * ss != sa:
            raise ValueError(f'benchmarks.{name} scored_questions*samples != scored_answers')
        if 'diagnostic_retest' in b:
            retest = b['diagnostic_retest']
            rn = _require_int(retest['n'], f'benchmarks.{name}.diagnostic_retest.n')
            rc = _require_int(retest['correct'], f'benchmarks.{name}.diagnostic_retest.correct')
            if rn != sa or not (0 <= rc <= rn):
                raise ValueError(f'benchmarks.{name}.diagnostic_retest invalid counts')
            expected_retest = 100.0 * rc / rn
            if not math.isclose(retest['score_pct'], expected_retest, abs_tol=1e-9):
                raise ValueError(f'benchmarks.{name}.diagnostic_retest score_pct mismatch')
        if 'local_fixture' in b:
            lf = b['local_fixture']
            lf_sq = _require_int(lf['scored_questions'], f'benchmarks.{name}.local_fixture.scored_questions')
            lf_fc = _require_int(lf['full_credit_n'], f'benchmarks.{name}.local_fixture.full_credit_n')
            if lf_sq != sq or not (0 <= lf_fc <= sq):
                raise ValueError(f'benchmarks.{name}.local_fixture invalid counts')
            expected_full = 100.0 * lf_fc / sq
            if not math.isclose(lf['full_credit_pct'], expected_full, abs_tol=1e-9):
                raise ValueError(f'benchmarks.{name}.local_fixture full_credit_pct mismatch')
            if not math.isclose(lf['full_credit_pct'] + lf['partial_credit_pp'], b['local_70_original_pct'], abs_tol=1e-9):
                raise ValueError(f'benchmarks.{name}.local_fixture full+partial != local_70_original_pct')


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
    with code_dev.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    registry = read_json(ROOT / 'data/evaluation/reviewed_comparators.json')
    validate_registry(rows, registry, digest(code_dev))

    scores = read_json(RESULTS)
    verify_scores_record(scores)

    verify_no_hardcoding()
    print('Verified community files, protected data, dev sets, Docker comparator registry, nine score records (schema & internal arithmetic), and zero hardcoding.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(str(error)) from None
