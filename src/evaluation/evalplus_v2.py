"""Official EvalPlus v0.3.1 adapter; no internal comparator substitution."""
from pathlib import Path
import json
from src.evaluation.code_v2 import extract_code

SCORING_PROTOCOL_VERSION = 'evalplus-docker-v2'


def _is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def convert_predictions(predictions, tasks, samples_per_task=1):
    if not _is_strict_int(samples_per_task) or samples_per_task < 1:
        raise ValueError('samples_per_task must be a positive integer')
    expected = {r['task_id'] for r in tasks}

    # 'solution' is a complete program; never append official reference code/tests.
    def safe_extract(text):
        try:
            return extract_code(text)
        except Exception:
            return text

    if samples_per_task == 1:
        if len({r['task_id'] for r in predictions}) != len(predictions):
            raise ValueError('pass@1 requires one candidate per task')
        if {r['task_id'] for r in predictions} != expected:
            raise ValueError('Official task ID set mismatch')
        for row in predictions:
            if 'sample_index' in row and (not _is_strict_int(row['sample_index']) or row['sample_index'] != 0):
                raise ValueError(f"Single-sample mode requires sample_index=0 for {row['task_id']}")
        return [{'task_id': r['task_id'], 'solution': safe_extract(r['text'])} for r in predictions]

    by_task = {}
    for row in predictions:
        task_id = row.get('task_id')
        if task_id not in expected:
            raise ValueError(f'Unexpected official task ID: {task_id!r}')
        idx = row.get('sample_index')
        if not _is_strict_int(idx) or not (0 <= idx < samples_per_task):
            raise ValueError(f'Multi-sample mode requires integer sample_index in 0..{samples_per_task - 1} for {task_id}')
        bucket = by_task.setdefault(task_id, {})
        if idx in bucket:
            raise ValueError(f'Duplicate sample_index={idx} for {task_id}')
        bucket[idx] = row

    if set(by_task) != expected:
        raise ValueError('Official task ID set mismatch')
    expected_indices = set(range(samples_per_task))
    converted = []
    for task in tasks:
        task_id = task['task_id']
        bucket = by_task[task_id]
        if set(bucket) != expected_indices:
            raise ValueError(
                f'Task {task_id} has incomplete sample_index set {sorted(bucket)}; expected 0..{samples_per_task - 1}'
            )
        for idx in range(samples_per_task):
            converted.append({'task_id': task_id, 'solution': safe_extract(bucket[idx]['text'])})
    return converted


def summarize_eval_results(evaluated, expected_task_ids, samples_per_task=1):
    if not _is_strict_int(samples_per_task) or samples_per_task < 1:
        raise ValueError('samples_per_task must be a positive integer')
    if not isinstance(evaluated, dict):
        raise ValueError('EvalPlus eval payload must be a JSON object')
    expected = set(expected_task_ids)
    actual = set(evaluated)
    if actual != expected:
        missing = len(expected - actual)
        extra = len(actual - expected)
        raise ValueError(f'EvalPlus results task ID set mismatch (missing={missing}, extra={extra})')
    base_passed = 0
    plus_passed = 0
    total_candidates = 0
    for task_id in expected:
        runs = evaluated[task_id]
        if not isinstance(runs, list) or len(runs) != samples_per_task:
            got = len(runs) if isinstance(runs, list) else type(runs).__name__
            raise ValueError(f'Task {task_id} returned {got} candidates; expected {samples_per_task}')
        for run in runs:
            if not isinstance(run, dict):
                raise ValueError(f'Invalid candidate result entry for {task_id}')
            total_candidates += 1
            base_ok = run.get('base_status') == 'pass'
            if base_ok:
                base_passed += 1
                if run.get('plus_status') == 'pass':
                    plus_passed += 1
    tasks = len(expected)
    return {
        'tasks': tasks,
        'samples_per_task': samples_per_task,
        'total_candidates': total_candidates,
        'base_passed': base_passed,
        'plus_passed': plus_passed,
        'pass_at_1_base': base_passed / total_candidates if total_candidates else None,
        'pass_at_1_plus': plus_passed / total_candidates if total_candidates else None,
    }


MEMORY_POLICIES = ('vms-headroom-v1', 'legacy-fixed-1g')
DEFAULT_MEMORY_POLICY = MEMORY_POLICIES[0]


def container_entry(memory_policy=DEFAULT_MEMORY_POLICY):
    """Versioned resource policy; official tests and scoring are unchanged."""
    if memory_policy not in MEMORY_POLICIES:
        raise ValueError('Unknown EvalPlus memory policy')
    common = """import importlib.metadata as m
import ctypes
import os
import evalplus.evaluate as cli
import evalplus.eval as evaluator
assert m.version('evalplus')=='0.3.1'
# WSL's piped core handler can ignore RLIMIT_CORE. Disable dumping only for
# this evaluator and its forked children; never change host core_pattern.
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    raise OSError(ctypes.get_errno(), 'Could not disable evaluator core dumps')
"""
    if memory_policy == 'legacy-fixed-1g':
        return common + '\ncli.main()\n'
    return common + """
def memory_with_headroom():
    # Called inside each evaluation child, AFTER datasets/imports were inherited.
    # Lowering RLIMIT_AS below inherited VMS prevents even stack growth.
    with open('/proc/self/statm', encoding='ascii') as statm:
        baseline = int(statm.read().split()[0]) * os.sysconf('SC_PAGE_SIZE')
    headroom = int(os.environ['OPD_EVALPLUS_EXTRA_MEMORY_BYTES'])
    if headroom <= 0:
        raise ValueError('EvalPlus extra memory budget must be positive')
    return baseline + headroom

evaluator.query_maximum_memory_bytes = memory_with_headroom
cli.main()
"""

def docker_command(image, dataset, samples_dir, official_file, docker='docker', memory_policy=DEFAULT_MEMORY_POLICY):
    if not image.startswith('sha256:') or dataset not in {'humaneval', 'mbpp'}:
        raise ValueError('Pin the official-evaluator Docker image ID and dataset')
    override = 'HUMANEVAL_OVERRIDE_PATH' if dataset == 'humaneval' else 'MBPP_OVERRIDE_PATH'
    entry = container_entry(memory_policy)
    # --pids-limit counts threads too: one BLAS/OpenMP thread per process and two evaluation workers
    # (matching --cpus 2) keep EvalPlus's worker processes well inside it.
    return [docker, 'run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL',
        '--security-opt', 'no-new-privileges', '--pids-limit', '128', '--memory', '6g', '--cpus', '2',
        '--ulimit', 'core=0:0', '--user', '65534:65534', '--tmpfs', '/tmp:rw,nosuid,size=1g',
        '-e', 'HOME=/tmp', '-e', 'XDG_CACHE_HOME=/tmp', '-e', override + '=/dataset.jsonl',
        '-e', 'EVALPLUS_MAX_MEMORY_BYTES=1073741824',
        '-e', 'OPD_EVALPLUS_EXTRA_MEMORY_BYTES=1073741824',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
        '--mount', f'type=bind,source={Path(samples_dir).resolve().as_posix()},target=/results',
        '--mount', f'type=bind,source={Path(official_file).resolve().as_posix()},target=/dataset.jsonl,readonly',
        '--entrypoint', 'python', image, '-c', entry, '--dataset', dataset, '--samples', '/results/samples.jsonl',
        '--parallel', '1']
