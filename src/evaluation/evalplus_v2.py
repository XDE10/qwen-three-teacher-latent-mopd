"""Official EvalPlus v0.3.1 adapter; no internal comparator substitution."""
from pathlib import Path
import json
from src.evaluation.code_v2 import extract_code

SCORING_PROTOCOL_VERSION = 'evalplus-docker-v3'
EVALPLUS_RESULTS_FILE = 'samples_eval_results.json'
MAX_EVALPLUS_RESULTS_BYTES = 64 * 1024 * 1024
MAX_EVALPLUS_LOG_BYTES = 1024 * 1024
EVALPLUS_RESULTS_TMPFS_SIZE = '128m'
EVALPLUS_RESULT_FRAME = b'\nOPD_EVALPLUS_RESULT_V3 '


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
    common = f"""import importlib.metadata as m
import ctypes
import errno
import json
import multiprocessing as mp
import os
import stat
import sys
import traceback

# Preserve one evaluator-parent-only output descriptor. Forked candidate workers
# lose it before Python code runs, and exec-based children cannot inherit it.
_result_fd = os.dup(1)
os.set_inheritable(_result_fd, False)
_devnull_fd = os.open(os.devnull, os.O_RDWR)
_log_fd = os.open('/tmp/evalplus-parent.log', os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
os.unlink('/tmp/evalplus-parent.log')
os.dup2(_log_fd, 1, inheritable=False)
os.dup2(_log_fd, 2, inheritable=False)

def _isolate_forked_child():
    try:
        for private_fd in (_result_fd, _log_fd):
            try:
                os.close(private_fd)
            except OSError as error:
                if error.errno != errno.EBADF:
                    os._exit(126)
        os.dup2(_devnull_fd, 1)
        os.dup2(_devnull_fd, 2)
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
        if os.getuid() != 65534 or os.getgid() != 65534:
            os._exit(126)
        with open('/proc/self/status', encoding='ascii') as status_file:
            status_fields = dict(
                line.split(':', 1) for line in status_file if ':' in line
            )
        if any(int(status_fields[name].strip(), 16) for name in ('CapPrm', 'CapEff', 'CapAmb')):
            os._exit(126)
    except BaseException:
        os._exit(126)

os.register_at_fork(after_in_child=_isolate_forked_child)
os.set_inheritable(1, False)
os.set_inheritable(2, False)
mp.set_start_method('fork', force=True)

import evalplus.evaluate as cli
import evalplus.eval as evaluator
assert m.version('evalplus')=='0.3.1'
# WSL's piped core handler can ignore RLIMIT_CORE. Disable dumping only for
# this evaluator and its forked children; never change host core_pattern.
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    raise OSError(ctypes.get_errno(), 'Could not disable evaluator core dumps')

def _export_log():
    sys.stdout.flush()
    sys.stderr.flush()
    os.lseek(_log_fd, 0, os.SEEK_SET)
    log = os.read(_log_fd, {MAX_EVALPLUS_LOG_BYTES} + 1)
    if len(log) > {MAX_EVALPLUS_LOG_BYTES}:
        log = log[:{MAX_EVALPLUS_LOG_BYTES}] + b'\\n[evalplus log truncated at 1 MiB]\\n'
    while log:
        written = os.write(_result_fd, log)
        log = log[written:]

def _export_result():
    path = '/results/{EVALPLUS_RESULTS_FILE}'
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError('EvalPlus result is not a regular file')
        if info.st_size <= 0 or info.st_size > {MAX_EVALPLUS_RESULTS_BYTES}:
            raise RuntimeError('EvalPlus result exceeds the byte limit')
        chunks = []
        remaining = {MAX_EVALPLUS_RESULTS_BYTES} + 1
        while remaining:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b''.join(chunks)
    finally:
        os.close(fd)
    if not data or len(data) > {MAX_EVALPLUS_RESULTS_BYTES}:
        raise RuntimeError('EvalPlus result exceeds the byte limit')
    document = json.loads(data.decode('utf-8'))
    if not isinstance(document, dict) or not isinstance(document.get('eval'), dict):
        raise RuntimeError('EvalPlus result has an invalid schema')
    _export_log()
    frame = {EVALPLUS_RESULT_FRAME!r} + str(len(data)).encode('ascii') + b'\\n' + data
    while frame:
        written = os.write(_result_fd, frame)
        frame = frame[written:]

def _run_and_export():
    try:
        try:
            cli.main()
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
        _export_result()
    except BaseException:
        traceback.print_exc()
        try:
            _export_log()
        except BaseException:
            pass
        os._exit(1)
    else:
        os._exit(0)
"""
    if memory_policy == 'legacy-fixed-1g':
        return common + '\n_run_and_export()\n'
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
_run_and_export()
"""

def docker_command(image, dataset, samples_file, official_file, docker='docker', memory_policy=DEFAULT_MEMORY_POLICY):
    if not image.startswith('sha256:') or dataset not in {'humaneval', 'mbpp'}:
        raise ValueError('Pin the official-evaluator Docker image ID and dataset')
    override = 'HUMANEVAL_OVERRIDE_PATH' if dataset == 'humaneval' else 'MBPP_OVERRIDE_PATH'
    entry = container_entry(memory_policy)
    # --pids-limit counts threads too: one BLAS/OpenMP thread per process and two evaluation workers
    # (matching --cpus 2) keep EvalPlus's worker processes well inside it.
    return [docker, 'run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL',
        '--cap-add', 'SETUID', '--cap-add', 'SETGID', '--security-opt', 'no-new-privileges',
        '--pids-limit', '128', '--memory', '6g', '--cpus', '2', '--ulimit', 'core=0:0',
        '--tmpfs', '/tmp:rw,nosuid,size=1g',
        '--tmpfs', f'/results:rw,nosuid,nodev,noexec,size={EVALPLUS_RESULTS_TMPFS_SIZE},mode=0700',
        '-e', 'HOME=/tmp', '-e', 'XDG_CACHE_HOME=/tmp', '-e', override + '=/dataset.jsonl',
        '-e', 'EVALPLUS_MAX_MEMORY_BYTES=1073741824',
        '-e', 'OPD_EVALPLUS_EXTRA_MEMORY_BYTES=1073741824',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
        '--mount', f'type=bind,source={Path(samples_file).resolve().as_posix()},target=/results/samples.jsonl,readonly',
        '--mount', f'type=bind,source={Path(official_file).resolve().as_posix()},target=/dataset.jsonl,readonly',
        '--entrypoint', 'python', image, '-c', entry, '--dataset', dataset, '--samples', '/results/samples.jsonl',
        '--parallel', '1']
