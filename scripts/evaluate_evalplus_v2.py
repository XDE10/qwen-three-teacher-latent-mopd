"""Prepare official full-solution JSONL and optionally invoke sealed Docker EvalPlus."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from src.evaluation.benchmark_inputs import read_jsonl, verify_official_code_benchmark
from src.evaluation.evalplus_v2 import (
    convert_predictions,
    docker_command,
    MAX_EVALPLUS_LOG_BYTES,
    EVALPLUS_RESULTS_FILE,
    EVALPLUS_RESULT_FRAME,
    MAX_EVALPLUS_RESULTS_BYTES,
    MEMORY_POLICIES,
    DEFAULT_MEMORY_POLICY,
    SCORING_PROTOCOL_VERSION,
    summarize_eval_results,
)
from src.data.code_sandbox_v2 import docker_binary
from src.training.runtime_v2 import sha, write


def _split_result_frame(output):
    raw = output.encode('utf-8') if isinstance(output, str) else output
    marker_at = raw.rfind(EVALPLUS_RESULT_FRAME)
    if marker_at < 0:
        raise ValueError('Evaluator did not return the trusted result frame')
    size_start = marker_at + len(EVALPLUS_RESULT_FRAME)
    size_end = raw.find(b'\n', size_start)
    if size_end < 0:
        raise ValueError('Evaluator returned a malformed result frame')
    encoded_size = raw[size_start:size_end]
    if not encoded_size.isdigit():
        raise ValueError('Evaluator returned a malformed result size')
    expected_size = int(encoded_size)
    result = raw[size_end + 1:]
    if expected_size <= 0 or expected_size > MAX_EVALPLUS_RESULTS_BYTES or len(result) != expected_size:
        raise ValueError('Evaluator result violates the byte limit')
    return raw[:marker_at], result


def _write_bytes_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_bounded_log(path, data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    if len(data) > MAX_EVALPLUS_LOG_BYTES:
        data = data[:MAX_EVALPLUS_LOG_BYTES] + b'\n[evalplus log truncated at 1 MiB]\n'
    Path(path).write_text(data.decode('utf-8', errors='replace'), encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['humaneval', 'mbpp'], required=True)
    p.add_argument('--predictions', required=True, help='JSONL task_id/text (plus sample_index when samples-per-task > 1)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--image-id', required=True, help='prebuilt image sha256 with evalplus==0.3.1; never auto pull')
    p.add_argument('--samples-per-task', type=int, default=1, help='Candidates per task (default: 1)')
    p.add_argument('--execute-docker', action='store_true')
    p.add_argument('--memory-policy', choices=MEMORY_POLICIES, default=DEFAULT_MEMORY_POLICY)
    a = p.parse_args(argv)
    if a.samples_per_task < 1:
        p.error('--samples-per-task must be positive')
    official, dataset_sha = verify_official_code_benchmark(a.dataset)
    tasks = read_jsonl(official)
    predictions = read_jsonl(a.predictions)
    samples = convert_predictions(predictions, tasks, samples_per_task=a.samples_per_task)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'samples.jsonl'
    with destination.open('x', encoding='utf-8') as f:
        f.write(''.join(json.dumps(s) + '\n' for s in samples))
    command = docker_command(
        a.image_id, a.dataset, destination, official, docker_binary(), memory_policy=a.memory_policy
    )
    identity = {'protocol': 'official-evalplus-v0.3.1', 'scoring_protocol_version': SCORING_PROTOCOL_VERSION,
        'samples_per_task': a.samples_per_task, 'dataset_sha256': dataset_sha,
        'resource_protocol': a.memory_policy, 'core_dump_limit_bytes': 0, 'evaluator_dumpable': False,
        'extra_virtual_memory_budget_bytes': 1073741824 if a.memory_policy == DEFAULT_MEMORY_POLICY else None,
        'comparability_note': 'Resource policy differs from legacy runs; do not silently pool results.',
        'samples_sha256': sha(destination), 'command': command, 'task_ids': [t['task_id'] for t in tasks],
        'status': '未验证', 'scores_separate_from_internal_dev': True}
    exit_code = 0
    if a.execute_docker:
        subprocess.run([docker_binary(), 'image', 'inspect', a.image_id], check=True, stdout=subprocess.PIPE)
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log_output = completed.stdout
        exit_code = completed.returncode
        if completed.returncode == 0:
            try:
                log_output, result_bytes = _split_result_frame(completed.stdout)
                document = json.loads(result_bytes.decode('utf-8'))
                summarize_eval_results(
                    document.get('eval') if isinstance(document, dict) else None,
                    [task['task_id'] for task in tasks],
                    samples_per_task=a.samples_per_task,
                )
                _write_bytes_atomic(out / EVALPLUS_RESULTS_FILE, result_bytes)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                exit_code = 1
                identity.update(status='failed', error=str(error))
            else:
                identity.update(status='executed', results_file=EVALPLUS_RESULTS_FILE)
        else:
            identity['status'] = 'failed'
        _write_bounded_log(out / 'evalplus.log', log_output)
        identity.update(exit_code=exit_code, evaluator_exit_code=completed.returncode)
    write(out / 'official_protocol.json', identity)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
