"""Prepare official full-solution JSONL and optionally invoke sealed Docker EvalPlus."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from src.evaluation.benchmark_inputs import read_jsonl, verify_official_code_benchmark
from src.evaluation.evalplus_v2 import (
    convert_predictions,
    docker_command,
    MEMORY_POLICIES,
    DEFAULT_MEMORY_POLICY,
    SCORING_PROTOCOL_VERSION,
)
from src.data.code_sandbox_v2 import docker_binary
from src.training.runtime_v2 import sha, write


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
    command = docker_command(a.image_id, a.dataset, out, official, docker_binary(), memory_policy=a.memory_policy)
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
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / 'evalplus.log').write_text(completed.stdout, encoding='utf-8')
        identity.update(exit_code=completed.returncode, status='executed' if completed.returncode == 0 else 'failed')
        exit_code = completed.returncode
    write(out / 'official_protocol.json', identity)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
