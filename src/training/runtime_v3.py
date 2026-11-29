"""Run identity: hard fields block resume, soft environment facts only warn.

Hard: config, data/audit/contract/tokenizer/source digests, the resolved
sampling contract, and the pinned torch/transformers/peft versions. Soft:
Python/platform/GPU/CUDA strings and the full dependency list.
"""
import importlib.metadata
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path

from src.training.runtime_v2 import REQUIRED, file_identity, read, sha, write

VERSION = 'opd-runtime-v3'
PINNED_PACKAGES = ('torch', 'transformers', 'peft')
SOURCES = ['src/training/opd_v3.py', 'src/training/runtime_v3.py',
           'src/training/rollout_v3.py', 'src/training/sampling_v2.py',
           'src/training/runtime_v2.py', 'src/losses/mopd_v3.py', 'src/teachers/opd_contract.py',
           'src/data/approved_training_inputs.py']
NON_IDENTITY_KEYS = {'resume_from_checkpoint', 'resume_policy'}


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_identity(config, generation, root, sources=SOURCES):
    root = Path(root).resolve()
    tokenizer = root / config['tokenizer_path']
    tokenizer_files = [p for p in tokenizer.rglob('*') if p.is_file() and '.cache' not in p.parts]
    if not tokenizer_files:
        raise ValueError('Empty tokenizer directory')
    hard = {'config': {k: v for k, v in config.items() if k not in NON_IDENTITY_KEYS},
            'manifest_sha': sha(root / config['data_manifest']),
            'audit_sha': sha(root / config['tokenizer_audit']),
            'prompt_contract_sha': sha(root / 'configs/project2_prompt_contract.json'),
            'tokenizer_files': file_identity(tokenizer_files, root),
            'source_files': file_identity([root / s for s in sources], root),
            'generation': generation,
            'pinned_packages': {name: package_version(name) for name in PINNED_PACKAGES}}
    soft = {'python': sys.version, 'platform': platform.platform(), 'runtime': runtime_facts(),
            'dependencies': dict(sorted((d.metadata['Name'].lower(), d.version)
                                        for d in importlib.metadata.distributions() if d.metadata['Name']))}
    return {'schema': VERSION, 'hard': hard, 'soft': soft}


def runtime_facts():
    try:
        import torch
    except ImportError:
        return {}
    cuda = torch.cuda.is_available()
    return {'torch_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version() if cuda else None,
            'gpu': torch.cuda.get_device_name(0) if cuda else None,
            'gpu_capability': list(torch.cuda.get_device_capability(0)) if cuda else None,
            'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if cuda else None}


def soft_differences(saved, current):
    keys = sorted(set(saved.get('soft', {})) | set(current.get('soft', {})))
    return [k for k in keys if saved.get('soft', {}).get(k) != current.get('soft', {}).get(k)]


def check_identity(saved, current):
    """Raise on any hard difference; return the names of differing soft facts."""
    if saved.get('schema') != VERSION or current.get('schema') != VERSION:
        raise ValueError('Run identity schema mismatch')
    if saved['hard'] != current['hard']:
        differing = sorted(k for k in set(saved['hard']) | set(current['hard'])
                           if saved['hard'].get(k) != current['hard'].get(k))
        raise ValueError('Run identity mismatch (hard fields): ' + ', '.join(differing))
    return soft_differences(saved, current)


def seal_checkpoint(path):
    path = Path(path)
    files = {p.relative_to(path).as_posix(): sha(p) for p in path.rglob('*')
             if p.is_file() and p.name != 'checkpoint_manifest.json'}
    if not REQUIRED <= files.keys():
        raise ValueError('Checkpoint missing required files')
    write(path / 'checkpoint_manifest.json', {'schema': VERSION, 'files': files})


def validate_checkpoint(path, identity):
    """Verify the closed file set and digests BEFORE any torch.load, then identity."""
    path = Path(path).resolve()
    document = read(path / 'checkpoint_manifest.json')
    files = document.get('files', {})
    if document.get('schema') != VERSION or not files or not REQUIRED <= files.keys():
        raise ValueError('Empty/incomplete checkpoint manifest')
    for name in files:
        relative = Path(name)
        if '\\' in name or relative.is_absolute() or ':' in name or '..' in relative.parts or relative.as_posix() != name:
            raise ValueError('Checkpoint path must be canonical relative path')
        raw = path / relative
        if not raw.resolve().is_relative_to(path) or raw.is_symlink() or any(p.is_symlink() for p in raw.parents if p != path):
            raise ValueError('Checkpoint path escapes root')
    actual = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file() and p.name != 'checkpoint_manifest.json'}
    if actual != set(files) or any(sha(path / n) != h for n, h in files.items()):
        raise ValueError('Checkpoint closed set or digest mismatch')
    return check_identity(read(path / 'run_identity.json'), identity)


def _read_physical_lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [line for line in stream if line.strip()]


def _write_jsonl_atomic(path, rows):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{time.time_ns()}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _partition_metrics_history(log, resume_step):
    """Validate contiguous metrics history 1..resume_step and isolate any later/truncated tail."""
    if not log.exists():
        return [], False
    raw_lines = _read_physical_lines(log)
    if not raw_lines:
        return [], False
    prefix = []
    for idx, line in enumerate(raw_lines, 1):
        if len(prefix) == resume_step:
            return prefix, True
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f'Corrupted metrics.jsonl at line {idx} within resumed prefix 1..{resume_step}: {error}'
            ) from error
        step = row.get('step') if isinstance(row, dict) else None
        expected = len(prefix) + 1
        if not isinstance(step, int) or isinstance(step, bool) or step != expected:
            raise ValueError(
                f'Non-contiguous metrics.jsonl at line {idx}: expected step {expected} '
                f'within resumed prefix 1..{resume_step}, got {step!r}'
            )
        prefix.append(row)
    if len(prefix) != resume_step:
        raise ValueError(
            f'Incomplete metrics.jsonl history: found steps 1..{len(prefix)}, '
            f'expected contiguous 1..{resume_step}'
        )
    return prefix, False


def _partition_phase_history(phase_log, resume_step):
    """Keep valid phase_metrics.jsonl events <= resume_step; flag any later/corrupt tail."""
    if not phase_log.exists():
        return [], False
    raw_lines = _read_physical_lines(phase_log)
    if not raw_lines:
        return [], False
    kept = []
    for line in raw_lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return kept, True
        step = row.get('step') if isinstance(row, dict) else None
        if not isinstance(step, int) or isinstance(step, bool) or step > resume_step:
            return kept, True
        kept.append(row)
    return kept, False


def prepare_output(out, identity, resume_step=None, policy='reject'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out / 'run_identity.json'
    warnings = check_identity(read(identity_path), identity) if identity_path.exists() else []
    checkpoints = [p for p in out.glob('checkpoint-*') if p.name.removeprefix('checkpoint-').isdigit()]
    log = out / 'metrics.jsonl'
    phase_log = out / 'phase_metrics.jsonl'
    if resume_step is None:
        has_log_lines = bool(_read_physical_lines(log)) if log.exists() else False
        if checkpoints or has_log_lines:
            raise ValueError('Existing run requires explicit resume or new output')
    else:
        later = [p for p in checkpoints if int(p.name.split('-')[-1]) > resume_step]
        prefix_rows, has_later_metrics = _partition_metrics_history(log, resume_step)
        phase_prefix_rows, has_later_phase = _partition_phase_history(phase_log, resume_step)
        if later or has_later_metrics or has_later_phase:
            if policy != 'archive_future_v2':
                raise ValueError('Later checkpoints/log steps require archive_future_v2')
            archive = out / f'resume_archive_{time.time_ns()}_{uuid.uuid4().hex[:8]}'
            archive.mkdir()
            for p in later:
                p.rename(archive / p.name)
            if log.exists() and (later or has_later_metrics):
                log.rename(archive / log.name)
                _write_jsonl_atomic(log, prefix_rows)
            if phase_log.exists() and (later or has_later_phase):
                phase_log.rename(archive / phase_log.name)
                _write_jsonl_atomic(phase_log, phase_prefix_rows)
    if warnings:
        write(out / ('resume_soft_differences_' + str(time.time_ns()) + '.json'),
              {'differing_soft_fields': warnings, 'policy': 'warn_only'})
    write(identity_path, identity)
    return warnings
