"""Run identity: hard fields block resume, soft environment facts only warn.

Hard: config, data/audit/contract/tokenizer/source digests, the resolved
sampling contract, and the pinned torch/transformers/peft versions. Soft:
Python/platform/GPU/CUDA strings and the full dependency list.
"""
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import uuid
from pathlib import Path

from src.training.checkpoint_compat import compatible_checkpoint_lineage, compatible_checkpoint_sources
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
    tokenizer_cfg = Path(config['tokenizer_path'])
    tokenizer = tokenizer_cfg.resolve() if tokenizer_cfg.is_absolute() else (root / tokenizer_cfg).resolve()
    tokenizer_files = [p for p in tokenizer.rglob('*') if p.is_file() and '.cache' not in p.parts]
    if not tokenizer_files:
        raise ValueError('Empty tokenizer directory')
    tokenizer_base = root if tokenizer.is_relative_to(root) else tokenizer
    hard = {'config': {k: v for k, v in config.items() if k not in NON_IDENTITY_KEYS},
            'manifest_sha': sha(root / config['data_manifest']),
            'audit_sha': sha(root / config['tokenizer_audit']),
            'prompt_contract_sha': sha(root / 'configs/project2_prompt_contract.json'),
            'tokenizer_files': file_identity(tokenizer_files, tokenizer_base),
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
        before, after = saved['hard'], current['hard']
        differing = set(before) ^ set(after)
        differing.update(key for key in before.keys() & after.keys() if before[key] != after[key])
        if 'source_files' in differing and compatible_checkpoint_sources(before.get('source_files'), after.get('source_files')):
            differing.remove('source_files')
        if 'continuation' in differing and compatible_checkpoint_lineage(before.get('continuation'), after.get('continuation')):
            differing.remove('continuation')
        if differing:
            raise ValueError('Run identity mismatch (hard fields): ' + ', '.join(sorted(differing)))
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


def _stage_jsonl_temp(path, rows):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{time.time_ns()}.{uuid.uuid4().hex[:8]}.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return tmp


def _partition_metrics_history(log, resume_step, *, metrics_contract='contiguous'):
    """Validate metrics history up to resume_step and isolate any later/truncated tail.

    Contracts:
      - 'contiguous': requires metrics.jsonl with contiguous steps 1..resume_step when resume_step > 0
        (lines strictly after step == resume_step are treated as post-checkpoint tail).
      - 'monotonic': allows boundary/empty gaps (e.g. legacy opd_v3 where checkpoint is sealed
        before metrics flush), while still rejecting mid-history corruption and duplicate/decreasing steps.
    """
    if metrics_contract not in ('contiguous', 'monotonic'):
        raise ValueError(f'Unknown metrics_contract: {metrics_contract!r}')
    if not log.exists():
        if metrics_contract == 'contiguous' and resume_step > 0:
            raise ValueError(
                f'Missing metrics.jsonl for resume_step={resume_step} under contiguous metrics contract'
            )
        return [], False
    raw_lines = _read_physical_lines(log)
    if not raw_lines:
        if metrics_contract == 'contiguous' and resume_step > 0:
            raise ValueError(
                f'Empty metrics.jsonl for resume_step={resume_step} under contiguous metrics contract'
            )
        return [], False
    prefix = []
    last_step = 0
    for idx, line in enumerate(raw_lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            if last_step == resume_step:
                return prefix, True
            if metrics_contract == 'monotonic' and idx == len(raw_lines) and last_step == resume_step - 1:
                return prefix, True
            raise ValueError(
                f'Corrupted metrics.jsonl at line {idx} within resumed prefix 1..{resume_step}: {error}'
            ) from error
        step = row.get('step') if isinstance(row, dict) else None
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            if last_step == resume_step:
                return prefix, True
            raise ValueError(
                f'Invalid step in metrics.jsonl at line {idx} within resumed prefix 1..{resume_step}: {step!r}'
            )
        if step > resume_step:
            if metrics_contract == 'contiguous' and last_step != resume_step:
                raise ValueError(
                    f'Non-contiguous metrics.jsonl at line {idx}: expected step {last_step + 1} '
                    f'within resumed prefix 1..{resume_step}, got {step!r}'
                )
            return prefix, True
        if step <= last_step:
            raise ValueError(
                f'Non-monotonic metrics.jsonl at line {idx}: step {step} follows {last_step}'
            )
        if metrics_contract == 'contiguous':
            expected = last_step + 1
            if step != expected:
                raise ValueError(
                    f'Non-contiguous metrics.jsonl at line {idx}: expected step {expected} '
                    f'within resumed prefix 1..{resume_step}, got {step!r}'
                )
        prefix.append(row)
        last_step = step
    if metrics_contract == 'contiguous' and resume_step > 0 and last_step != resume_step:
        raise ValueError(
            f'Incomplete metrics.jsonl history: found steps 1..{last_step}, '
            f'expected contiguous 1..{resume_step}'
        )
    return prefix, False


def partition_phase_history(phase_log, resume_step):
    """Scan all physical lines of phase_metrics.jsonl, keeping valid events <= resume_step."""
    if not Path(phase_log).exists():
        return [], False, {'skipped_corrupt': 0, 'skipped_future': 0}
    raw_lines = _read_physical_lines(phase_log)
    if not raw_lines:
        return [], False, {'skipped_corrupt': 0, 'skipped_future': 0}
    kept = []
    skipped_corrupt = 0
    skipped_future = 0
    for line in raw_lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped_corrupt += 1
            continue
        step = row.get('step') if isinstance(row, dict) else None
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            skipped_corrupt += 1
            continue
        if step > resume_step:
            skipped_future += 1
            continue
        kept.append(row)
    stats = {'skipped_corrupt': skipped_corrupt, 'skipped_future': skipped_future}
    return kept, (skipped_corrupt > 0 or skipped_future > 0), stats


def prepare_output(out, identity, resume_step=None, policy='reject', *, metrics_contract='contiguous'):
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
        prefix_rows, has_later_metrics = _partition_metrics_history(
            log, resume_step, metrics_contract=metrics_contract
        )
        phase_prefix_rows, has_later_phase, phase_stats = partition_phase_history(phase_log, resume_step)
        if later or has_later_metrics or has_later_phase:
            if policy != 'archive_future_v2':
                raise ValueError('Later checkpoints/log steps require archive_future_v2')
            rewrite_metrics = log.exists() and (later or has_later_metrics)
            rewrite_phase = phase_log.exists() and (later or has_later_phase)
            metrics_tmp = None
            phase_tmp = None
            archive = None
            replaced_logs = []
            moved_checkpoints = []
            try:
                # Stage and verify replacement logs BEFORE archiving or mutating live paths.
                if rewrite_metrics:
                    metrics_tmp = _stage_jsonl_temp(log, prefix_rows)
                if rewrite_phase:
                    phase_tmp = _stage_jsonl_temp(phase_log, phase_prefix_rows)
                archive_dir = out / f'resume_archive_{time.time_ns()}_{uuid.uuid4().hex[:8]}'
                archive_dir.mkdir()
                archive = archive_dir
                if rewrite_metrics:
                    shutil.copy2(log, archive / log.name)
                if rewrite_phase:
                    shutil.copy2(phase_log, archive / phase_log.name)
                    if phase_stats['skipped_corrupt'] or phase_stats['skipped_future']:
                        write(archive / 'phase_metrics_rewind.json', {
                            'resume_step': resume_step,
                            'kept_events': len(phase_prefix_rows),
                            **phase_stats,
                        })
                if metrics_tmp is not None:
                    os.replace(metrics_tmp, log)
                    metrics_tmp = None
                    replaced_logs.append(log)
                if phase_tmp is not None:
                    os.replace(phase_tmp, phase_log)
                    phase_tmp = None
                    replaced_logs.append(phase_log)
                for p in later:
                    p.rename(archive / p.name)
                    moved_checkpoints.append(p)
            except Exception:
                if archive is not None and archive.is_dir():
                    for path in reversed(moved_checkpoints):
                        (archive / path.name).rename(path)
                    for path in reversed(replaced_logs):
                        os.replace(archive / path.name, path)
                    shutil.rmtree(archive)
                raise
            finally:
                if metrics_tmp is not None and metrics_tmp.exists():
                    metrics_tmp.unlink()
                if phase_tmp is not None and phase_tmp.exists():
                    phase_tmp.unlink()
    if warnings:
        write(out / ('resume_soft_differences_' + str(time.time_ns()) + '.json'),
              {'differing_soft_fields': warnings, 'policy': 'warn_only'})
    write(identity_path, identity)
    return warnings
