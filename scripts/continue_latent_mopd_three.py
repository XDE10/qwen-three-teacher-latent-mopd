"""Explicit derived continuation from a sealed checkpoint (e.g. step 62 -> 80).

Creates an independent derived run directory while preserving the parent
checkpoint, optimizer state, RNG state, and approved schedule prefix.
`--plan-only` works on CPU without torch or CUDA.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('math', 'code', 'logic')
DEFAULT_TARGET = 80
DEFAULT_PROMPTS_PER_STEP = 32


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    # Physical JSONL lines: str.splitlines() also splits Unicode separators
    # inside otherwise valid code prompts.
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def make_plan(manifest, target=DEFAULT_TARGET, prompts_per_step=DEFAULT_PROMPTS_PER_STEP):
    if min(target, prompts_per_step) < 1:
        raise ValueError('Continuation steps and prompts per step must be positive')
    manifest = Path(manifest)
    doc = json.loads(manifest.read_text(encoding='utf-8'))
    if not doc.get('approval', {}).get('approver'):
        raise ValueError('No approval record found in parent release manifest')
    prior_path = manifest.with_name('schedule.jsonl')
    schedule_meta = doc.get('files', {}).get('schedule.jsonl')
    expected_schedule_sha = schedule_meta['sha256'] if isinstance(schedule_meta, dict) else schedule_meta
    if not expected_schedule_sha or sha(prior_path) != expected_schedule_sha:
        raise ValueError('Schedule digest mismatch')
    prior_rows = read_rows(prior_path)
    protected_path = manifest.parent / doc['protected_dev_ids_file']
    if sha(protected_path) != doc['files'][protected_path.name]['sha256']:
        raise ValueError('Protected IDs digest mismatch')
    protected = set(json.loads(protected_path.read_text(encoding='utf-8'))['sample_ids'])
    pools, seen = {}, set()
    for domain in DOMAINS:
        path = manifest.with_name(f'{domain}_train.jsonl')
        if sha(path) != doc['files'][path.name]['sha256']:
            raise ValueError(f'Approved training pool digest mismatch: {domain}')
        rows = read_rows(path)
        for row in rows:
            sample = row['sample_id']
            if (row.get('training_approved') is not True
                    or row['domain'] != domain
                    or sample in seen
                    or sample in protected):
                raise ValueError('Unapproved, duplicate, or protected training row')
            seen.add(sample)
        pools[domain] = rows
    def plan_from_pools(steps, width):
        plan = []
        for step in range(1, steps + 1):
            domain = DOMAINS[(step - 1) % 3]
            offset = ((step - 1) // 3) * width
            rows = pools[domain][offset:offset + width]
            if len(rows) != width:
                raise ValueError(f'Insufficient approved rows in domain={domain} for step={step}')
            plan.append({'step': step, 'domain': domain, 'sample_ids': [r['sample_id'] for r in rows]})
        return plan

    release_width = doc.get('prompts_per_step', DEFAULT_PROMPTS_PER_STEP)
    if not prior_rows or prior_rows != plan_from_pools(len(prior_rows), release_width):
        raise ValueError('Continuation plan does not preserve the original schedule prefix')
    return plan_from_pools(target, prompts_per_step)


def serialize_plan(plan):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in plan).encode('utf-8')


def derive_hard(parent_hard, child_hard, lineage, output, target=DEFAULT_TARGET):
    from src.training.runtime_v3 import VERSION, check_identity

    expected = copy.deepcopy(parent_hard)
    expected.pop('continuation', None)
    expected['config']['steps'] = target
    expected['config']['output_dir'] = str(Path(output).resolve())
    try:
        check_identity({'schema': VERSION, 'hard': expected}, {'schema': VERSION, 'hard': child_hard})
    except ValueError as error:
        raise ValueError('Continuation changed more than declared steps and output directory') from error
    result = copy.deepcopy(child_hard)
    result['continuation'] = copy.deepcopy(lineage)
    return result


def parse_pin_steps(values):
    """Parse space- or comma-separated step numbers into a sorted unique tuple (pure stdlib)."""
    if not values:
        return ()
    if isinstance(values, (int, str)):
        values = [values]
    parsed = set()
    for item in values:
        if isinstance(item, bool):
            raise ValueError('Pin step must be an integer')
        if isinstance(item, int):
            if item < 1:
                raise ValueError(f'Pin step must be positive, got {item}')
            parsed.add(item)
            continue
        for token in str(item).split(','):
            token = token.strip()
            if not token:
                continue
            if not token.isdigit() or int(token) < 1:
                raise ValueError(f'Invalid pin step {token!r}; expected positive integer')
            parsed.add(int(token))
    return tuple(sorted(parsed))


def validate_parent_history_prefix(parent_history, plan, parent_step):
    """Validate contiguous parent metrics 1..parent_step even when parent ran past parent_step."""
    prefix = []
    with Path(parent_history).open(encoding='utf-8') as stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            if len(prefix) == parent_step:
                break
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f'Corrupted parent metrics.jsonl at line {line_no} within prefix 1..{parent_step}: {error}'
                ) from error
            step = row.get('step') if isinstance(row, dict) else None
            expected = len(prefix) + 1
            if not isinstance(step, int) or isinstance(step, bool) or step != expected:
                raise ValueError(
                    f'Parent history does not match contiguous steps 1..{parent_step} '
                    f'(line {line_no}: expected {expected}, got {step!r})'
                )
            prefix.append(row)
    if len(prefix) != parent_step:
        raise ValueError(
            f'Parent history does not cover completed parent step {parent_step} '
            f'(found steps 1..{len(prefix)})'
        )
    for row, planned in zip(prefix, plan[:parent_step], strict=True):
        if row['domain'] != planned['domain'] or row['sample_ids'] != planned['sample_ids'] or row['optimizer_updates'] != 1:
            raise ValueError('Parent history differs from the approved schedule')
    return prefix


def _write_bytes_atomic(path, data):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{time.time_ns()}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def copy_parent_telemetry_prefix(parent_dir, output_dir, prefix_rows, parent_step):
    """Copy strictly 1..parent_step metrics and <= parent_step phase_metrics atomically into the child run."""
    from src.training.runtime_v3 import partition_phase_history

    parent_dir = Path(parent_dir)
    output_dir = Path(output_dir)
    metrics_dst = output_dir / 'metrics.jsonl'
    if metrics_dst.exists():
        existing_prefix = []
        with metrics_dst.open(encoding='utf-8') as stream:
            for line_no, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                if len(existing_prefix) == parent_step:
                    break
                try:
                    existing_prefix.append(json.loads(raw))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f'Existing child metrics.jsonl is corrupted at line {line_no} within parent prefix 1..{parent_step}'
                    ) from error
        if existing_prefix != prefix_rows:
            raise ValueError(
                f'Existing child metrics.jsonl does not match validated parent prefix 1..{parent_step}'
            )
    else:
        metrics_bytes = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in prefix_rows).encode('utf-8')
        _write_bytes_atomic(metrics_dst, metrics_bytes)

    phase_src = parent_dir / 'phase_metrics.jsonl'
    phase_dst = output_dir / 'phase_metrics.jsonl'
    if not phase_dst.exists() and phase_src.is_file():
        kept_phase, _, _ = partition_phase_history(phase_src, parent_step)
        phase_bytes = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in kept_phase).encode('utf-8')
        _write_bytes_atomic(phase_dst, phase_bytes)


def segment_stops(parent_step, stop, checkpoint_every):
    """Fixed-budget save boundaries."""
    if checkpoint_every < 1 or stop <= parent_step:
        raise ValueError('Expected a positive checkpoint interval and a stop beyond parent_step')
    current = parent_step
    while current < stop:
        current = min((current // checkpoint_every + 1) * checkpoint_every, stop)
        yield current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=REPO_ROOT,
                        help='Repository root directory (default: current repository)')
    parser.add_argument('--manifest', type=Path,
                        default=Path('runs/latent_mopd_three/release/manifest.json'),
                        help='Path to approved release manifest.json')
    parser.add_argument('--parent-checkpoint', type=Path,
                        help='Sealed parent checkpoint directory (e.g. runs/formal/latent_mopd_three_latent/checkpoint-62)')
    parser.add_argument('--output-root', type=Path,
                        help='Independent output root for the derived run (e.g. runs/extended80)')
    parser.add_argument('--target-step', type=int, default=DEFAULT_TARGET)
    parser.add_argument('--stop-at-step', type=int)
    parser.add_argument('--checkpoint-every', type=int, default=5)
    parser.add_argument('--keep-checkpoints', type=int, default=2,
                        help='Number of latest sealed checkpoints to keep in rolling cleanup (default: 2)')
    parser.add_argument('--pin-steps', nargs='*', default=[],
                        help='Child step numbers to force-save and protect from rolling cleanup (comma or space separated)')
    parser.add_argument('--model-drive',
                        default=os.environ.get('LATENT_MOPD_MODEL_MIRROR', os.environ.get('OPD_MODEL_DRIVE', '')),
                        help='Optional rclone remote mirror for pinned weights (empty = Hugging Face)')
    parser.add_argument('--plan-only', action='store_true',
                        help='Validate release and output extended schedule metadata without GPU')
    parser.add_argument('--plan-output', type=Path)
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1:
        parser.error('Checkpoint interval must be positive')
    if args.keep_checkpoints < 1:
        parser.error('--keep-checkpoints must be positive')
    try:
        pin_steps = parse_pin_steps(args.pin_steps)
    except ValueError as error:
        parser.error(str(error))
    root = args.project_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else (root / args.manifest)
    stop = args.stop_at_step if args.stop_at_step is not None else args.target_step
    if args.plan_only:
        plan = make_plan(manifest, args.target_step)
        base_steps = min(len(read_rows(manifest.with_name('schedule.jsonl'))), len(plan))
        plan_bytes = serialize_plan(plan)
        if args.plan_output:
            _write_bytes_atomic(args.plan_output, plan_bytes)
        print(json.dumps({
            'approved_plan_steps': len(plan),
            'parent_prefix_steps': base_steps,
            'parent_prefix_preserved': True,
            'additional_prompt_positions': (args.target_step - base_steps) * DEFAULT_PROMPTS_PER_STEP,
            'schedule_sha256': hashlib.sha256(plan_bytes).hexdigest(),
        }))
        return 0
    if not args.parent_checkpoint or not args.output_root:
        parser.error('--parent-checkpoint and --output-root are required unless --plan-only is set')
    parent_path = args.parent_checkpoint.resolve()
    label = parent_path.name.removeprefix('checkpoint-')
    if not parent_path.name.startswith('checkpoint-') or not label.isdigit():
        parser.error('Expected a sealed parent checkpoint directory named checkpoint-<step>')
    parent_step = int(label)
    if not parent_step < stop <= args.target_step:
        parser.error('Explicit target and stop must be beyond the completed parent step')
    for step in pin_steps:
        if not (parent_step < step <= args.target_step):
            parser.error(f'Pinned step {step} must be within ({parent_step}, {args.target_step}]')
    output = args.output_root.resolve() / 'latent_mopd_three_latent'
    if output.is_relative_to(parent_path.parent) or parent_path.parent.is_relative_to(output):
        parser.error('Derived output must be independent of the parent checkpoint directory')

    sys.path.insert(0, str(root))
    from src.training import latent_mopd_three as trainer
    from src.training.runtime_v3 import build_identity, check_identity

    parent = json.loads((parent_path / 'run_identity.json').read_text(encoding='utf-8'))
    cfg = parent['hard']['config']
    if cfg['steps'] < parent_step or cfg['variant'] != 'latent':
        raise ValueError('Unexpected parent experiment configuration')
    if Path(cfg['data_manifest']).resolve() != manifest.resolve():
        raise ValueError('Parent data_manifest differs from --manifest')
    plan = make_plan(manifest, args.target_step, cfg['prompts'])
    plan_bytes = serialize_plan(plan)

    tokenizer, tokenizer_path, audit = trainer.tokenizer_audit(Path(cfg['tokenizer_path']).parent)
    current = build_identity(cfg, parent['hard']['generation'], root, sources=trainer.SOURCE_FILES)
    core_parent = copy.deepcopy(parent)
    prior = core_parent['hard'].pop('continuation', None)
    check_identity(core_parent, current)
    if prior:
        if (prior.get('schema') not in ('explicit-parent62-continuation-1', 'explicit-chain-continuation-1')
                or prior.get('target_step') != cfg['steps']
                or not prior.get('parent_step', parent_step) < parent_step):
            raise ValueError('Parent continuation lineage is inconsistent')
        prior_plan = make_plan(manifest, cfg['steps'], cfg['prompts'])
        prior_bytes = serialize_plan(prior_plan)
        if hashlib.sha256(prior_bytes).hexdigest() != prior.get('schedule_sha256'):
            raise ValueError('Parent continuation schedule differs')

    seal = trainer.verify_checkpoint_files(parent_path)
    schedule = trainer.read_schedule(manifest, tokenizer, args.target_step, cfg['prompts'])
    if [{'step': n, 'domain': domain, 'sample_ids': samples}
            for n, (domain, _, samples) in enumerate(schedule, 1)] != plan:
        raise ValueError('Rendered extension schedule differs from the validated plan')

    parent_history = parent_path.parent / 'metrics.jsonl'
    history_prefix = validate_parent_history_prefix(parent_history, plan, parent_step)

    lineage = {
        'schema': 'explicit-chain-continuation-1',
        'parent_checkpoint_manifest_sha256': seal,
        'parent_hard_sha256': hashlib.sha256(json.dumps(parent['hard'], sort_keys=True).encode('utf-8')).hexdigest(),
        'parent_step': parent_step,
        'target_step': args.target_step,
        'entrypoint_sha256': sha(Path(__file__)),
        'schedule_sha256': hashlib.sha256(plan_bytes).hexdigest(),
        'recipe': 'unchanged; teacher-local crossfade preserved; no optimizer or RNG reset',
    }
    original_latest = trainer.latest_resumable_checkpoint
    expected = copy.deepcopy(current)
    expected['hard']['config'].update(steps=args.target_step, output_dir=str(output.resolve()))
    expected['hard'] = derive_hard(parent['hard'], expected['hard'], lineage, output, args.target_step)

    # Read-only pre-flight validation of any existing child directory BEFORE writing anything.
    completed = parent_step
    saved_parent = None
    existing_schedule = output / 'extension_schedule.jsonl'
    if output.exists():
        if (output / 'run_identity.json').exists():
            check_identity(json.loads((output / 'run_identity.json').read_text(encoding='utf-8')), expected)
        if existing_schedule.exists() and sha(existing_schedule) != lineage['schedule_sha256']:
            raise ValueError('Existing extension_schedule.jsonl does not match requested continuation plan')
        if any(output.glob('checkpoint-*')):
            _, resumed = original_latest(output, expected)
            completed = resumed['step']
            del resumed
            trainer.verify_completed_pinned_checkpoints(output, pin_steps, completed, min_step=parent_step + 1)
    if completed > stop:
        raise ValueError('The derived run has already passed the requested stop')
    if completed == parent_step:
        saved_parent = trainer.restore_checkpoint(parent_path, parent, require_cuda=True)
        if saved_parent['step'] != parent_step or not saved_parent['cuda_rng']:
            raise ValueError('Missing final optimizer or CUDA RNG state')
        updates = (int(v['step'].item()) for v in saved_parent['optimizer']['state'].values())
        if max(updates, default=0) != parent_step:
            raise ValueError('Parent optimizer step differs')

    if args.plan_output:
        _write_bytes_atomic(args.plan_output, plan_bytes)
    output.mkdir(parents=True, exist_ok=True)
    copy_parent_telemetry_prefix(parent_path.parent, output, history_prefix, parent_step)
    if not existing_schedule.exists():
        _write_bytes_atomic(existing_schedule, plan_bytes)

    def child_identity(config, generation, project_root, sources):
        identity = build_identity(config, generation, project_root, sources=sources)
        identity['hard'] = derive_hard(parent['hard'], identity['hard'], lineage, output, args.target_step)
        return identity

    def resume_child_or_parent(folder, identity):
        nonlocal saved_parent
        if any(folder.glob('checkpoint-*')):
            return original_latest(folder, identity)
        if (folder / 'run_identity.json').exists():
            check_identity(json.loads((folder / 'run_identity.json').read_text(encoding='utf-8')), identity)
        print(json.dumps({'event': 'explicit_checkpoint_continuation',
                          'parent_step': parent_step, 'target': args.target_step,
                          'parent_seal': seal}), flush=True)
        saved = saved_parent
        saved_parent = None
        return parent_path, saved

    trainer.build_identity = child_identity
    trainer.latest_resumable_checkpoint = resume_child_or_parent

    run_args = argparse.Namespace(
        variant='latent', manifest=manifest, output_root=args.output_root.resolve(),
        seed=cfg['seed'], steps=args.target_step, prompts=cfg['prompts'],
        responses=cfg['responses'], rollout_batch=cfg['rollout_batch'],
        max_new_tokens=cfg['max_new_tokens'], model_drive=args.model_drive,
        resume=True, stop_at_step=stop, checkpoint_every=args.checkpoint_every,
        keep_checkpoints=args.keep_checkpoints, pin_steps=pin_steps, pin_min_step=parent_step + 1,
    )
    for boundary in segment_stops(completed, stop, args.checkpoint_every) if completed < stop else []:
        run_args.stop_at_step = boundary
        trainer.run(run_args, tokenizer, tokenizer_path, audit, schedule, audit.parent)
        gc.collect()
        if trainer.torch.cuda.is_available():
            trainer.torch.cuda.empty_cache()
    print(json.dumps({'event': 'continuation_segment_complete',
                      'step': stop, 'parent_step': parent_step}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
