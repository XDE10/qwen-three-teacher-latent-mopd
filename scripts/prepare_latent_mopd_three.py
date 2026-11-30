"""Build a reviewable, source-pinned three-domain Latent-MOPD prompt release."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from src.data.decontamination_v5 import ProtectedIndex, strip_code_boilerplate, words
from src.evaluation.benchmark_inputs import MATH500_SHA, OFFICIAL_CODE
from src.training.latent_mopd_three import (
    DOMAINS, MAX_PROMPT, PROMPTS, STEPS, STUDENT, build_schedule, render_prefix,
)
from src.training.runtime_v2 import read, sha, write

ROOT = Path('runs/latent_mopd_three')
V5 = Path('data/project2_release_v5_20261108/release')
POOL = 5952
DATASETS = {
    'dapo': ('BytedTsinghua-SIA/DAPO-Math-17k', '65877096c24ffa7abc4e4fa5edb95cf3413a5674'),
    'ocr': ('nvidia/OpenCodeReasoning', '20a1ca19c0d050fe9057fc08339d6b370ec1c67a'),
    'aime24': ('math-ai/aime24', '83a7f387baaa524a8bda0022eac0541582297103'),
    'aime25': ('math-ai/aime25', '563bb8404243c5f09de6ec262f2db674fe5bce9b'),
    'minerva': ('math-ai/minervamath', 'ee46ddc498933b1977577953250ca5c66be64f96'),
    'lcb': ('livecodebench/code_generation_lite', '0fe84c3912ea0c4d4a78037083943e8f0c4dd505'),
}
# Verified upstream SHA-256 digests for every pinned dataset file above.
SOURCE_SHA256 = {
    ('dapo', 'data/dapo-math-17k.parquet'): '534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941',
    ('ocr', 'split_0/train-00000-of-00030.parquet'): 'e4f4ee6da02d2b590e4746056e23c3ebabba638f1033a7263530a399938513f2',
    ('ocr', 'split_0/train-00001-of-00030.parquet'): '24a8fdceb592629f89adb1dcba09aed7de6d1250177f6adeab609161e177b933',
    ('ocr', 'split_0/train-00002-of-00030.parquet'): '6d06053ed76be49bb7442ca292321438cb82c619783154f9accffa8af75655cc',
    ('aime24', 'test-00000-of-00001.parquet'): '2602156eb2a0ab64393dc46617a3bfee3451ae3c985a7ea6ac2b55436e094a38',
    ('aime25', 'test.jsonl'): 'b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331',
    ('minerva', 'test.jsonl'): 'e04ec2bc1d8f80a0091b4b1989f1ffb366f3583f5bae381546a066d4ccc26e3d',
    ('lcb', 'test.jsonl'): '2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f',
    ('lcb', 'test2.jsonl'): '095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3',
    ('lcb', 'test3.jsonl'): '28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79',
    ('lcb', 'test4.jsonl'): 'd711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da',
    ('lcb', 'test5.jsonl'): '7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214',
    ('lcb', 'test6.jsonl'): 'bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5',
}
CONNECT_TIMEOUT_SECONDS = 20
MAX_TRANSFER_SECONDS = 1800
MIN_SPEED_BYTES = 1024
MIN_SPEED_SECONDS = 120
# Independent task selection. The authors' frozen GYM registry was not released.
LOGIC_TASKS = (
    'acre', 'aiw', 'base_conversion', 'basic_arithmetic', 'binary_alternation',
    'binary_matrix', 'calendar_arithmetic', 'chain_sum', 'circuit_logic', 'count_bits',
    'count_primes', 'course_schedule', 'decimal_arithmetic', 'decimal_chain_sum', 'dice',
    'family_relationships', 'futoshiki', 'graph_color', 'group_anagrams', 'isomorphic_strings',
    'jugs', 'knights_knaves', 'largest_island', 'maze', 'mini_sudoku', 'number_filtering',
    'number_format', 'number_sorting', 'palindrome_generation', 'propositional_logic',
    'rectangle_count', 'rotate_matrix', 'shortest_path', 'spell_backward', 'spiral_matrix',
    'syllogism', 'time_intervals', 'zebra_puzzles',
)
GYM_VERSION = '0.1.19'
GYM_SEEDS = {'test': 4242, 'dev': 42430021, 'train': 42440021}
TRAINING_FILES = tuple(f'{domain}_train.jsonl' for domain in DOMAINS)
EVALUATION_FILES = ('logic_dev.jsonl', 'logic_test.jsonl')


def parquet_rows(path, columns=None):
    from pyarrow.parquet import ParquetFile

    for batch in ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        yield from batch.to_pylist()


def json_rows(path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, default=str), file=file)


def content_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


DEFAULT_HF_ENDPOINT = 'https://huggingface.co'


def hf_dataset_url(repo, revision, relative, endpoint=None):
    base = endpoint if endpoint is not None else os.environ.get('HF_ENDPOINT', DEFAULT_HF_ENDPOINT)
    base = (base or DEFAULT_HF_ENDPOINT).strip().rstrip('/')
    if not base:
        base = DEFAULT_HF_ENDPOINT
    return f'{base}/datasets/{repo}/resolve/{revision}/{relative}'


def source_cache_path(root, dataset, relative, local=None):
    repo, revision = DATASETS[dataset]
    key = hashlib.sha256(f'{repo}\0{revision}\0{relative}'.encode('utf-8')).hexdigest()[:12]
    filename = local or f'{dataset}-{Path(relative).name}'
    return Path(root) / f'{dataset}--{revision}--{key}' / filename


def fetch(root, dataset, relative, local=None, *, expected_sha256=None):
    repo, revision = DATASETS[dataset]
    expected = expected_sha256 if expected_sha256 is not None else SOURCE_SHA256.get((dataset, relative))
    if not expected:
        raise ValueError(f'No pinned upstream SHA-256 configured for {repo}@{revision}:{relative}')
    path = source_cache_path(root, dataset, relative, local=local)
    if path.exists():
        actual = content_hash(path)
        if actual != expected:
            raise ValueError(
                f'Cached source {path} SHA-256 mismatch for {repo}@{revision}:{relative}: '
                f'got {actual}, expected {expected}. Remove the stale/corrupt cache file and retry.'
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part')
        url = hf_dataset_url(repo, revision, relative)
        try:
            subprocess.run(
                ['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '4',
                 '--retry-all-errors', '--connect-timeout', str(CONNECT_TIMEOUT_SECONDS),
                 '--max-time', str(MAX_TRANSFER_SECONDS),
                 '--speed-limit', str(MIN_SPEED_BYTES), '--speed-time', str(MIN_SPEED_SECONDS),
                 '-o', str(partial), url],
                check=True,
            )
            actual = content_hash(partial)
            if actual != expected:
                raise ValueError(
                    f'Downloaded source {repo}@{revision}:{relative} SHA-256 mismatch: '
                    f'got {actual}, expected {expected}.'
                )
            os.replace(partial, path)
        finally:
            if partial.exists():
                partial.unlink()
    return path, {'repo': repo, 'revision': revision, 'path': relative, 'sha256': expected}


def get_sources(root):
    from concurrent.futures import ThreadPoolExecutor

    root.mkdir(parents=True, exist_ok=True)
    files = [
        ('dapo', 'data/dapo-math-17k.parquet', 'dapo.parquet'),
        *[('ocr', f'split_0/train-{i:05d}-of-00030.parquet', f'train-{i:05d}-of-00030.parquet') for i in range(3)],
        ('aime24', 'test-00000-of-00001.parquet', None),
        ('aime25', 'test.jsonl', None),
        ('minerva', 'test.jsonl', None),
        *[('lcb', f'test{n}.jsonl', None) for n in ('', 2, 3, 4, 5, 6)],
    ]
    with ThreadPoolExecutor(max_workers=4) as workers:
        sources = list(workers.map(lambda args: fetch(root, *args), files))
    return {(path.name if kind in ('ocr', 'lcb') else kind): (path, meta)
            for (kind, _, _), (path, meta) in zip(files, sources, strict=True)}


def math_rows(path):
    for row in parquet_rows(path, ['prompt', 'extra_info']):
        messages = row['prompt']
        if len(messages) != 1 or messages[0]['role'] != 'user':
            raise ValueError('Unexpected DAPO chat structure')
        prompt = messages[0]['content']
        parts = prompt.strip().split('\n\n')
        if len(parts) < 3 or 'Answer:' not in parts[-1]:
            raise ValueError('Unexpected DAPO problem wrapper')
        yield {'source_id': row['extra_info']['index'], 'prompt': prompt,
               'problem': '\n\n'.join(parts[1:-1])}


def code_rows(paths):
    for path in paths:
        for row in parquet_rows(path, ['id', 'input', 'split', 'source', 'license']):
            if row['split'] != 'train':
                continue
            yield {'source_id': row['id'], 'prompt': row['input'], 'problem': row['input'],
                   'source_platform': row['source'], 'source_license': row['license'], 'source_file': path.name}


def logic_rows(seed, count):
    import reasoning_gym
    from reasoning_gym.utils import SYSTEM_PROMPTS

    if reasoning_gym.__version__ != GYM_VERSION:
        raise ValueError('Requires reasoning-gym==' + GYM_VERSION)
    datasets = {task: reasoning_gym.create_dataset(task, seed=seed, size=count) for task in LOGIC_TASKS}
    for index in range(count):
        for task, data in datasets.items():
            row = data[index]
            yield {'source_id': f'{task}/{seed}/{index}', 'problem': row['question'],
                   'prompt': SYSTEM_PROMPTS['default'].strip() + '\n\n' + row['question'],
                   'answer': row['answer'], 'metadata': row.get('metadata'), 'task': task,
                   'generator_seed': seed, 'generator_index': index, 'generator_size': count}


def annotate(tokenizer, domain, row, split):
    prefix = render_prefix(tokenizer, row['prompt'])
    return {**row, 'sample_id': f"{domain}/{row['source_id']}", 'domain': domain, 'split': split,
            'prompt_tokens': len(prefix), 'prefix_sha256': hashlib.sha256(json.dumps(prefix).encode()).hexdigest()}


def protected_rows(sources):
    manifest = read(V5 / 'manifest.json')
    protected = {}
    for domain in ('math', 'code'):
        filename = f'project2_{domain}_dev.jsonl'
        path = V5 / filename
        meta = manifest['files'][filename]
        if sha(path) != (meta['sha256'] if isinstance(meta, dict) else meta):
            raise ValueError('V5 dev digest mismatch')
        protected[domain] = [(r['sample_id'], 'v5_dev', r['problem']) for r in json_rows(path)]

    math500 = Path('data/math/math500_test.jsonl')
    if sha(math500) != MATH500_SHA:
        raise ValueError(f'MATH-500 benchmark digest mismatch for {math500}')
    protected['math'].extend((r['sample_id'], 'math500', r['problem']) for r in json_rows(math500))
    for name in ('aime24', 'aime25', 'minerva'):
        path = sources[name][0]
        stream = parquet_rows(path) if path.suffix == '.parquet' else json_rows(path)
        protected['math'].extend((f'{name}/{i}', name, r.get('problem') or r['question']) for i, r in enumerate(stream))

    for name, meta in OFFICIAL_CODE.items():
        path = Path(meta['path'])
        if sha(path) != meta['sha256']:
            raise ValueError(f'Code benchmark {name} digest differs from v5')
        protected['code'].extend((str(r['task_id']), name, r['prompt']) for r in json_rows(path))
    for name, (path, _) in sources.items():
        if name.startswith('lcb-'):
            protected['code'].extend((str(r['question_id']), 'lcb', r['question_content']) for r in json_rows(path))
    return protected


def select_prompts(tokenizer, domain, rows, protected, pool_size, seed):
    # The hash defines a fixed release order. The loader consumes it without shuffling.
    selected, seen, seen_ids, counts = [], set(), set(), Counter()
    normalizer = strip_code_boilerplate if domain == 'code' else str
    exact = {tuple(words(normalizer(text))) for _, _, text in protected}
    # Different LiveCodeBench versions can contain the same question ID; preserve
    # every distinct text without treating a repeated snapshot as a separate item.
    protected_texts = dict.fromkeys((name, normalizer(text)) for _, name, text in protected)
    index = (ProtectedIndex([{'id': str(i), 'set': name, 'text': text}
                             for i, (name, text) in enumerate(protected_texts)])
             if domain != 'logic' else None)
    for row in rows:
        normalized = normalizer(row['problem'])
        key = tuple(words(normalized))
        if not key:
            counts['empty'] += 1
            continue
        if row['source_id'] in seen_ids or key in seen:
            counts['duplicate'] += 1
            continue
        seen.add(key)
        seen_ids.add(row['source_id'])
        if key in exact or (index is not None and index.query(normalized)):
            counts['protected_overlap'] += 1
            continue
        candidate = annotate(tokenizer, domain, row, 'train')
        if candidate['prompt_tokens'] > MAX_PROMPT:
            counts['overlong'] += 1
            continue
        selected.append(candidate)
        if len(selected) == pool_size:
            break
    if len(selected) != pool_size:
        raise ValueError(f'{domain} kept {len(selected)}/{pool_size} unique prompts after filtering: {counts}')
    selected.sort(key=lambda row: hashlib.sha256(f"{seed}/{row['sample_id']}".encode()).digest())
    return selected, counts


def logic_holdout(tokenizer):
    seen = set()
    result = {}
    for split, count in [('test', 25), ('dev', 32)]:
        rows = []
        for row in logic_rows(GYM_SEEDS[split], count):
            key = tuple(words(row['problem']))
            if not key or key in seen:
                continue
            seen.add(key)
            candidate = annotate(tokenizer, 'logic', row, split)
            rows.append(candidate)
        if split == 'dev':
            rows.sort(key=lambda row: hashlib.sha256(row['sample_id'].encode()).digest())
            rows = rows[:200]
        result[split] = rows
    return result


def verify_sealed_manifest_dir(folder, *, expected_schema, manifest_name):
    """Verify that a candidate or release directory is readable, complete, and digest-intact."""
    folder = Path(folder)
    manifest_path = folder / manifest_name
    if not manifest_path.is_file():
        raise ValueError(
            f'Incomplete directory {folder}: missing {manifest_name}. '
            'Inspect or remove the partial directory before retrying.'
        )
    try:
        doc = read(manifest_path)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f'Unreadable {manifest_path}: {error}') from error
    if not isinstance(doc, dict) or doc.get('schema') != expected_schema:
        raise ValueError(f'Invalid schema in {manifest_path}: expected {expected_schema!r}')
    files = doc.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError(f'Missing or empty files mapping in {manifest_path}')
    if expected_schema == 'latent-mopd-three-candidate-1':
        if doc.get('approved_training_files'):
            raise ValueError(f'Candidate manifest {manifest_path} unexpectedly lists approved_training_files')
    else:
        if not doc.get('approval', {}).get('approver'):
            raise ValueError(f'Release manifest {manifest_path} is missing approval.approver')
        for key, required in (('approved_training_files', TRAINING_FILES),
                              ('approved_evaluation_files', EVALUATION_FILES)):
            declared = doc.get(key)
            if (not isinstance(declared, list) or len(declared) != len(required)
                    or any(name not in declared for name in required)):
                raise ValueError(f'Release manifest {manifest_path} must approve exactly {required} in {key}')
        if doc.get('protected_dev_ids_file') != 'protected_ids.json':
            raise ValueError(f'Release manifest {manifest_path} must use protected_ids.json')
    for req_name in (*TRAINING_FILES, *EVALUATION_FILES, 'protected_ids.json', 'schedule.jsonl'):
        if req_name not in files:
            raise ValueError(f'Manifest {manifest_path} is missing required sealed file {req_name!r}')
    for name, meta in files.items():
        expected_sha = meta['sha256'] if isinstance(meta, dict) else meta
        target = folder / name
        if Path(name).name != name or not target.is_file() or sha(target) != expected_sha:
            raise ValueError(f'Changed/missing sealed file {name!r} in {folder}')
    return doc


def build(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    sources = get_sources(args.sources)
    tokenizer_path = snapshot_download(STUDENT['model'], revision=STUDENT['revision'],
                                       allow_patterns=['tokenizer*.json', 'special_tokens_map.json',
                                                       'chat_template.jinja', 'config.json'])
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    holdout = logic_holdout(tokenizer)
    protected = protected_rows(sources)
    protected['logic'] = [(r['sample_id'], f'logic_{split}', r['problem'])
                          for split, rows in holdout.items() for r in rows]
    streams = {
        'math': math_rows(sources['dapo'][0]),
        'code': code_rows(path for name, (path, _) in sources.items() if name.startswith('train-')),
        'logic': logic_rows(GYM_SEEDS['train'], 1024),
    }
    pools, stats = {}, {}
    for domain in DOMAINS:
        pools[domain], stats[domain] = select_prompts(
            tokenizer, domain, streams[domain], protected[domain], POOL, args.seed,
        )
        print(f'{domain}: {len(pools[domain])} candidate prompts, filtered {dict(stats[domain])}', flush=True)
    schedule = build_schedule(pools)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.staging-{output.name}-', dir=output.parent))
    try:
        for domain, rows in pools.items():
            write_rows(staging / f'{domain}_train.jsonl',
                       ({**r, 'training_approved': False} for r in rows))
        for split, rows in holdout.items():
            write_rows(staging / f'logic_{split}.jsonl', rows)
        write_rows(staging / 'schedule.jsonl',
                   ({'step': step, 'domain': domain, 'sample_ids': [r['sample_id'] for r in rows]}
                    for step, (domain, rows) in enumerate(schedule, 1)))
        write(staging / 'protected_ids.json', {'sample_ids': sorted({i for values in protected.values() for i, _, _ in values})})
        doc = {'schema': 'latent-mopd-three-candidate-1', 'student': STUDENT, 'seed': args.seed,
               'source_files': {name: meta for name, (_, meta) in sources.items()},
               'reasoning_gym': {'version': GYM_VERSION, 'tasks': LOGIC_TASKS, 'seeds': GYM_SEEDS},
               'protection_inputs': {path.as_posix(): sha(path) for path in [
                   V5 / 'manifest.json', Path('data/math/math500_test.jsonl'),
                   *(Path(meta['path']) for meta in OFFICIAL_CODE.values()),
               ]},
               'pool_rows': {d: len(pools[d]) for d in DOMAINS}, 'filtered': stats,
               'protected_sets': Counter(name for rows in protected.values() for _, name, _ in rows),
               'steps': STEPS, 'prompts_per_step': PROMPTS, 'approved_training_files': [],
               'approved_evaluation_files': [],
               'files': {p.name: {'sha256': sha(p)} for p in staging.iterdir() if p.is_file()}}
        write(staging / 'candidate_manifest.json', doc)
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(f'{output}/candidate_manifest.json {sha(output / "candidate_manifest.json")}', flush=True)


def approve(args):
    """The project owner records explicit approval of one immutable candidate."""
    from datetime import datetime, timezone

    candidate = Path(args.candidate)
    path = candidate / 'candidate_manifest.json'
    if sha(path) != args.candidate_sha256:
        raise ValueError('Candidate manifest does not match the digest reviewed by the owner')
    doc = verify_sealed_manifest_dir(
        candidate,
        expected_schema='latent-mopd-three-candidate-1',
        manifest_name='candidate_manifest.json',
    )
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.staging-{output.name}-', dir=output.parent))
    try:
        for name in TRAINING_FILES:
            write_rows(staging / name, ({**row, 'training_approved': True} for row in json_rows(candidate / name)))
        for name in (*EVALUATION_FILES, 'protected_ids.json', 'schedule.jsonl'):
            shutil.copyfile(candidate / name, staging / name)
        release = {**doc, 'schema': 'latent-mopd-three-release-1', 'candidate_sha256': args.candidate_sha256,
                   'protected_dev_ids_file': 'protected_ids.json', 'approved_training_files': list(TRAINING_FILES),
                   'approved_evaluation_files': list(EVALUATION_FILES),
                   'files': {p.name: {'sha256': sha(p)} for p in staging.iterdir() if p.is_file()},
                   'approval': {'approver': args.approver, 'note': args.note,
                                'timestamp_utc': datetime.now(timezone.utc).isoformat()}}
        write(staging / 'manifest.json', release)
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def auto(args):
    """One-command build + approve for reproducible open-source runs."""
    output = Path(args.output)
    candidate = Path(args.candidate)
    if output.exists():
        verify_sealed_manifest_dir(
            output,
            expected_schema='latent-mopd-three-release-1',
            manifest_name='manifest.json',
        )
        print(f'Release already exists and verified at {output / "manifest.json"}', flush=True)
        return
    if candidate.exists():
        verify_sealed_manifest_dir(
            candidate,
            expected_schema='latent-mopd-three-candidate-1',
            manifest_name='candidate_manifest.json',
        )
    else:
        build(argparse.Namespace(sources=args.sources, output=candidate, seed=args.seed))
    candidate_sha = sha(candidate / 'candidate_manifest.json')
    approve(argparse.Namespace(
        candidate=candidate,
        candidate_sha256=candidate_sha,
        output=output,
        approver=args.approver,
        note=args.note,
    ))
    print(f'Release ready: {output / "manifest.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    builder = commands.add_parser('build', help='Download pinned sources, deduplicate, and write candidate manifest')
    builder.add_argument('--sources', type=Path, default=ROOT / 'sources')
    builder.add_argument('--output', type=Path, default=ROOT / 'candidate')
    builder.add_argument('--seed', type=int, default=42)
    approval = commands.add_parser('approve', help='Approve a reviewed candidate manifest by SHA-256')
    approval.add_argument('--candidate', type=Path, default=ROOT / 'candidate')
    approval.add_argument('--candidate-sha256', required=True)
    approval.add_argument('--output', type=Path, default=ROOT / 'release')
    approval.add_argument('--approver', required=True)
    approval.add_argument('--note', required=True)
    one_shot = commands.add_parser('auto', help='One-command build and release generation for quickstart runs')
    one_shot.add_argument('--sources', type=Path, default=ROOT / 'sources')
    one_shot.add_argument('--candidate', type=Path, default=ROOT / 'candidate')
    one_shot.add_argument('--output', type=Path, default=ROOT / 'release')
    one_shot.add_argument('--seed', type=int, default=42)
    one_shot.add_argument('--approver', default='local-quickstart')
    one_shot.add_argument('--note', default='Auto-approved pinned public sources via prepare_latent_mopd_three auto')
    args = parser.parse_args()
    handlers = {'build': build, 'approve': approve, 'auto': auto}
    handlers[args.command](args)


if __name__ == '__main__':
    main()
