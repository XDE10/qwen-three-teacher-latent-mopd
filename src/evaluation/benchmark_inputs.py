"""Official EvalPlus revisions and shared verification/JSONL helpers."""

import hashlib
import json
from pathlib import Path

MATH500_SHA = '4a8ada6bff87e172a59d78467764e781ae92460a4c6a3ec23f11e99ecd97c04e'

OFFICIAL_CODE = {
    'humanevalplus': {'path': 'data/code_benchmarks/official/HumanEvalPlus-v0.1.10.jsonl',
                      'sha256': '42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f', 'rows': 164},
    'mbppplus': {'path': 'data/code_benchmarks/official/MbppPlus-v0.2.0.jsonl',
                 'sha256': 'b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad', 'rows': 378}}

_OFFICIAL_ALIASES = {
    'humaneval': 'humanevalplus',
    'humanevalplus': 'humanevalplus',
    'mbpp': 'mbppplus',
    'mbppplus': 'mbppplus',
}


def read_jsonl(path):
    """Read physical JSONL lines without splitting on Unicode U+2028/U+2029 inside JSON strings."""
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_official_code_benchmark(suite_or_dataset, *, root=None):
    """Resolve and verify a pinned official EvalPlus JSONL against OFFICIAL_CODE."""
    key = _OFFICIAL_ALIASES.get(suite_or_dataset)
    if key is None:
        raise ValueError(f'Unknown official code benchmark: {suite_or_dataset!r}')
    meta = OFFICIAL_CODE[key]
    path = (Path(root) / meta['path']) if root is not None else Path(meta['path'])
    if not path.is_file():
        raise FileNotFoundError(f"{meta['path']} missing; run python -m scripts.restore_official_benchmarks")
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != meta['sha256']:
        raise ValueError(
            f"Official benchmark {key} SHA-256 mismatch for {path}: got {actual}, expected {meta['sha256']}. "
            'Re-run `python -m scripts.restore_official_benchmarks` to restore the official file.'
        )
    return path, actual
