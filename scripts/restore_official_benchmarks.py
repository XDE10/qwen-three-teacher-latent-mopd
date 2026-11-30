"""Download and verify the pinned EvalPlus files used in overlap checks."""
import argparse
import gzip
import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

from src.evaluation.benchmark_inputs import OFFICIAL_CODE

URLS = {'humanevalplus': 'https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz',
        'mbppplus': 'https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz'}
SIZES = {'humanevalplus': 7714666, 'mbppplus': 2592369}
# These ceilings admit the exact uncompressed JSONL or its official gzip while
# bounding transfer and decompression work before integrity can be established.
SOURCE_SIZE_LIMITS = {'humanevalplus': 8763242, 'mbppplus': 3640945}
CHUNK_SIZE = 64 * 1024
_LINE_BREAK_BYTES = frozenset(b'\n\v\f\r\x1c\x1d\x1e\x85')
_STRIPPED_WHITESPACE = frozenset(b' \t\n\r\v\f')


def _copy_bounded(source, destination, limit, origin):
    total = 0
    with Path(destination).open('wb') as output:
        while True:
            chunk = source.read(min(CHUNK_SIZE, limit + 1 - total))
            if not chunk:
                return total
            total += len(chunk)
            if total > limit:
                raise ValueError(f'{origin}: source exceeds {limit} byte limit; not written')
            output.write(chunk)


def _content_length(response, origin):
    value = response.headers.get('Content-Length')
    if value is None:
        return None
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{origin}: invalid Content-Length {value!r}') from exc
    if size < 0:
        raise ValueError(f'{origin}: invalid Content-Length {value!r}')
    return size


def fetch(url, destination, limit, attempts=4):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                declared_size = _content_length(response, url)
                if declared_size is not None and declared_size > limit:
                    raise ValueError(
                        f'{url}: Content-Length {declared_size} exceeds {limit} byte limit; not written'
                    )
                return _copy_bounded(response, destination, limit, url)
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def _copy_local(source, destination, limit):
    source = Path(source)
    declared_size = source.stat().st_size
    if declared_size > limit:
        raise ValueError(f'{source}: source size {declared_size} exceeds {limit} byte limit; not written')
    with source.open('rb') as stream:
        return _copy_bounded(stream, destination, limit, source.as_posix())


def _verified_file(path, expected_size, expected_digest):
    path = Path(path)
    if not path.is_file():
        return False
    total = 0
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            chunk = stream.read(min(CHUNK_SIZE, expected_size + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > expected_size:
                return False
            digest.update(chunk)
    return total == expected_size and digest.hexdigest() == expected_digest


def _decode_and_verify(source_path, output_path, expected_size, expected_digest, expected_rows, origin):
    total = 0
    rows = 0
    line_has_content = False
    digest = hashlib.sha256()
    with Path(source_path).open('rb') as source, Path(output_path).open('xb') as output:
        compressed = source.read(2) == b'\x1f\x8b'
        source.seek(0)
        decoded = gzip.GzipFile(fileobj=source) if compressed else source
        try:
            while True:
                chunk = decoded.read(min(CHUNK_SIZE, expected_size + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_size:
                    raise ValueError(
                        f'{origin}: expanded data exceeds {expected_size} byte limit; not written'
                    )
                digest.update(chunk)
                output.write(chunk)
                for byte in chunk:
                    if byte in _LINE_BREAK_BYTES:
                        rows += int(line_has_content)
                        line_has_content = False
                    elif byte not in _STRIPPED_WHITESPACE:
                        line_has_content = True
        finally:
            if decoded is not source:
                decoded.close()
    rows += int(line_has_content)
    actual = digest.hexdigest()
    if total != expected_size or actual != expected_digest:
        raise ValueError(
            f'{origin}: got {total} bytes / {actual}, expected '
            f'{expected_size} / {expected_digest}; not written'
        )
    if rows != expected_rows:
        raise ValueError(f'{origin}: {rows} rows, expected {expected_rows}; not written')
    return rows


def restore_benchmark(name, meta, source_dir=None):
    target = Path(meta['path'])
    size, digest = SIZES[name], meta['sha256']
    if _verified_file(target, size, digest):
        print(f'{target}: already present and verified')
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{target.name}.', dir=target.parent) as staging_dir:
        staging_dir = Path(staging_dir)
        staged_source = staging_dir / 'source'
        if source_dir:
            candidates = sorted(Path(source_dir).glob(target.stem.split('-')[0] + '*'))
            if not candidates:
                raise FileNotFoundError(f'No copy of {target.name} in {source_dir}')
            origin = candidates[0].as_posix()
            _copy_local(candidates[0], staged_source, SOURCE_SIZE_LIMITS[name])
        else:
            origin = URLS[name]
            fetch(origin, staged_source, SOURCE_SIZE_LIMITS[name])

        staged_output = staging_dir / target.name
        rows = _decode_and_verify(staged_source, staged_output, size, digest, meta['rows'], origin)
        os.replace(staged_output, target)
    print(f'{target}: restored from {origin} ({size} bytes, sha256 {digest}, {rows} rows)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', help='directory with HumanEvalPlus/MbppPlus .jsonl or .jsonl.gz copies')
    args = parser.parse_args()
    for name, meta in OFFICIAL_CODE.items():
        restore_benchmark(name, meta, args.source_dir)


if __name__ == '__main__':
    main()
